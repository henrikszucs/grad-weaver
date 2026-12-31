# Plan: A model in a Computation

**Status:** done (2026-12-30): every step, and the documents; [open questions](#open-questions) 2 and 3 are answered by [a training loop of one's own over a model](2026-12-30-training-loops-over-models.md), 6 by [a model inside another](2026-12-31-nested-models.md) (2026-12-31), the others stay the owner's. The owner asked for this plan on 2026-12-30, from open question 1 of [gradients in a Computation](2026-12-29-gradients-in-computations.md#open-questions), and to carry it through; the [decisions](#decisions-proposed) stood as proposed. Step 1 done (2026-12-30): `ops.predict` on the CPU, `predict()`'s values bit for bit on `"js"` and on `"wasm"` for every kind of model below at batches 1, 3 and 7, in bfloat16 and float16 (declared and master), with an int8 plan, imported, quantized to int8 and int4, averaged, phased and generating; its tests in three files of `tests/unit/ops/` (`computation-models.test.js`, `-gradients`, `-runs`), the models in `tests/helpers/computation-models.js`. Step 2 done (2026-12-30): a group of the GPU cases, `tests/cases/webgpu/computation-models.js`, passes in Node on `"webgpu"`, `"vulkan"` and `"cuda"` (the RTX 3090), and in Edge on WebGPU and WebGL (`"webgl2"`, `"webgl"`, in the last configuration alone, as each case opens a resource), on the GPU and on SwiftShader: `predict()`'s values and the CPU's within float32 for every kind of model, the input's gradient and a second derivative, a model in bfloat16 compiled to `predict()`'s very kernels (the matrix units on `"vulkan"` and `"cuda"`; its plan equal to `predict()`'s, its kept part's casts of the weights too), no copy of the weights held (a step of a model of 96 MiB of weights holds less than them, counted where the GPU's memory is made), and the weights read as `fit()` and `setWeights()` leave them. A Computation's step cache lists its steps (`steps()`), for the plan of a step. Step 3 done (2026-12-30, [what was found](#step-3-real-models-and-the-time-what-was-found-2026-12-30)): ResNet-18's and DeiT-tiny's gradients with respect to their images agree with PyTorch's in the zoo on every backend and precision, within 0.14 to 2.0 times PyTorch's own distance from float64; `tests/bench/inference/input-gradients.mjs` times them. Step 4 done (2026-12-30): `examples/image/adversarial/` trains the MNIST tutorial's network for an epoch, then makes adversarial images (FGSM) of 1,000 test images at five values of epsilon in one Computation each, the answers for them from the same call, and draws one image beside its moved copy and its saliency map. Its accuracy falls from 98.4% to 75.7% at an epsilon of 0.1 and to 30.2% at 0.2 (on `"cuda"`, in 5 s; on the CPU, 95.2% to 69.8% and 33.9%, in 24 s on one thread of `"wasm"`), so it goes into CI's examples, with MNIST among that job's downloads. Step 5 done (2026-12-30): `docs/architecture/api.md`, the website's page of ops on tensors (a section on models, with an example of FGSM) and its API row, `examples/README.md` and the image examples' README, the source tree and `testing-and-tools.md`, the zoo's plan, the gradients plan's open question 1 answered, and the core plan's answer to eager mode; `GRADWEAVER_STRICT=1 npm run test:all` passes on Node 26.13 on Windows (7,866 tests, 146 skipped: the 48 more than 0.2.0's are this group's cases in the WebGL configurations before the last; Firefox and WebKit too), and `GRADWEAVER_STRICT=1 npm run test:wasm` (2,533 tests, 4 skipped).
**Date:** 2026-12-30
**Related:** [gradients in a Computation](2026-12-29-gradients-in-computations.md) (open question 1, this plan; open question 3, optimizers outside a model); [eager ops](2026-12-28-eager-ops.md) (a Computation: its signatures, where it runs, its kept steps); [the work on weights kept](2026-12-29-work-on-weights-kept.md) (a step's work on its weights alone, kept until a weight is written; open question 3, one kept part for several steps); [the model formats plan](2026-12-12-model-formats.md) (imported models, and `predictions`); [core architecture](../2026-11-27-core-architecture.md) ("Automatic differentiation").

## Goal

A Computation's `call()` runs a model's prediction pass on values of the call: `ops.predict(model, inputs)`. The pass reads the model's weights where the model keeps them, so nothing is copied. Its outputs are values of the call like any other. With `ops.gradients`, that gives gradients with respect to the input of a trained network, built with layers or imported:

- **A saliency map:** which pixels move a class's score most.
- **Adversarial examples:** an input moved along the model's gradient (FGSM, PGD), and the model's accuracy on them.
- **An input optimized through a fixed network:** DeepDream, style transfer, feature visualization, a latent searched through a generator.
- **Models chained in one step:** a generator's samples scored by a classifier, or a decoder after an encoder, with nothing read back between them.

```js
// A saliency map, and adversarial examples by one step along the gradient's sign (FGSM). The
// classifier gives a score per digit; labels are one-hot.
using attack = new gw.ops.Computation({
    "models": [classifier],
    "call": (ops, images, labels, epsilon) => {
        const loss = ops.neg(ops.reduceSum(ops.mul(ops.logSoftmax(ops.predict(classifier, images)), labels)));
        const [gradient] = ops.gradients(loss, [images]);
        return [ops.abs(gradient), ops.clip(ops.add(images, ops.mul(ops.sign(gradient), epsilon)), 0, 1)];
    }
});
const [saliency, adversarial] = await attack.run([images, labels, 0.1]);
```

**Done when:**

- In a Computation's `call()`, `ops.predict(model, inputs)` gives what `predict()` gives, on every backend:
    - on the CPU, `predict()`'s values bit for bit, for every kind of model under [Which models](#which-models), at several batch sizes;
    - on a GPU, within float32 of the CPU's, as `predict()`'s values are. A model in bfloat16 or float16 agrees as its `predict()` does.
- Gradients through it (`ops.gradients`) with respect to the call's values:
    - on the CPU, the interpreter's bit for bit, and within 1e-6 of central differences in float64, for models of float64 layers: dense layers, a convolution with batch normalization and pooling, attention, and an LSTM;
    - on a GPU, within float32 of the CPU's;
    - for the zoo's ResNet-18 and DeiT-tiny with their real weights, beside PyTorch's `torch.autograd.grad` of the same score, in float32 and bfloat16, on every backend.
- The step reads the model's weights in place:
    - what it holds between runs does not grow with the weights, measured on every GPU backend;
    - a run after `fit()`, `setWeights()` or `importWeights()` reads the new weights.
- A run's time is measured beside `predict()`'s and PyTorch's on the same models: the prediction alone, and with the input's gradient.
- An example, the declarations, the documents and the website show it.

## What exists

- **A Computation's call cannot read variables.** `makeStep()` (`src/ops/eager/step.js`) refuses a call that declares variables or emits `read` or `assign`. Its graph has only the inputs it is given, and its step (`Executable`) runs without a variable store.
- **A model's prediction pass is nodes of its graph.**
    - `buildModel()` (`src/model/build/index.js`) emits the training pass, the inference pass and, with master weights, the master pass into one `Graph`.
    - `built.predict` and `built.master.predict` are `{ fetches }`. `neededNodes(fetches, [])` (`src/core/runtime/step.js`) gives the nodes they need: the model inputs (`input:<name>`, of shape `[BATCH, ...]`), the `read`s of variables, and the layers' ops.
    - A pass that draws random numbers needs one more input, `RANDOM_STEP`. `Replica.run()` (`src/model/replica.js`) feeds it the model's training step count.
- **The batch is a symbol in a model's graph:** `BATCH`, or a multiple of it. It is in the shapes, and in the attributes of type "shape" (`reshape`'s, `broadcastTo`'s; `src/ops/attributes.js`). `resolveShape(shape, batch)` (`src/core/graph/shape.js`) makes such a shape concrete. A Computation's shapes are concrete.
- **Nodes can be added again through the registry.** `deserializeGraph()` (`src/core/graph/serialize.js`) rebuilds a graph node by node, its shapes and dtypes checked again, older versions of an op kept.
- **What `predict()` does** (`src/model/model.js`, `runner.js`, `steps.js`):
    - **Its turn:** it runs in the model's call queue (`queue.js`), after the calls made before it. Where the model is on a GPU, it runs beside other predictions. From a callback of `fit()`, it runs at once.
    - **Which weights:** the primary's, for a model on several resources. With `distribution: "replicas"` while nothing trains, a free replica's. In sections, each section's.
    - **`weights`:** "declared"; "master", the master pass; or "average", the same pass read through a view of the store in which each weight is its average (`RenamedVariables`, `src/model/averages.js`).
    - **Inputs and outputs:** a tensor in gives the first output. An array (a tensor or null per model input) gives every output.
- **Variable stores** (`src/core/runtime/variables/`) hold a model's variables on its resource: in a GPU's memory (`DeviceVariableStore`), or in `"wasm"`'s WebAssembly memory. Each value has a stamp, new at each write. `RenamedVariables` views a store under other names. A step's work on its weights alone is kept until a stamp it read changes (`src/core/runtime/executable/kept-work.js`).
- **`model.decoder()`** (`src/model/generation/decoder.js`) runs a model's steps from an object outside the model, its calls in the model's call queue.
- **Today, a user who wants an input's gradient** writes the network again as a function of its weights, in a Computation, and gives it the weights from `getWeights()`. The network is written twice and its weights are copied. For an imported model, its ops must first be found.

## Design

### `models` and `ops.predict`

- **A Computation names the models it runs:** `new gw.ops.Computation({ "models": [classifier], call })`. The call uses them as it uses any value of its scope.
- **`ops.predict(model, inputs, options)`** in `call()` emits the model's prediction pass into the call's graph, and returns its outputs:
    - **`inputs`** as `predict()` takes them. One value, for a model whose outputs depend on one input, gives the first output. An array of one value or null per model input gives every output, as an array.
    - **The values** have the model input's shape after a batch dimension, and its dtype. The batch is the first dimension of the values, the same for all of them. Another batch size is another signature, as for any value of a Computation.
    - **`options.weights`:** "declared" (the default), "master" or "average", as `predict()`'s.
- **The outputs are values of the call.** The call may return them, compute on them, take gradients through them (`ops.gradients`), or give them to another model's `ops.predict`.
- **More than once:** a model may be predicted several times in a call (an input and its moved copy), and several models may be in one call (a generator and a classifier). Each `ops.predict` copies the pass; each variable is read once.
- **It refuses, with a `TypeError`:**
    - a model that the Computation does not name (the message says to add it to `models`);
    - inputs whose count, shapes or dtypes are not the model's, or whose batch sizes differ;
    - a null where the outputs depend on that input;
    - an unknown option, and "average" for a model that keeps no averages (as `predict()` refuses it).
- **Only in a Computation's call,** as `ops.gradients`:
    - Elsewhere (a layer, a loss, an op's rules) it throws, saying where models are run.
    - `gw.ops.eager.predict` is refused by name: a model's own `predict()` is that.
    - "predict" is reserved in `ops.define`.

### The pass in the call's graph

- **Copied node by node.** `ops.predict` takes the nodes that the model's prediction step needs, in their order. It adds each to the call's graph through the registry (`graph.addNode()`), with the op's version and the layer's scope:
    - the model inputs become the values given;
    - every attribute of type "shape" has its batch dimension made concrete (`resolveShape()`, with the values' batch);
    - each `read` reads a variable that the call's graph declares for that model, `<k>/<name>`, where k is the model's place in `models`, with the model variable's shape, dtype and master dtype;
    - a pass that draws random numbers gets an input of the step, fed the model's training step count, as `predict()` feeds it.
- **The same values as `predict()`.** The graph is the same pass at a concrete batch size, and on the CPU every compiled step gives the interpreter's values bit for bit. Every node's shape rule runs again, so a pass that cannot run at that batch size fails in the call, naming the layer.
- **Autodiff goes through the copy** as through any op of the call: every op has a gradient rule or a decomposition. The `read`s are leaves; a precision plan's casts and its products' gradients are those of the model's training.

### Where it runs, and the weights it reads

- **On the models' resource.** A Computation that names models runs where their weights are: each model's primary resource, the one `predict()` reads (`model.distribution()` lists it first). It must be one resource for all of them.
    - Tensors on the host are moved there, as with a named `resource`.
    - Tensors on another GPU are refused, naming `to()`.
- **The step reads the models' stores in place,** through a view of all of them under the call's names (`<k>/<name>` → model k's `<name>`), as `RenamedVariables` views one store (`src/core/runtime/variables/joined.js`). Nothing is copied. With "average", it reads through the model's view of its averages.
- **Its work on the weights alone is kept,** as every step's is (`hoisting`): a model in bfloat16 casts its weights once, until they are written.
- **A run takes its turn in each model's call queue, as `predict()` does:**
    - after the calls made before it: a `fit()` that is running, a `setWeights()`;
    - beside other predictions, where the model is on a GPU;
    - at once, from a callback of `fit()`.

    A Computation of several models takes their queues in one order for every run: the order in which the models were first named by a Computation (a number each model gets then). So two Computations that name the same models never wait for each other.
- **Refused with a `TypeError`:**
    - models whose primary resources differ;
    - a model in sections (`distribution: "sections"`), whose weights are on several resources;
    - a model whose primary is another instance's (`"remote"`);
    - a `resource` other than the models';
    - at `run()`, a model that was disposed.
- **Compile options.** The Computation's step compiles with the Computation's `fallback`, or, where it names none, with the model's `compile.fallback`. The model's `kernels`, `fusion`, `rewrites` and `hoisting` are for its own steps.
- **Disposing a model** drops the steps built for it from every Computation that names it, as removing a resource drops its steps from the caches. What those steps keep of the weights' work is freed with them. A run after that is refused.

### Which models

Every model that `predict()` runs, on one resource or on several (through its primary):

- built with layers, of every kind; with phases (a GAN's); with `generation: true` (its prediction pass, not its decoding);
- imported: ONNX, Keras, TensorFlow.js, PyTorch's files, model.gw. For an import with `predictions` (its losses read scores, and `predict()` gives probabilities), `ops.predict` gives what `predict()` gives;
- with a precision plan (`gw.precision.apply()`, `compile.precision`);
- with integer weights (int8 and int4, scaled), and with master weights.

Not in sections, and not on another instance.

### Declarations

`src/types/ops.d.ts`, which imports `model` for `Model`:

```ts
/** The options of ops.predict() in a Computation's call(). */
export interface ComputationPredictOptions {
    /** Which weights the model calculates with, as predict()'s: "declared" (the default), "master" or "average". */
    weights?: "declared" | "master" | "average";
}
export interface ComputationOps extends OpBuilder {
    gradients(target: SymbolicTensor, sources: SymbolicTensor[]): SymbolicTensor[];
    /**
     * A model's prediction pass on values of the call, its weights read where the model keeps
     * them: predict()'s values. One value gives the first output; an array (a value or null per
     * model input) gives every output. The model is one of the Computation's `models`.
     */
    predict(model: model.Model, input: SymbolicTensor, options?: ComputationPredictOptions): SymbolicTensor;
    predict(model: model.Model, inputs: (SymbolicTensor | null)[], options?: ComputationPredictOptions): SymbolicTensor[];
}
export interface ComputationOptions<R> {
    /** The models that call() runs with ops.predict(). The Computation runs on their resource. */
    models?: model.Model[];
}
```

## Steps

Each step ends with its tests, the documents the change touches (AGENTS.md's "What to update together"), a rebuilt `dist/` where `src/` changed, and a commit to `dev`.

1. **`ops.predict` on the CPU.**
    - **What a Computation reads of a model,** behind a symbol defined in `src/ops/eager/` that `Model` implements, so that `src/ops/eager/` imports nothing of `src/model/`: the prediction pass's nodes for a choice of weights, the model inputs, the primary's resource and store (or the view of its averages), the call queue, and the training step count.
    - **`src/ops/eager/predict.js`:** the method, its checks, and the copy: the batch made concrete, the variables declared and named, the scopes kept.
    - **The Computation:**
        - the `models` option;
        - where it runs;
        - the view of the stores (`joined.js`);
        - its runs in the models' queues;
        - its steps dropped with a disposed model;
        - `makeStep()` taking the variables that `ops.predict` declares, and no others.
    - **Elsewhere:** the builder's `predict` that throws, `gw.ops.eager.predict` refused, "predict" reserved in `ops.define`, and the declarations.
    - **Tests,** in `tests/unit/ops/computation-models.test.js` (and `-gradients`, `-runs`), on `"js"` and under `npm run test:wasm`:
        - `predict()`'s values, bit for bit, for each kind of model under [Which models](#which-models), at several batch sizes;
        - the input's gradient: the interpreter's, and central differences in float64;
        - second derivatives (a gradient penalty's);
        - the new weights read after `fit()`, `setWeights()` and `importWeights()`, the kept work run again;
        - two models in one call, beside two `predict()`s;
        - "master" and "average";
        - a run queued behind `fit()`, and one made from its callback;
        - a model on two CPU resources read through its primary;
        - what it refuses.
2. **On the GPUs.** A group of `tests/cases/webgpu/`, `computation-models.js`, run in Node on `"webgpu"`, `"vulkan"` and `"cuda"`, and in the browsers on `"webgpu"`, `"webgl2"` and `"webgl"`:
    - values within float32 of the CPU's, the outputs on the resource;
    - the input's gradient;
    - a model in bfloat16, on the matrix units where the device has them;
    - the memory a step holds (`countedMemory()`, `tests/helpers/held-memory.js`): no copy of the weights;
    - weights written by `fit()` between two runs;
    - a model on a CPU resource given tensors on a GPU, refused.
3. **Real models, and the time.**
    - **The zoo:** the gradient of a class's score with respect to the image, for ResNet-18 and DeiT-tiny with their weights, beside PyTorch's `torch.autograd.grad` in float32 and in bfloat16 (autocast), on every backend (`tests/zoo/python/vision.py` and `harness/`).
    - **A benchmark,** `tests/bench/inference/input-gradients.mjs`, in the catalog: per backend, at batches 1 and 32, `predict()`, `ops.predict` alone, and `ops.predict` with the input's gradient, the first run apart; PyTorch's on its CPU and CUDA beside them.
    - **Done when** the gradients agree within the zoo's rules, and a prediction through `ops.predict` takes no longer than `predict()`, within the runs' spread.
4. **The example,** `examples/image/adversarial/`: the MNIST example's network trained for an epoch, then a saliency map drawn in characters, and FGSM examples at a few values of epsilon, with the accuracy before and after. If it trains in seconds on a CPU, it goes into CI's list.
5. **The documents:**
    - `docs/architecture/api.md`;
    - the website's page of ops on tensors (`docs/website/pages/docs/tensor-ops.html`): a section on models, and its API row;
    - `examples/README.md` and the image examples' README;
    - the gradients plan's open question 1, answered; the core plan's Status line;
    - this plan's record, with `npm run test:all` passing.

### Step 3: real models and the time, what was found (2026-12-30)

- **The zoo.** ResNet-18 and DeiT-tiny compare the gradient of the sum of each image's score of class `sample % classes` with respect to the images (`predict.gradient` of the spec; `tests/zoo/python/gradients.py` beside `gradientOf()` of `harness/runs.js`, through `ops.predict()`), by the zoo's yardstick: ours from PyTorch's float64 against PyTorch's own runs from it. All pass:

    | Model | float64 | float32 | bfloat16 | float16 |
    |---|---|---|---|---|
    | ResNet-18 | 0.73 to 1.05 times PyTorch's | 0.14 to 0.43 | 0.80 | 0.71 |
    | DeiT-tiny | 1.35 to 1.64 | 0.22 to 0.38 | 1.60 to 2.02 | (not compared) |

    The three GPU backends give the same distances in bfloat16 and float16 to three digits: the same kernels' arithmetic.
- **The time** (`node tests/bench/inference/input-gradients.mjs`, ResNet-18 on 32 × 32 images in float32, on the RTX 3090 and 8 threads of the CPU; ms of a call, its results read on the host):

    | | `predict()`, 1 | `ops.predict()`, 1 | and the gradient, 1 | `predict()`, 32 | `ops.predict()`, 32 | and the gradient, 32 |
    |---|---|---|---|---|---|---|
    | `"js"` | 9.49 | 9.02 | 18.54 | 77.64 | 76.73 | 157.14 |
    | `"wasm"` | 3.01 | 2.91 | 30.68 | 25.20 | 25.29 | 87.65 |
    | `"webgpu"` | 0.94 | 1.06 | 5.80 | 1.51 | 1.35 | 3.46 |
    | `"vulkan"` | 1.10 to 1.19 | 1.10 to 1.43 | 2.50 to 2.64 | 1.23 to 1.38 | 1.35 to 1.60 | 3.32 to 3.45 |
    | `"cuda"` | 0.59 | 0.61 | 1.38 | 0.64 | 0.66 | 1.69 |
    | PyTorch, CPU | 1.85 | | 5.18 | 10.25 | | 22.32 |
    | PyTorch, CUDA | 1.68 | | 3.33 | 3.40 | | 5.75 |

    - **`ops.predict()` takes `predict()`'s time,** within the runs' spread, on every backend but `"vulkan"`, where it took up to 0.24 ms longer in two runs of three and the same in the third: a Computation's results stay on the GPU, and their read is a transfer of its own, which `predict()` makes a part of its step.
    - **A prediction and its gradient** take 2.4 times PyTorch's speed on `"cuda"` at a batch of 1, and 3.4 times at 32.
    - **On the CPU they are slower than PyTorch's:** 3.6 times on `"js"`. On `"wasm"`, the gradient's convolutions take longer than on `"js"` (30.68 ms against 18.54 at a batch of 1): a speed this plan does not chase.
    - **A first run** of `ops.predict()` alone, after `predict()` at the same batch, takes 10 to 19 ms, its kernels found where `predict()` compiled them; but on `"webgpu"` at a batch of 32, 318 ms, which compiled shaders of its own. With the gradient, the backward pass's kernels are new: 0.4 to 0.8 s on a GPU the first time, and 54 ms on `"vulkan"` in a later process, whose driver keeps its pipelines.

## Decisions (proposed)

1. **`ops.predict`, a method of a Computation's builder, not an op.** A model is not a value of a graph, and its pass is many ops. It is named for what it gives: `predict()`'s pass, with `predict()`'s inputs, outputs and `weights`, and its behaviour at inference (dropout off, batch normalization's moving statistics). Others would be `ops.apply` (Flax's name) or `ops.call` ([open question 1](#open-questions)).
2. **The models are named in the Computation's options** (`models`), not given to `run()`:
    - a call uses a model as it uses any value of its scope;
    - `call(ops, ...inputs: SymbolicTensor[])` keeps its declaration;
    - where the step runs is known before the call is built.

    A Computation serves the models it names. Another model is another Computation.
3. **The pass is copied into the call's graph,** node by node, with the batch made concrete. One graph makes one step, fused, and autodiff goes through it as through any op. The alternatives fail:
    - the layers emitting their ops again would leave out imported models, which have no layer objects;
    - running the model's own prediction step beside the call's would stop gradients at its edge.
4. **The weights are read where the model keeps them,** through a view of its store: never copied, and a write to them is seen at the next run.
5. **A run takes its turn in the models' queues.** It reads the weights that a `predict()` made at the same moment would read.
6. **Only the prediction pass.** No training pass (dropout on, batch statistics and their updates). No gradients with respect to the model's weights, which are reads of variables, not values of the call ([open questions 2 and 3](#open-questions)).
7. **Only on one resource,** the models' primary: not in sections, and not on another instance.

## Open questions

1. **The name:** `ops.predict`, or `ops.apply`, or `ops.call`.
2. **The training pass,** `ops.predict(model, x, { "training": true })`: dropout on, and batch normalization's batch statistics, without updating its moving statistics. For a loss on a model's training behaviour, such as a consistency loss. Answered (2026-12-30) by [a training loop of one's own over a model](2026-12-30-training-loops-over-models.md): `ops.predict(model, x, { "training": true })`, whose pass updates the statistics, as `fit()`'s does.
3. **Gradients with respect to a model's weights** in a Computation, for Fisher information, influence functions, or a model trained by a loop of one's own: an `ops.weights(model)` that gives the reads as values `ops.gradients` takes. With [optimizers outside a model](2026-12-29-gradients-in-computations.md#open-questions) (open question 3 there), and a way to write the weights back. Answered (2026-12-30) by [a training loop of one's own over a model](2026-12-30-training-loops-over-models.md): `ops.weights(model)`, whose gradients `ops.gradients()` takes, and `ops.update(model, gradients)` with the model's own optimizer.
4. **One step for models of one architecture.** Two models whose passes are equal (checkpoints of one run) have the same step graph. A signature by the pass's hash, with the stores given at each run, would compile it once.
5. **The work kept twice.** A model in bfloat16 keeps its weights' casts in its prediction step and again in a Computation's step: half its weights' bytes. One kept part for several steps ([the work on weights kept](2026-12-29-work-on-weights-kept.md#open-questions), open question 3) would share them.
6. **A model as a layer of another** (Keras's nested models), to fine-tune an imported backbone: a feature of its own, with training. Answered (2026-12-31) by [a model inside another](2026-12-31-nested-models.md): `gw.layers.Nested({ model, outputs, trainable, training })` holds any model, built with layers or imported, as a layer of another, cut after layers named as its `summary()` lists them, its weights the outer model's own, frozen or trained; MobileNetV3-Small's ImageNet network through ONNX fine-tunes so beside PyTorch in the zoo.
7. **Models in sections:** the pass cut by sections, and run stage by stage.

## Risks

- **New batch sizes compile.** A pass of a large network at a new batch size is a new signature. Its step is planned and prepared as `predict()`'s is for a new batch size. Its kernels are found by their source where `predict()` compiled them already. Step 3 measures a first run.
- **The backward pass's memory.** An input's gradient keeps the forward pass's values for the run, as a training step does, without the weights' gradients and the optimizer's state. ResNet-50 at batch 32 needs about a training step's memory.
- **A large pass costs a copy** of its nodes once per signature (GPT-2 small's graph has thousands): step 3 measures it with the first run.
- **Shape rules on a concrete batch.** A few rules treat the batch symbol apart (`split`, `slice` along the batch). A pass made concrete is checked again by every rule, and step 1's tests over every kind of layer, bit for bit, find any rule that gives another shape.
- **Second derivatives through a composite op's gradient** run its decomposition: correct, but larger and slower (the gradients plan's risk).

## Not in this plan

- A model's `fit()`, `evaluate()`, `generate()` or decoding pass inside a Computation.
- Writing a model's weights from a Computation.
- Models nested as layers of a model.
- An eager `predict` (`gw.ops.eager.predict`).
