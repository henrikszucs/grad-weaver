# Plan: A training loop of one's own over a model

**Status:** done (2026-12-30): every step, and the documents; the [open questions](#open-questions) stay the owner's. The owner asked for this plan on 2026-12-30, from open questions 2 and 3 of [a model in a Computation](2026-12-30-models-in-computations.md#open-questions) (the training pass, and gradients with respect to a model's weights) and open question 3 of [gradients in a Computation](2026-12-29-gradients-in-computations.md#open-questions) (optimizers outside `fit()`). The owner took it on 2026-12-30, to carry through and then merge `dev` into `main`; the [decisions](#decisions-proposed) stood as proposed. Step 1 done (2026-12-30): `ops.predict(…, { "training": true })`, `ops.weights`, `ops.loss`, `ops.update` and `ops.gradients` of a record on the CPU. A loop that writes `fit()`'s step out leaves `fit()`'s every variable (weights, masters, statistics, optimizer state) and count of steps bit for bit on `"js"` and on `"wasm"`: for dense, convolution with batch normalization, attention, LSTM, dropout, regularized (with a layer's own term), shared-layer and two-output networks at batches 1, 3 and 7; for every optimizer in forms "keras" and "pytorch" (Lion in "keras", its one form), with a schedule, `clipNorm`, `clipValue`, weight decay and `ema`; in bfloat16 with masters, float16 without loss scaling, and float64; with sample weights and loss weights. `fit()` and a checkpoint go on from where a loop left a model, and a model imported with an optimizer and no losses trains with a loss of one's own. The gradients with respect to `ops.weights()` are the interpreter's bit for bit, and within 1e-6 of central differences in float64 (not for the regularizers' terms, which a model of float64 calculates in float32, as `fit()` does). Tests in four files of `tests/unit/ops/` (`computation-training*.test.js`), the models in `tests/helpers/training-loops.js`. Step 2 done (2026-12-30): a group of the GPU cases, `tests/cases/webgpu/computation-training.js`, passes in Node on `"webgpu"`, `"vulkan"` and `"cuda"` on the RTX 3090, and in Edge on WebGPU (on the GPU and on SwiftShader) and on WebGL (its last configuration): a loop of SGD with momentum leaves the weights and state of `fit()`'s step on the GPU and of the CPU's loop within float32 (dense, convolution with batch normalization, attention, LSTM; Adam's first steps follow the gradients' signs alone, which a GPU may round otherwise where a gradient is near 0); a model in bfloat16 runs its products and convolutions on the matrix units where the device has them; a model trained by a loop holds no more of the GPU's memory than one trained by `fit()` (equal on `"webgpu"` and `"vulkan"`, 384 MiB against 480 MiB on `"cuda"` for 96 MiB of weights), each measured from its creation, since the weights and the optimizer's state are made as a model first trains; and `predict()` after a loop runs its kept work again. Step 3 done (2026-12-30): in the zoo, ResNet-18's and DeiT-tiny's training step through a loop is as far from PyTorch's as `fit()`'s, on every backend and precision, and a benchmark times a loop's step at `fit()`'s on every backend, at or under a loop of PyTorch's own on the GPUs ([what was found](#step-3-real-models-and-the-time-what-was-found-2026-12-30)). Step 4 done (2026-12-30): `examples/image/adversarial-training/` imports the MNIST tutorial's network twice from its file before it trains, trains one copy by `fit()` and the other by a loop of adversarial training (the code of [Goal](#goal), with `ops.loss()` of the two training passes), and measures both on 1,000 test images moved against each by FGSM at six values of epsilon: on `"cuda"` the loop's copy is right on 97.8% of them as they are (98.4% by `fit()`), 90.6% at an epsilon of 0.1 (75.7%) and 74.6% at 0.2 (30.2%). On one thread of `"wasm"` it trains on 6,000 images, 11 s by `fit()` and 38 s by the loop, 80 s in all: CI's examples job runs it. Step 5 done (2026-12-30): `docs/architecture/model.md` (a model in a Computation, and the optimizer's state declared without losses), the website's Optimizers page (a training loop of one's own) and the news of 0.2.0, the benchmarks' README; the declarations, `api.md`, the website's page of ops on tensors, the source tree, `testing-and-tools.md`, AGENTS.md's helpers and `COVERS` came with steps 1 to 3. The open questions answered: 3 of [gradients in a Computation](2026-12-29-gradients-in-computations.md#open-questions), for a model's weights, and 2 and 3 of [a model in a Computation](2026-12-30-models-in-computations.md#open-questions); the core plan's answer to eager mode names the loop. `GRADWEAVER_STRICT=1 npm run test:all` passes on Node 26.13 on Windows (7,956 tests, 178 skipped: the 32 more than before this plan are the new group's four cases in the WebGL configurations before the last; Firefox and WebKit included), and so does `GRADWEAVER_STRICT=1 npm run test:wasm` (2,559 tests, 4 skipped).
**Date:** 2026-12-30
**Related:** [a model in a Computation](2026-12-30-models-in-computations.md) (`ops.predict`, the models' stores read in place, the call queues); [gradients in a Computation](2026-12-29-gradients-in-computations.md) (`ops.gradients`); [eager ops](2026-12-28-eager-ops.md) (a Computation: its signatures, where it runs, its kept steps); [the work on weights kept](2026-12-29-work-on-weights-kept.md) (work on the weights alone, kept until a weight is written); [the model zoo](2026-12-20-model-zoo.md) (a training step beside PyTorch's); [core architecture](../2026-11-27-core-architecture.md) ("Automatic differentiation", eager mode).

## Goal

A Computation trains a model with a loss of one's own. In its `call()`:

- **`ops.predict(model, inputs, { "training": true })`** runs the model's training pass: dropout on, batch normalization on the batch's statistics, which it updates.
- **`ops.weights(model)`** gives the weights the optimizer trains, as values of the call, so that `ops.gradients` takes gradients with respect to them.
- **`ops.loss(model, outputs, targets)`** gives what `fit()` minimizes for those outputs: the model's losses, and what its layers add (regularizers, `addLoss()`).
- **`ops.update(model, gradients)`** applies the model's own optimizer to its weights: its rule, learning rate and schedule, clipping, weight decay, averages and master weights, its state kept in the model.

The step reads and writes the model's weights where the model keeps them, so nothing is copied, and `fit()`, `predict()` and a checkpoint go on from where the loop left the model. That gives what `fit()` cannot express:

- **Losses that need more than outputs and targets:** adversarial training (a loss on inputs moved along their own gradient), a gradient penalty (WGAN-GP, R1), consistency between two views of one image, contrastive losses over a batch.
- **Several models in one step:** distillation (a teacher's predictions, a student's update), a GAN's alternating updates written by hand, an encoder trained through a fixed decoder.
- **Fine-tuning an imported model** with a loss that it was not given, or only some of its weights (the gradients of the others left out).

```js
// Adversarial training (Goodfellow et al., 2015): each batch trains on its images and on copies
// moved against the weights of that step (FGSM). The classifier gives a score per digit and was
// created or imported with an optimizer; labels are one-hot.
using train = new gw.ops.Computation({
    "models": [classifier],
    "call": (ops, images, labels, epsilon) => {
        const crossEntropy = (scores) => ops.neg(ops.reduceMean(ops.reduceSum(ops.mul(ops.logSoftmax(scores), labels), [1])));
        const [toward] = ops.gradients(crossEntropy(ops.predict(classifier, images)), [images]);
        const moved = ops.stopGradient(ops.clip(ops.add(images, ops.mul(ops.sign(toward), epsilon)), 0, 1));
        const loss = ops.mul(ops.add(
            crossEntropy(ops.predict(classifier, images, { "training": true })),
            crossEntropy(ops.predict(classifier, moved, { "training": true }))
        ), 0.5);
        ops.update(classifier, ops.gradients(loss, ops.weights(classifier)));
        return [loss];
    }
});
for (const [images, labels] of batches) {
    const [loss] = await train.run([images, labels, 0.1]);
}
```

And a step of `fit()` written out, which gives `fit()`'s weights:

```js
const outputs = ops.predict(model, [x], { "training": true });
ops.update(model, ops.gradients(ops.loss(model, outputs, [y]), ops.weights(model)));
```

**Done when:**

- On the CPU, a loop that minimizes `ops.loss()` gives `fit()`'s weights, optimizer state, batch normalization statistics and step count bit for bit on `"js"` and `"wasm"`, batch after batch:
    - for every built-in optimizer (SGD with momentum and Nesterov's, RMSprop, Adagrad, Adadelta, Adam, AdamW, Adamax, Nadam, Lion), in forms "keras" and "pytorch";
    - with a schedule, `clipNorm` and `clipValue`, weight decay, `ema`;
    - for models with dropout, batch normalization, regularizers and `addLoss()`, sample weights, several outputs, in float32 and in bfloat16 with float32 masters;
    - and `fit()` after the loop goes on as if `fit()` had run every batch: the same weights, schedule and random numbers, and a checkpoint resumes either.
- Gradients with respect to `ops.weights()` are the interpreter's bit for bit on the CPU, and within 1e-6 of central differences in float64.
- On a GPU, the loop's weights after several steps are within float32 of the CPU's, as `fit()`'s are; a model in bfloat16 runs its products on the matrix units where the device has them; the step holds no copy of the weights or of the optimizer's state, counted where the GPU's memory is made.
- The zoo's ResNet-18 and DeiT-tiny take a training step through a loop beside PyTorch's training step (its loss and each chosen weight's change, as `fit()`'s step is compared), on every backend, in float32 and bfloat16.
- A loop's step is timed beside `fit()`'s step and beside a loop of PyTorch's own.
- An example, the declarations, the documents and the website show it.

## What exists

- **A model in a Computation** ([its plan](2026-12-30-models-in-computations.md)):
    - `ops.predict(model, inputs)` copies the model's prediction pass into the call's graph at the call's batch (`src/ops/eager/predict.js`). Each variable is declared once per model, `<k>/<name>` (k the model's place in `models`), and read once, whatever the number of passes (`readOf()`).
    - The step reads the models' stores through `JoinedVariables` (`src/core/runtime/variables/joined.js`), which already has the stores' write methods (`set`, `place`, `setDevice`).
    - What a Computation reads of a model is behind the symbol of `src/ops/eager/models.js`, which `src/model/computation-side.js` implements.
    - A run takes its turn in each model's call queue beside other predictions (`beside: true`).
    - `makeStep()` (`src/ops/eager/step.js`) refuses an `assign` and any variable that `ops.predict` did not declare.
- **The training pass is in every model's graph.** `buildModel()` (`src/model/build/index.js`) emits it whether or not the model has losses, and keeps:
    - its outputs (`parts.outputs.training`);
    - what its layers added to the objective (`parts.extraLosses`: regularizers, `addLoss()`);
    - its assigns (`parts.trainingAssigns`: batch normalization's moving statistics, those of a shared layer chained by `chainedAssigns()`, `updates.js`).
    
    Its random numbers come from the input `RANDOM_STEP`, which `fit()` feeds with the model's count of training steps; each draw has a stream of its own (the attribute `stream`).
- **`fit()`'s objective and update** (`src/model/build/finish.js`):
    - the objective is the weighted mean losses (`reduceMean`, divided by the mean sample weight where weights are given, times `lossWeights`), plus `extraLosses`;
    - gradients with respect to the reads of trainable variables (`variableGradients()`, `phases.js`);
    - `optimizerUpdate()` (`scope.js`): unscale where the loss is scaled, `optimizer.clip()`, then `optimizer.apply()` inside `withMasterReads()` (reads give the float32 masters) and the scope "optimizer", and the averages of `ema`;
    - the learning rate is the graph input `optimizer:learningRate`, which `steps.js` feeds per batch: `optimizer.learningRateAt(step) * rateScale`. The count of training steps goes up as a batch starts, and back down if it fails.
- **The optimizer's state is variables of the model's graph:** `optimizer/<variable>/<slot>` and `optimizer/step` (`updateCount()`), declared by `optimizer.apply()` through `graph.addVariable()`. A checkpoint (`export({ "optimizer": true })`) keeps them, and `{ step, epoch, rateScale }`.
    - They are declared only where the model has losses (`finish.js`: `optimizer && losses.length > 0 && !phased`). A model imported with an optimizer and no losses has none.
    - `graph.variableName` renames what is declared; phases name their optimizers' state with it (`stateName()`, `phases.js`).
- **Split training already updates from gradients given as inputs** (`split.js`): its "update" step is `optimizerUpdate()` on `ops.input` values.
- **Today, a user who wants a loss of their own** writes the network again as a function of its weights in a Computation, gives it `getWeights()`'s values, writes Adam by hand, and sets the weights back with `setWeights()`: two copies of the weights, and an optimizer that `fit()` and checkpoints know nothing of.

## Design

### The training pass

- **`ops.predict(model, inputs, { "training": true })`** copies the model's training pass, where it copies its prediction pass by default. Its outputs are those of `predict()`'s array form, or the first one.
- **Its assigns are the call's.** Batch normalization's moving statistics are written when the run ends. A second training pass of the same model in the call reads what the first assigned, as PyTorch's second forward pass in training mode does (the chain of `chainedAssigns()`).
- **Its random numbers:**
    - the first training pass of a model in a call draws what `fit()`'s batch at the model's count of training steps draws, from the same streams;
    - each further one draws from streams of its own (the stream's name followed by the pass's number), so that two views of an image get two dropout masks.
- **Refused:** `"training"` with `weights` other than "declared" (`fit()` trains the declared weights).

### `ops.weights`

- **`ops.weights(model)`** gives a record, name → value, of the weights its optimizer trains (`trainable`), named as `getWeights()` names them. They are the reads that `ops.predict` uses for the same model in the call, so a gradient with respect to one goes through every pass of the call that reads it.
- A weight kept with a float32 master gives its master, the value that the optimizer reads.
- **`ops.gradients(target, sources)`** takes such a record too, and gives one of the same names; it keeps taking an array and giving one.

### `ops.loss`

- **`ops.loss(model, outputs, targets, { sampleWeight })`** gives `fit()`'s objective for one training pass, a float32 scalar:
    - `outputs`: every output of a training pass of that model in the call (its array form, or the one value of a model with one output);
    - `targets`: one per output that has a loss, in the shape and dtype that `fit()` takes for it;
    - the model's losses, weighted as in `fit()`, plus what the layers of that pass added (regularizers, `addLoss()`).
- **A model without losses** gives only what its layers added (0 where they add nothing), so that a loss of one's own adds `ops.loss(model, outputs)` to keep the model's regularizers.
- **It is `finish.js`'s code,** taken out into a function that both call, so that the same ops come out in the same order.
- **Refused:** values that are not every output of a training pass of that model in the call, missing targets or targets of the wrong shape or dtype, and a model with phases (its objectives are per phase).

### `ops.update`

- **`ops.update(model, gradients)`** emits the model's optimizer update into the call's graph, with `optimizerUpdate()` as `fit()` emits it:
    - `gradients`: a record, a weight's name → its gradient, of the weight's shape (in its dtype or its master's). The weights it leaves out are not updated: nothing is written to them or to their optimizer state, and weight decay leaves them as they are. The step count of the optimizer (`optimizer/step`) counts every update.
    - The state is the model's: the update's variables are named `<k>/optimizer/...`, through `graph.variableName`, and read and written in the model's store under the names that `fit()`'s step uses.
    - The learning rate is an input of the step, fed at each run with `optimizer.learningRateAt(step) * rateScale` from the model's count, as `fit()` feeds it; `reduceOnPlateau`'s scale holds.
- **Writes land when the run ends.** Every read in the call sees the weights as they were when the run started: an `ops.predict` after `ops.update` in the same call reads the weights before the update.
- **A run that updates a model counts as one of its training steps:**
    - the count goes up as the run starts and back down if it fails, as for a batch of `fit()`;
    - the schedule, the random numbers of the next training pass and a checkpoint follow it.
- **Refused, each with a message that says what to do:**
    - a model without an optimizer (it names `gw.model.import(source, { optimizer })`);
    - two updates of one model in a call;
    - a gradient of a name that is not a trained weight, or of the wrong shape;
    - and for now: a model with phases, an optimizer with `accumulationSteps` above 1, an optimizer that scales its loss (`lossScale`, which "auto" does where the training pass calculates in float16), and a model on several resources (see [Open questions](#open-questions)).

### The model's build

- **A model with an optimizer and no losses declares the optimizer's state:** its build emits `optimizerUpdate()` on gradients given as inputs, as split training's update step does. Nothing runs that pass; it declares the variables and their initial values, which a checkpoint then keeps.
- A model with losses declares them already, through its training step.

### The step and its turn

- **The step may assign** what `ops.update` and the training passes emitted, and nothing else (`makeStep()` checks a list of them, as it checks the variables).
- **The view writes in place:** the step's assigns go through `JoinedVariables` into each model's store. The stamps change, so the work kept on those weights by any step (`predict()`'s, the Computation's own) runs again.
- **A run that writes takes its turn alone,** as a batch of `fit()` does: after the calls made before it, and before those made after it, not beside predictions. A run that only reads takes its turn beside them, as now. From a callback of `fit()`, it runs at once, as `setWeights()` does.
- **The kept steps:** a Computation that updates a model is one step per signature, as any Computation is; compiling it costs about what compiling `fit()`'s training step does.

### Which models

Every model that `fit()` trains on one resource:

- built with layers, of every kind, with a precision plan, master weights, `trainable` chosen by name;
- imported (ONNX, Keras, TensorFlow.js, PyTorch's files, model.gw), with an optimizer given at import;
- with `generation: true` (its training pass).

Not, for now: models with phases, models on several resources, optimizers that accumulate or scale. A model with integer weights (int8, int4) trains as far as `fit()` trains it.

### Declarations

`src/types/ops.d.ts`:

```ts
export interface ComputationPredictOptions {
    weights?: "declared" | "master" | "average";
    /**
     * The training pass: dropout on, batch normalization on the batch's statistics, which the
     * run updates; its random numbers follow the model's count of training steps. Default: false.
     */
    training?: boolean;
}
/** The options of ops.loss() in a Computation's call(). */
export interface ComputationLossOptions {
    /** One weight per sample, of shape [batch], as fit()'s sample weights. */
    sampleWeight?: SymbolicTensor;
}
export interface ComputationOps extends OpBuilder {
    gradients(target: SymbolicTensor, sources: SymbolicTensor[]): SymbolicTensor[];
    gradients(target: SymbolicTensor, sources: Record<string, SymbolicTensor>): Record<string, SymbolicTensor>;
    /** The weights that the model's optimizer trains, by getWeights()'s names: masters where kept. */
    weights(model: model.Model): Record<string, SymbolicTensor>;
    /** fit()'s objective for the outputs of a training pass: the model's losses and what its layers add. */
    loss(model: model.Model, outputs: SymbolicTensor[], targets?: SymbolicTensor[], options?: ComputationLossOptions): SymbolicTensor;
    /**
     * The model's optimizer applied to the weights given, by name: written, with its state,
     * when the run ends. A run that updates a model is one of its training steps.
     */
    update(model: model.Model, gradients: Record<string, SymbolicTensor>): void;
}
```

## Steps

1. **On the CPU.**
    - `ops.predict(…, { "training": true })`, `ops.weights`, `ops.loss`, `ops.update` and `ops.gradients` of a record (`src/ops/eager/`, new files beside `predict.js`), and what the model side gives them (`src/model/computation-side.js`: the training pass, the objective's parts, the optimizer, the count and rate per run).
    - `finish.js`'s objective taken out into a function of its own; the build's declaration of the optimizer's state without losses.
    - The step's assigns, and the queue's turn alone for a run that writes.
    - Tests in `tests/unit/ops/` (`computation-training.test.js` and more as they grow), the models in a helper of their own (`tests/helpers/training-loops.js`: a loop that writes `fit()`'s step out, and `fit()` on the same batches):
        - `fit()`'s weights, state, statistics and count bit for bit for every optimizer and option of [Done when](#goal), at batches 1, 3 and 7;
        - `fit()` after the loop, and a checkpoint taken from it;
        - gradients with respect to `ops.weights()` against the interpreter and central differences in float64;
        - weights left out, two training passes, a training pass beside a prediction, an update and a read in one call;
        - the turns in the queue;
        - the refusals.
2. **On the GPUs.** A group of the GPU cases, `tests/cases/webgpu/computation-training.js`, in Node on `"webgpu"`, `"vulkan"` and `"cuda"` and in the browsers on WebGPU and WebGL (its last configuration, as each case opens a resource of its own):
    - a loop beside `fit()` and beside the CPU, within float32, for a dense network, a convolution with batch normalization, attention and an LSTM;
    - a model in bfloat16 on the matrix units;
    - no copy of the weights or of the optimizer's state;
    - `predict()` after the loop, its kept work run again.
3. **Real models, and the time.**
    - The zoo's ResNet-18 and DeiT-tiny take their training step through a loop (`train.loop` in their tests, `harness/runs.js`), compared with PyTorch's training step as `fit()`'s step is, on every backend, in float32 and bfloat16.
    - A benchmark, `tests/bench/training/custom-loop.mjs` (in the catalog): a training step of the benchmarks' networks and of ResNet-18 by `fit()` and by a loop, on every backend, beside a loop of PyTorch's own on its CPU and CUDA.
4. **An example:** `examples/image/adversarial-training/`, which trains the MNIST tutorial's network by `fit()` and, from the same start, by adversarial training in a loop (the code of [Goal](#goal)), then measures both on the test images and on their FGSM copies at several values of epsilon. If it trains in about a minute on one thread of `"wasm"`, CI's examples job runs it.
5. **The documents:** the declarations, `docs/architecture/api.md` and `model.md` (the state declared without losses), the website's page of ops on tensors (a training loop) and its Optimizers page, `examples/README.md` and the image examples' README, `testing-and-tools.md` and the source tree, AGENTS.md's helpers, `COVERS`; this plan moved to `done/` with its record, and the open questions it answers marked; `GRADWEAVER_STRICT=1 npm run test:all` and `npm run test:wasm`.

### Step 3: real models and the time, what was found (2026-12-30)

- **The zoo.** ResNet-18 and DeiT-tiny take their training step a second time from the same weights, through a loop (`step.loop` of a spec, `stepThroughLoop()` of `tests/zoo/harness/computations.js`: `ops.predict()` of the training pass, `ops.loss()`, `ops.update()` of `ops.gradients()` of `ops.weights()`), compared with PyTorch's step as `fit()`'s is: its loss and each weight's change, batch normalization's averages too, on `"js"`, `"webgpu"`, `"vulkan"` and `"cuda"`, in float64, float32 and bfloat16 (not float16, whose loss a loop does not scale). The loop's distances from PyTorch's float64 are `fit()`'s on every backend and precision: ResNet-18's loss in float64 is 1.66e-16 from it (PyTorch's own float64 on CUDA 9.98e-16); a batch normalization's moving mean changes by 4.41e-8 from PyTorch's float64 by either, in float64, since its state is kept in float32 in every precision; DeiT-tiny's worst weight change in bfloat16 is 7.90 times PyTorch's own distance by either, within the zoo's 10. Both test files pass on the four backends in 140 s.
- **The time** (`node tests/bench/training/custom-loop.mjs`, float32, random batches held on the host, on the RTX 3090 and 8 threads of the CPU; ms of a step, `fit()`'s and a loop's that writes `fit()`'s step out, after a warm-up of 8 s on a GPU, the least of three rounds in turns, the first way of a round the other one of the round before):

    | ms per step (`fit()` / a loop) | mnist-cnn (128) | cifar10-cnn (128) | shakespeare (64) | ResNet-18 (32) |
    | --- | --- | --- | --- | --- |
    | `"js"` | 118.1 / 113.7 | 194.3 / 193.0 | 130.8 / 129.1 | 283.0 / 281.4 |
    | `"wasm"` | 38.8 / 38.0 | 74.7 / 73.4 | 61.1 / 60.6 | 108.1 / 111.0 |
    | `"webgpu"` | 0.79 / 0.69 | 1.36 / 1.08 | 1.43 / 1.44 | 2.53 / 2.51 |
    | `"vulkan"` | 1.41 / 1.47 | 2.36 / 2.46 | 1.83 / 1.81 | 3.47 / 2.93 |
    | `"cuda"` | 1.25 / 1.21 | 2.47 / 2.37 | 2.45 / 2.38 | 4.81 / 4.72 |
    | PyTorch's loop, CPU | 15.6 | 24.2 | 14.4 | 123.1 |
    | PyTorch's loop, CUDA | 1.92 | 2.48 | 3.69 | 6.31 |

    - **A loop's step takes `fit()`'s time,** within a few percent, on every backend. Where it is faster (cifar10-cnn on `"webgpu"`, ResNet-18 on `"vulkan"`), it is `fit()`'s dataset, which makes each batch of its samples on the host while the GPU works, where the loop's batches were made before.
    - **On the GPUs** both are at or under PyTorch's loop on CUDA. **On the CPU,** `"wasm"` takes 2.4 to 4.2 times PyTorch's step for the benchmarks' networks, and less than PyTorch's for ResNet-18.
    - **A first version of the benchmark** timed each way once, 20 steps after 5 and `fit()` first: the GPUs' times of the two ways were apart by up to five times, either way (cifar10-cnn on `"webgpu"`, `fit()` 6.12 ms and a loop 1.16; ResNet-18 on `"vulkan"`, 10.1 and 4.57), the RTX 3090's clocks rising during the run and not the ways (it climbs from about 800 MHz over seconds of work). The warm-up and the rounds in turns are why the table agrees.

## Decisions (proposed)

1. **The names:** `ops.weights`, `ops.loss`, `ops.update`, and `{ "training": true }` for `ops.predict`.
2. **The model's own optimizer and state,** not an optimizer given to the Computation. One state serves `fit()` and the loop, a checkpoint keeps it, and the schedules, master weights and averages are those of the model.
3. **Writes land when the run ends;** every read of the call sees the run's start. One rule, whatever the order of the call's ops; an update whose result is used in the same call (MAML) is an [open question](#open-questions).
4. **A run that updates a model is one of its training steps:** it counts, its schedule moves, and its training passes draw `fit()`'s random numbers.
5. **A further training pass draws numbers of its own,** and its statistics chain after the first's.
6. **`ops.loss` is `fit()`'s objective,** from the same code, so that a loop and `fit()` agree bit for bit.
7. **A model with an optimizer and no losses declares the optimizer's state** (its memory too: Adam holds two values per weight), so that an imported model can be trained with a loss of one's own.

## Open questions

1. **Optimizers on tensors without a model:** the library's optimizers over values a Computation holds itself (`optimizer.step(ops, weights, gradients, state)`?). It needs a Computation with variables of its own, kept on its resource between runs.
2. **Loss scaling in a loop** (float16), as PyTorch's GradScaler: a scale that `ops.loss` multiplies by and `ops.update` divides by, the step skipped where a gradient is not finite.
3. **Gradient accumulation over runs:** an optimizer with `accumulationSteps`, whose sums are its state.
4. **Phases:** `ops.update(model, gradients, { phase })`, each phase's optimizer and state.
5. **Models on several resources:** the replicas given the primary's weights after a run that writes; a loop whose batch is divided among them.
6. **A learning rate given in the call,** and gradients with respect to it (hypergradients).
7. **Weights given to a pass:** `ops.predict(model, x, { "weights": record })`, the pass computed with values of the call in place of the model's weights (`torch.func.functional_call`), for MAML and influence functions.
8. **Metrics and callbacks for a loop:** `ops.metrics(model, outputs, targets)`, and the loop's steps in the model's history.

## Risks

- **Bit for bit with `fit()`** needs the same graph: the same ops in the same order, the gradients summed in the same order. `ops.loss` and `ops.update` are `fit()`'s own code for that reason, and step 1 tests it for every optimizer and option; where a difference is in the order of autodiff, the loop's gradients are still the interpreter's, and the plan records it.
- **A loop's step may be slower than `fit()`'s:** `fit()` starts the next batch before the last one's losses are read, and a loop that awaits its loss at each run does not. The benchmark measures both; a loop that does not read its loss each run starts its next as `fit()` does. (It was not slower: [step 3](#step-3-real-models-and-the-time-what-was-found-2026-12-30), whose loop reads the loss of a round's last run.)
- **Memory:** a model imported with an optimizer and no losses now holds the optimizer's state from its build.
- **A run that writes takes its turn alone,** so predictions of the same model wait for it.

## Not in this plan

- A Computation's own variables, and optimizers over them ([open question 1](#open-questions)).
- A model as a layer of another (Keras's nested models), and training in sections.
- Loss scaling, accumulation, phases and several resources in a loop, until their open questions are taken up.
