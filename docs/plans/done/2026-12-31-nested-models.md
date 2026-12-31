# Plan: A model inside another, to fine-tune an imported network

**Status:** done (2026-12-31): every step, and the documents; [open questions](#open-questions) 1, 2 and 10 were decided as proposed, the others stay the owner's. The owner asked for this plan on 2026-12-31, from open question 6 of [a model in a Computation](2026-12-30-models-in-computations.md#open-questions), and took it on the same day, to carry through on `dev`; the [decisions](#decisions-proposed) stood as proposed (the name `Nested`; `training` by default the inference pass where the layer is frozen; after 0.2.0). Step 1 done (2026-12-31): `gw.layers.Nested` on the CPU. A model of one `Nested` layer predicts as the model it holds, bit for bit on `"js"` and on `"wasm"` at batches 1, 3 and 7, for dense, convolution with batch normalization, attention, LSTM, two-input and two-output networks, phases and `generation: true`; for models imported from a model file, ONNX, Keras and TensorFlow.js; in bfloat16 and float16 with masters, and with int8 and int4 weights (codes and scales never train). Its `fit()` leaves every weight and average of the held model's own `fit()` with SGD (momentum) and Adam, regularized and shared networks too, and the same layers nested beside a new last layer train as the flat model does. Frozen, `training`, the cut by `outputs` (refusing an unknown name and a layer that calculates nothing in a pass), `trainable` as a function (asked only about the weights that could train, a weight the held model froze among them), a narrow weight given a master, `share()`, a model nested twice and by two layers, the terms its layers add to the objective, the second stage and what it refuses are tested. `copyNodes()` moved to `src/core/graph/copy.js`. Step 2 done (2026-12-31): a model that holds a `Nested` layer is saved and imported bit for bit, its summary's layers kept, and from a checkpoint it trains on as it would have; its ONNX export read back predicts as it; PyTorch's export runs in PyTorch, the nested model's layers submodules of the layer's (nested twice too); Keras's and TensorFlow.js's exports refuse it, naming the layer. That freezing froze a weight is the variable's own note (`Variable.frozen`): saved with the graph where true (no format raised, since a reader that does not know it keeps the weight frozen, as before), carried by upgrades and precision plans, and set by the ONNX import for the parameters its `trainable` leaves out (not a `BatchNormalization`'s statistics). So a model read back from a file, or the first stage of fine-tuning saved, nests again with every weight it could train. `importWeights()` finds the nested layers' weights in GradWeaver's layout and in PyTorch's, as modules under the layer's, and `names` takes the `Nested` layer's name or one of its layers' (the longest wins). `compile.precision`, `gw.precision.apply()` and `suggest()` over the nested names give what they give the same layers in one model, bit for bit, and so does a held model's own plan under the outer model's `compile.precision`. Replicas, rounds and sections (placed by the `Nested` layer's name, by its layers', or both, a layer's own name winning), phases whose `trains` names nested weights, `ops.predict()` and a training loop in a Computation agree bit for bit with the same layers in one model, or with `fit()`. A model that generates refuses the layer. Step 3 done (2026-12-31): the GPU cases (`tests/cases/webgpu/nested-models.js`) pass on `"webgpu"`, `"vulkan"` and `"cuda"` in Node, and in Edge on WebGPU and on WebGL (its last configuration), on the GPU and on SwiftShader. A held model on the CPU, or on a GPU, is copied into an outer model on a GPU bit for bit, and the outer model predicts and trains (SGD with momentum) within float32 of the same outer model on the CPU, for dense, convolution with batch normalization, attention, LSTM and two-input, two-output networks; frozen under a new last layer, the held weights and averages stay bit for bit, without state of the optimizer. In bfloat16 the held layers' convolution and product run on the matrix units of `"vulkan"` and `"cuda"`. Counted where the GPU's memory is made, a frozen held model's training step holds nothing more than its prediction on `"vulkan"` and `"cuda"` (98 KB more on `"webgpu"`, the new layer's training), and a trainable one 3 to 5 times the weights more (its gradients and Adam's state). In bfloat16 the work on the frozen weights (their casts, the batch normalization's arithmetic on its averages) is kept, and four more training steps write exactly the values that the same model without kept work writes: it is not done again. Step 4 done (2026-12-31): in the zoo, MobileNetV3-Small's ImageNet network through PyTorch's ONNX export, nested and cut at its pooled features under a new Dense layer of 100 scores, fine-tunes frozen (from the exporter's default file) and whole in inference mode (from the file that keeps its batch normalizations apart) beside PyTorch's network cut the same, on `"js"`, `"webgpu"`, `"vulkan"` and `"cuda"`, in float32 and bfloat16, within the zoo's rules; the frozen run changes no weight of the network, and its training step holds no gradient of a convolution. A benchmark times its steps and its prediction beside PyTorch's: with the batch on the device, as PyTorch's is, a frozen step takes about half PyTorch's time on `"vulkan"` and `"cuda"` and a whole step three quarters or less, but by `fit()` a frozen step waits for its batches, 77 MB of float32 images stacked on the host and uploaded ([what was found](#step-4-real-models-and-the-time-what-was-found-2026-12-31); [open question 11](#open-questions)). Step 5 done (2026-12-31): the example, `examples/image/transfer-learning/`, learns from CIFAR-10's photos, not Fashion-MNIST's, which had little to transfer ([what was found](#step-5-the-example-what-was-found-2026-12-31)). A network trained on five classes, its file imported, nested up to its convolutions and frozen under a new last layer, learns the other five from 50 photos of each: 72.8% of their test photos right, 73.5% fine-tuned whole, against 60.6% for the same network from scratch, in 20 s on a GPU. On a CPU it takes minutes, so it stays out of CI's list. Step 6 done (2026-12-31): the documents. `docs/architecture/model.md` and `api.md` describe a model inside another, the source tree lists its files, and the core plan's loaded models point to it. On the website, the Models page has a section on it (where to cut, the second stage), the Import page one on fine-tuning an imported network (the cut found by the shapes `summary()` lists, the two stages, ONNX's batch normalizations and `optimize=False`), and the core layers' page and the API page a row each. Open question 6 of [a model in a Computation](2026-12-30-models-in-computations.md#open-questions) is answered. A circular import that step 1 made is gone: `src/model/weights.js` took `saveParts` from `build/index.js`, which imports `build/nested.js`, which imports `weights.js`; it now takes it from `build/saved.js`. `GRADWEAVER_STRICT=1 npm run test:all` passes on Node 26.13, every category, in 57 minutes: 8,079 tests, 218 of them skipped by design (WebGL's cases that open a resource of their own, which run in its last configuration alone, and its cases of NaN, the infinities and -0). `npm run test:wasm` passes too: 2,597 tests.
**Date:** 2026-12-31
**Related:** [a model in a Computation](2026-12-30-models-in-computations.md) (a model's pass copied into another graph; open question 6, this plan); [a training loop over a model](2026-12-30-training-loops-over-models.md) (the training pass copied, with its updates); [the ops and layers plan](2026-12-07-ops-and-layers.md) (layers that hold layers: `TimeDistributed`, `Bidirectional`); [the model formats plan](2026-12-12-model-formats.md) (imported models, `predictions`); [the model zoo](2026-12-20-model-zoo.md) (fine-tuning through ONNX; open questions 5 and 8); [the work on weights kept](2026-12-29-work-on-weights-kept.md) (a step's work on weights that do not change, done once).

## Goal

A network trained elsewhere becomes part of a new model: cut where its features end, given a new last layer, and trained frozen or whole. This is transfer learning, the usual way to train an image or text model on a few hundred examples.

```js
// A network trained elsewhere: here a MobileNet that PyTorch exported to ONNX, whose last layer
// gives ImageNet's 1,000 classes.
const imagenet = await gw.model.import(onnxBytes, { "channels": "last" });

// A new model around it: the network up to its pooled features, frozen, and a new last layer of
// 5 classes, which alone trains.
const input = new gw.layers.Input({ "shape": [224, 224, 3] });
const features = new gw.layers.Nested({
    "name": "backbone",
    "model": imagenet,
    // A layer's name, as imagenet.summary() lists it.
    "outputs": ["/avgpool/GlobalAveragePool"],
    "trainable": false
}).connect(input);
const flat = new gw.layers.Flatten().connect(features);
const scores = new gw.layers.Dense({ "name": "head", "units": 5 }).connect(flat);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [scores],
    "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 })
});
await model.fit(flowers, { "epochs": 5 });
```

**Done when:**

- `new gw.layers.Nested({ model })` puts any model into another: one built with layers, or imported from any format the library reads, with a precision plan or integer weights, on any resources.
- On the CPU, bit for bit, on `"js"` and `"wasm"`:
    - a model of one `Nested` layer predicts what the nested model's `predict()` gives, for every kind of model above, at batches 1, 3 and 7;
    - trained by `fit()`, it leaves every weight and average as the nested model's own `fit()` does;
    - layers nested beside a new last layer predict and train as the same layers in one model with the same weights;
    - a frozen nested model's weights stay as they were, and so do its averages where `training` is false.
- The outer model saves, imports, resumes from a checkpoint, and exports to PyTorch and ONNX as any model does. `getWeights()`, `setWeights()` and `importWeights()` reach the nested weights by their names.
- On a GPU:
    - results within float32 of the CPU's;
    - in bfloat16, on the matrix units where the device has them;
    - a frozen nested model at the start of the network keeps none of its values for a backward pass, and its work on its weights is done once.
- In the zoo, MobileNetV3-Small's ImageNet network fine-tunes as PyTorch's does, within the zoo's yardstick, in float32 and bfloat16, on the zoo's backends. It is imported from PyTorch's ONNX export, cut at its pooled features and given a new last layer, then trained frozen and trained whole. Its training step is timed beside PyTorch's.
- An example shows a nested network with a new last layer learning from few images better than the same network trained from scratch.
- The declarations, the documents and the website show it.

## What exists

- **Layers that hold layers** (`TimeDistributed`, `Bidirectional`; `buildInner()` in `src/layers/inner.js`). The held layer is built inside the outer layer's `build()`:
    - its variables are named `<outer>/<path>/<name>`;
    - freezing the outer layer freezes it;
    - the model gives it back with the outer layer.

    They hold layer objects, which an imported model does not have.
- **A model's passes are nodes of its graph** (`buildModel()`, `src/model/build/index.js`): the training, inference and (with masters) master passes; `parts.outputs`; `parts.trainingAssigns` (batch normalization's averages); `parts.extraLosses` (regularizers, `addLoss`).
- **`ops.predict()` copies a model's pass into another graph** (`copyNodes()` in `src/ops/eager/copy.js`; the training pass and its updates come from `trainingPassOf()` in `src/model/computation-training.js`):
    - each node is added again through the registry, with its op's version and its scope;
    - its reads become the call's;
    - its random streams are renamed;
    - the batch is made concrete.

    `src/ops/eager/` reads a model through a symbol (`MODEL_SIDE`), so it imports nothing of `src/model/`.
- **A new model can start from given values without drawing them:** `built.incoming` (`src/model/load.js`), which the runner's `ready()` places into the store one variable at a time. `keptWeights()` (`src/model/weights.js`) reads a model's weights as kept (masters unrounded), in groups.
- **A graph's layers by name:** `layersInGraph()` (`src/model/summary.js`) finds each layer's outputs from the scopes, for a model without layer objects. Precision plans name layers the same way (`src/precision/tensors.js`).
- **Only the Keras importer nests models:** it inlines a nested Functional or Sequential model, its layers named under the model's (`src/model/keras/structure.js`).
- **Fine-tuning today:**
    - a model written again with named layers, its weights loaded by name (`examples/getting-started/03-save-load-finetune.mjs`; the zoo's ports with `importWeights()`);
    - an imported model trained whole, with the ONNX import's `trainable` choosing its weights;
    - the zoo exports PyTorch's model with its new last layer already in place (`tests/zoo/harness/onnx.js`).

    An imported network cannot be cut and given a new last layer. ONNX's `outputs` picks among the file's own outputs (`chosenOutputs()`), and a model is not a layer.
- **Freezing is fixed when a model is created:** it is a layer's `trainable` option, which has no setter. The example's second stage builds a second model.
- **A frozen BatchNormalization normalizes with its averages** while the model trains, and keeps them (`LayerOptions.trainable` in `src/types/layers.d.ts`), as Keras's does.
- **An ONNX import normalizes as at inference in both passes.** BatchNormalization is read in inference form: its averages are variables that do not train (`src/model/onnx/import/ops/normalize.js`). Only Dropout differs between its training and inference passes (`src/model/onnx/import/ops/elementwise.js`). PyTorch's exporter folds each normalization into the convolution before it unless `optimize=False` (the zoo's open question 8).

## Design

### The layer

- **`new gw.layers.Nested({ model, outputs, trainable, training, name })`** is a layer like any other: it is connected, can be shared and frozen, and belongs to one model at a time.
- **`model`** is any model, made by `gw.model.create()` or `gw.model.import()`: with a precision plan or integer weights, with phases or generation, on any resources and distribution. It stays as it is. The outer model copies its weights when it is created, and the two then train apart. A model may be nested by several layers, each with weights of its own, and a nested model may itself hold nested models.
- **Its inputs:** one source per input of the nested model that its outputs need, in the model's order. Each source has that input's shape after the batch dimension, and its dtype. This is checked when the outer model is built, naming the input.
- **Its outputs:** the model's outputs, as its losses read them. For an import with `predictions` (a Keras model that ends in softmax), that means its scores, not what `predict()` gives. With `outputs`, they are the outputs of the layers named there instead, in that order. Several outputs are reached with `layer.output(index)`.
- **`share()`** runs the same weights on several inputs (a Siamese network). Each node draws its own random numbers, and the averages' updates are chained as any shared layer's are (`src/model/build/updates.js`).

### The pass in the outer model's graph

- **Copied node by node,** as `ops.predict()` copies a pass, with the batch kept a symbol:
    - in the outer model's training pass: the nested model's training pass where `training` is true, else its inference pass;
    - in the outer model's inference pass: its inference pass;
    - in the outer model's master pass: its master pass where it has one, else its inference pass, whose reads then give masters.
- **Reads** become reads of the outer model's variables. Each read in the nested model's pass becomes a read of its own, so that the gradients add up in the order the nested model's own training adds them.
- **Random numbers** come from streams of the nested node's own (`<node>:random<k>`), drawn at the outer model's count of training steps, as a built-in layer draws.
- **The training pass's updates** (batch normalization's averages) become assignments in the outer model's training pass.
- **The terms its layers add to the objective** (regularizers, `addLoss`) are added to the outer model's where something they depend on trains. A frozen nested model adds none, as a frozen layer's regularizer adds none.
- **Scopes:** each node keeps its layer's name under the `Nested` layer's, `<layer>/<scope>`. So `summary()`, `model.plan()`, the diagnostics, precision plans and sections see the nested model's layers by name.
- **With `outputs`, the cut:** a named layer's outputs are its values that another layer uses, or that are model outputs, as `summary()` finds them (`layersInGraph()`), in each pass. Only what those values need is copied. The layers after the cut leave no node, weight or update in the outer model.
- **Compile options** are the outer model's (`kernels`, `fusion`, `accumulate`, `precision`). The nested model's options stay with it.

### The weights

- **Each weight the copied pass reads becomes a variable of the outer model,** named `<layer>/<name>` (the name as the nested model's `getWeights()` gives it), of the same shape, dtype and master dtype.
- **Its value is the nested model's as it is kept** (masters unrounded), read when the outer model is created:
    - in the nested model's call queue, after the calls made before;
    - one group at a time, so that the host holds one group;
    - placed through `built.incoming`, so no starting value is drawn for it.
- **What is not copied:** the nested model's optimizer and its state, its losses, metrics, compile options and decoding pass.
- **Afterwards they are the outer model's weights:** reached by `getWeights()`, `setWeights()` and `importWeights()` by those names, saved, held by checkpoints and exported.

### What trains, and in which mode

- **`trainable`:** true (the default), false, or a function of a weight's name in the nested model. It decides for every weight the nested model could train, also one the model froze, as Keras's `trainable` set on a nested model sets every layer in it. What never trains: the training pass's state (batch normalization's averages), integers, and quantized weights' codes and scales. A narrow weight that trains gets a float32 master, as `Layer.addVariable()` gives one.
- **`training`:** true runs the nested model's training pass in the outer model's training step: dropout on, batch normalization on the batch's statistics, its averages updated. False runs its inference pass in every pass: dropout off, the averages used and kept (Keras's `training=False`, PyTorch's `eval()`). The default is false where `trainable` is false, as the library's frozen BatchNormalization behaves, and true otherwise. With `trainable` a function, the training pass is the nested model's as it was built.
- **A frozen nested model at the start of the network costs its inference pass alone.** Nothing upstream trains, so no backward pass goes through it and none of its values are kept for one. Its work on its weights alone (a bfloat16 plan's casts) is kept between training steps (`hoisting`), since no step writes those weights.
- **Changing what trains means nesting again.** The second stage of fine-tuning nests the first model in a new one with another `trainable`. Its weights' names gain a prefix:

    ```js
    const again = new gw.layers.Input({ "shape": [224, 224, 3] });
    const tuned = new gw.layers.Nested({ "model": model, "trainable": true, "training": false }).connect(again);
    const whole = await gw.model.create({
        "inputs": [again],
        "outputs": [tuned],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.00001 })
    });
    ```

### Where it does not go, at first

- **Generation:** a model with `generation: true` whose decoding pass goes through a `Nested` layer is refused, naming the layer (`NOT_STEPWISE`).
- **Keras's and TensorFlow.js's exports** write layers: they refuse a `Nested` layer by its name. The model file, PyTorch's and ONNX's exports work from the graph.
- **An ONNX file's normalizations stay in inference form.** For a nested ONNX import, `training` changes only its dropout. To fine-tune the whole network as PyTorch's does in `eval()`, export it with `optimize=False`, so that its normalizations stay apart from its convolutions. The documents say so.

### Declarations

`src/types/layers.d.ts`, which imports `model` for `Model`:

```ts
export interface NestedOptions extends Omit<LayerOptions, "trainable" | "shape" | "dtype"> {
    /**
     * The model this layer computes, made by gw.model.create() or gw.model.import(). Its weights
     * are copied when the model that holds this layer is created; that model's training does
     * not change it.
     */
    model: model.Model;
    /**
     * The layers whose outputs this layer gives, by their names in the model as its summary()
     * lists them, in this order: the model cut after them. Default: the model's outputs.
     */
    outputs?: string[];
    /**
     * Which of the model's weights train: true (the default), false, or a function of a
     * weight's name in the model ("block4/conv/kernel"). It decides for every weight the model
     * could train, also one it froze; running averages never train.
     */
    trainable?: boolean | ((name: string) => boolean);
    /**
     * Whether a training step runs the model's training pass (dropout, batch normalization on
     * the batch's statistics and its averages updated) or its inference pass (dropout off, the
     * averages used and kept). Default: false where `trainable` is false, else true.
     */
    training?: boolean;
}
/**
 * A model inside another: the passes of `model` as a layer, its weights the outer model's own,
 * named "<layer>/<name>". It takes one input per input of the model that its outputs need, in
 * the model's order.
 */
export class Nested extends Layer {
    constructor(options: NestedOptions);
}
```

### Where the code goes

- **`src/layers/nested/`:** `index.js` holds the class, its options and checks. Further files hold the copy of the passes, the cut by layer names, and the variables with what trains. Like `src/ops/eager/`, the folder reads a model through a symbol it defines (`NESTED_SIDE`), which `Model` implements in `src/model/nested-side.js`, so that `src/layers/` imports nothing of `src/model/`.
- **`copyNodes()` moves to a helper both use** (`src/core/graph/copy.js`). It keeps the batch a symbol where no batch is given, and renames streams by a function.
- **`buildModel()` gives `built.incoming` for the nested weights.** They are read in the nested models' queues at `ready()`. `rebuild()` and `withPrecision()` carry it, as they carry an import's.
- **Sections:** a nested node goes to the section of the longest prefix of its scope that `distribution.layers` names (`src/model/distribution/sections/place.js`). So the whole nested model can be placed by the `Nested` layer's name, or its inner layers by theirs.

## Steps

Each step ends with its tests, the documents the change touches (AGENTS.md's "What to update together"), a rebuilt `dist/` where `src/` changed, and a commit to `dev`.

1. **The layer, on the CPU.**
    - `src/layers/nested/` and the model's side, as above; `gw.layers.Nested` (`typeName` "nested"); the summary's rows; the declarations.
    - **Tests** in `tests/unit/layers/nested.test.js` (and `-models`, `-training`, `-edge-cases`), on `"js"` and under `npm run test:wasm`:
        - a model of one `Nested` layer gives the nested model's `predict()`, bit for bit, at batches 1, 3 and 7, for models:
            - built with dense layers; convolution with batch normalization and pooling; attention; an LSTM; two inputs and two outputs; phases; `generation: true`;
            - imported from a model file, ONNX, Keras and TensorFlow.js (files the library's own exports make);
            - with a precision plan (bfloat16 and float16, with masters), and with int8 and int4 weights;
        - the same layers in one model and nested beside a new last layer: predictions, and three training steps, bit for bit in every variable (without dropout);
        - `fit()` of a model of one trainable `Nested` layer against the nested model's own `fit()`, every weight and average, with SGD and Adam;
        - frozen: the weights unchanged bit for bit. `training: false` keeps the averages; `training: true` updates them as the nested model's own training pass does;
        - `outputs`: a cut gives the values of a model of the same layers up to it. The layers after the cut leave no weight. Unknown names are refused, and so is a layer that calculates nothing in a pass (a Dropout at inference), naming it;
        - `trainable` as a function; a weight the nested model froze, trained; a narrow weight given a master;
        - `share()`: the same weights, random numbers of each node's own, the averages' updates chained;
        - a model nested in a nested model (`<a>/<b>/<name>`); one model nested by two layers, each with weights of its own;
        - the nested model's regularizer and `addLoss` terms: kept where they train, left out where frozen;
        - the second stage, nesting again with another `trainable`;
        - the nested model unchanged by the outer model's training; the outer model's `create()` waiting behind a `fit()` of it;
        - what it refuses: not a model; a disposed one (at `create()` and at `ready()`); sources of the wrong count, shape or dtype; an unknown option; `trainable` neither a boolean nor a function; a pass that reads a graph input it is not given.
2. **Everything a model does, with one inside.** Tests for:
    - saving and importing, bit for bit; resuming from a checkpoint;
    - exporting to PyTorch (a case of `tests/reference/pytorch.test.js`, run in PyTorch) and to ONNX; Keras's and TensorFlow.js's exports refused, naming the layer;
    - `importWeights()` in GradWeaver's layout and in PyTorch's: the nested model's layer types where it has them, through `built.layers`' `inner`;
    - `compile.precision` of the outer model; `gw.precision.apply()` and `suggest()` over nested weights; a nested model with a plan of its own under the outer model's (`src/precision/earlier.js`);
    - several resources: replicas, rounds, and sections, placed by the nested layer's name and by its inner layers' names;
    - phases, whose `trains` takes the nested names;
    - `ops.predict()` and a training loop over the outer model in a Computation;
    - a model with `generation` refused, naming the layer.
3. **On the GPUs.** A group of the GPU cases, `tests/cases/webgpu/nested-models.js`, run in Node on `"webgpu"`, `"vulkan"` and `"cuda"`, and in the browsers on WebGPU and WebGL:
    - values within float32 of the CPU's, predictions and training, for every kind of nested model;
    - a frozen nested model with a new last layer, trained beside the CPU;
    - the outer model in bfloat16, on the matrix units of `"vulkan"` and `"cuda"`;
    - memory, counted where the GPU's memory is made (`countedMemory()`): a frozen nested model's training step holds no more than its prediction step and the new layer's training;
    - its kept work (a bfloat16 plan's casts of frozen weights) done once over several training steps;
    - weights copied from a nested model on the CPU to an outer model on the GPU.
4. **Real models, and the time.**
    - **The zoo**, `tests/zoo/fine-tuning.test.js`: MobileNetV3-Small's ImageNet network through PyTorch's ONNX export, imported with `channels: "last"`. It is nested with `outputs` at its pooled features, with a new Dense layer of 100 scores holding the weights of PyTorch's new `nn.Linear` (seeded). The data is CIFAR-100's images made 64 × 64, as in `mobilenet-v3.test.js`. Two runs of 30 steps of SGD with momentum:
        - the network frozen, from the default export, beside PyTorch's with `requires_grad=False` and `eval()`;
        - the whole network with `training: false`, from the export that keeps its normalizations apart (`optimize=False`), beside PyTorch's fine-tuning in `eval()`.

        Both run in float32 and bfloat16 (PyTorch's autocast), on the zoo's backends. They are compared by the zoo's yardstick (`harness/agreement.js`): the losses, and every weight's change. PyTorch's side goes in `tests/zoo/python/`, and the model's row in the zoo's plan.
    - **The time:** a new benchmark in the catalog, `tests/bench/zoo/zoo-fine-tuning.mjs`. On each backend, beside PyTorch's on its CPU and CUDA, in float32 and bfloat16, it times a frozen training step, a whole training step and a prediction of the nested network.
    - **Done when** the runs agree within the zoo's rules, and a frozen step's plan holds no gradient of the frozen network.
5. **The example**, `examples/image/transfer-learning/`:
    - a small convolutional network learns five of Fashion-MNIST's classes (T-shirt to coat), then is exported and imported again, as a network trained elsewhere would be;
    - a new model nests it up to its features, frozen, with a new last layer for the other five classes (sandal to ankle boot), trained on 50 images of each;
    - that model is then nested again, with every weight trained at a tenth of the rate;
    - beside it, the same network is trained from scratch on those 250 images;
    - each prints its accuracy on the test images of those five classes.

    It is done when the nested model is the more accurate. If it trains in seconds on a CPU (6,000 images there, as the adversarial examples have it), it goes into CI's list.
6. **The documents:**
    - `docs/architecture/model.md` ("Layers that hold layers" gains a model held), `api.md`, the source tree, `testing-and-tools.md` (the GPU group), `COVERS` in `tests/categories.js`;
    - the website:
        - a row on the core layers' page (`docs/website/pages/docs/layers/core.html`);
        - a section on the Models page (`models.html`), a model inside another;
        - a section on the Import page (`import.html`), fine-tuning an imported network: the cut, the two stages, batch normalization's mode, and ONNX's `optimize=False`;
        - the API row (`api.html`);
    - `examples/README.md`, the image examples' README, CI's list;
    - open question 6 of [a model in a Computation](2026-12-30-models-in-computations.md#open-questions), answered; this plan's record, with `npm run test:all` passing.

### Step 4: real models and the time, what was found (2026-12-31)

- **The zoo** (`tests/zoo/fine-tuning.test.js`, 58 s on the RTX 3090 and the CPU). On `"js"`, `"webgpu"`, `"vulkan"` and `"cuda"`, in float32 and, on the GPUs, bfloat16, both runs agree within the zoo's rules, each step's loss and each trained weight's change measured against PyTorch's float64. Our largest distance from it, as a multiple of PyTorch's own run's in the same precision (the yardstick allows 10), over the backends: in the frozen run 1.7 in float32 and 1.5 in bfloat16 (a loss), in the whole run 4.5 in float32 and 6.8 in bfloat16 (a loss; a weight's change at most 1.6 and 2.3 times). No weight of the frozen network changes, the training step of the frozen run holds no unit of a convolution's gradient, and every tensor that PyTorch's run trains is a weight of ours that changes. The library needed no change for it.
- **The rates.** The whole run trains at a tenth of the frozen run's rate, 0.001 with momentum 0.9: at 0.01, PyTorch's own run in bfloat16 diverged at step 16 (its loss 48.6, then 2e15, then not a number), and its float32 run parted from its float64 by 2% by step 20. A loss that is not finite in PyTorch's runs is written as `null` and is an error that names the run (`fineTuningRows()`), where the yardstick's envelope would have read it as a distance of 1 and passed every step after it.
- **The time** (`node tests/bench/zoo/zoo-fine-tuning.mjs`, each backend in a process of its own, then PyTorch's, within the same half hour; the RTX 3090, NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1; made-up 224 × 224 images; the baseline `tests/bench/baselines/2026-12-31-nested-fine-tuning.json`). Milliseconds, a step by `fit()` / the same step as a loop of one's own whose batch stays on the device, as PyTorch's does:

    | | float32: frozen step | whole step | prediction | bfloat16: frozen step | whole step | prediction |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | `"cuda"`, batch 128 | 29.35 / 4.25 | 49.90 / 25.66 | 4.44 | 29.46 / 3.82 | 41.08 / 18.74 | 4.03 |
    | `"vulkan"`, 128 | 23.00 / 4.08 | 43.62 / 24.41 | 4.34 | 24.04 / 3.49 | 37.61 / 16.63 | 3.74 |
    | `"webgpu"`, 128 | 27.61 / 4.27 | 34.46 / 29.37 | 4.98 | 28.84 / 6.70 | 38.87 / 34.14 | 7.73 |
    | PyTorch on CUDA, 128 | 7.69 | 32.33 | 7.68 | 7.50 | 27.33 | 6.33 |
    | `"wasm"`, 8 threads, batch 8 | 28.52 / 27.03 | 119.80 / 114.76 | 26.88 | — | — | — |
    | PyTorch on the CPU, 8 threads, 8 | 9.22 | 48.40 | 10.54 | — | — | — |

    - **With its batch on the device,** a frozen step takes 0.53 to 0.56 times PyTorch's in float32 on the three GPU backends (4.1 to 4.3 ms against 7.7), and 0.47 to 0.51 in bfloat16 on `"vulkan"` and `"cuda"` (0.89 on `"webgpu"`); a whole step 0.76 and 0.79 times in float32 on `"vulkan"` and `"cuda"` (0.91 on `"webgpu"`), 0.61 and 0.69 in bfloat16 (1.25 on `"webgpu"`); a prediction 0.57 to 0.65 times in float32. Frozen, a step does about a prediction's work: the network's inference pass, and the new layer's training.
    - **By `fit()`, a frozen step waits for its batches:** 23 to 29 ms on every GPU backend, three to four times PyTorch's. `fit()` stacks each batch on the host, 128 images of 224 × 224 in float32, 77 MB, and uploads it while the step before runs: `evaluate()` of the same batches, the inference pass alone, takes as long (28.6 ms a batch on `"cuda"`, against 27.7 for a frozen step, in a probe), about 2.8 GB/s. A whole step overlaps the loading only in part: 34 to 50 ms by `fit()` against 24 to 34 with its batch on the device ([open question 11](#open-questions)).
    - **On the CPU,** `"wasm"` takes 2.4 to 3.1 times PyTorch's at a batch of 8 (a frozen step 3.1 times by `fit()`, 2.9 with its batch on the device; a whole step 2.5 and 2.4; a prediction 2.6), where loading a batch, 4.8 MB, costs little.
    - **The GPU's clocks.** A frozen `fit()`, which waits for the host, leaves the RTX 3090 in a slower power state (P3, 780 to 1,200 MHz, where it runs at about 2,000), sampled by `nvidia-smi` every 2 s beside the runs. A first version of the benchmark timed the loop right after it, after five steps, and measured a frozen step of 8.9 and 9.4 ms on `"vulkan"` and `"cuda"`, where it takes 4.1 and 4.3 at the GPU's clocks; the loop now warms up as long as `fit()` does, 8 s, in which the GPU reaches them.

### Step 5: the example, what was found (2026-12-31)

- **Fashion-MNIST, as planned, had little to transfer.** A small convolutional network learned five of its classes and was nested, frozen, under a new last layer for the other five. Cut after its convolutions (`"flatten"`), with that layer trained for 30 epochs, it was at most 2 points more accurate than the same network trained from scratch on the same images, and up to 3 points less. That held over three ways of splitting the ten classes into five and five, 5 to 50 images of each new class, and a wider network too. For the planned split, with 50 images of each, it got 92.6% frozen, 92.7% fine-tuned and 92.3% from scratch: a small network learns Fashion-MNIST's centred grey pictures of clothes from 250 of them about as well as from another network's features. Cut after its Dense layer of features, as the step had it, the frozen network did far worse (64.2%, 85.8% fine-tuned).
- **CIFAR-10's photos have something to transfer:** objects in many poses, colours and backgrounds, which 250 photos teach a network from scratch poorly. The example's network has two pairs of convolutions of 32 and 64 filters, each pair followed by pooling, then 128 features. It learns airplane, automobile, bird, cat and deer from 25,000 photos for 5 epochs, and gets 80.7% of their test photos right. Then it learns the other five classes from 50 photos of each. Of their 5,000 test photos, the frozen network under its new last layer (5 epochs) gets 72.8% right, and 73.5% after every weight is fine-tuned at a tenth of the rate (20 epochs), against 60.6% for the same network from scratch (30 epochs). On `"cuda"` it takes 20.5 s, most of it the first network's training, and two runs print the same numbers.
- **Where to cut.** Cut after `"features"`, the Dense layer of 128 before the old scores, the frozen network gets 58.4% right, less than from scratch, even with its new last layer trained for 30 epochs; cut after `"flatten"` and trained as long, it gets 75.1% (fine-tuned after them: 68.6% and 74.7%). After the cut at `"flatten"`, fine-tuning adds less than a point: 250 photos leave the convolutions little more to learn. The example's README says both.
- **On the CPU** the first network learns from 6,000 photos for 2 epochs, the models after it train for 10 and 15 epochs, and each is measured on 1,000 test photos. On one thread of `"wasm"` the example takes 4 min 24 s, 172 s of it the first network, which gets 64.0% of its classes right; then 65.6% frozen, 68.5% fine-tuned and 63.3% from scratch. That is minutes, not seconds, so the example is not in CI's list, as CIFAR-10's own is not.
- **The library needed no change for it.**

## Decisions (proposed)

1. **A layer that holds a model, not a model that is a layer.** A model is bound to resources and runs steps, and a model is wired from layers. So the outer model is created as any model is, and the nested model is an option of a layer.
2. **Any model, through its graph.** The passes are copied node by node, as `ops.predict()` copies them. A model without layer objects (an import) then nests as one built with layers does, and the outer model's autodiff, fusion, precision plans and distribution see one graph. Emitting the nested model's layers again would leave imports out.
3. **The weights are copied when the outer model is created.** The outer model holds them in variables of its own, under the layer's name. The nested model stays as it was, and the outer model's training does not change it. Keras shares the nested model's weights instead ([open question 3](#open-questions)). Here, that would need two models over one store, across their resources, replicas and checkpoints.
4. **`outputs` names layers as `summary()` lists them.** They are found in the graph by their scopes, in the same way for every kind of model, so an imported network is cut where its own names say.
5. **`trainable` decides for every weight the nested model could train,** as Keras's `trainable` set on a nested model sets every layer in it. A function chooses a part, such as the last block. State, integers and codes never train.
6. **`training` chooses the nested model's pass for a training step.** By default, the inference pass where the model is frozen (as the library's frozen BatchNormalization behaves), and its training pass where it trains ([open question 2](#open-questions)).
7. **Only its passes and weights are taken.** Its losses, metrics, optimizer and optimizer state, compile options and decoding pass stay with it.
8. **Its layers keep their names under the layer's** (`<layer>/<name>`), in scopes and in weights. A saved outer model holds a plain graph, so `MODEL_FORMAT` and `GRAPH_FORMAT` stay as they are, and its summary lists the same layers as the model it was saved from.
9. **What trains changes by nesting again.** The first model is nested in a second with another `trainable`. There is no setter on a model or a layer.

## Open questions

1. **The name:** `gw.layers.Nested`, or `Submodel`, or `ModelLayer`; or a method of a model, `model.asLayer({ outputs, trainable, training })`. Decided (2026-12-31): `gw.layers.Nested`, as proposed.
2. **The default of `training`:** as proposed, the inference pass where the model is frozen and the training pass where it trains. Alternatives: always the inference pass, as Keras advises for fine-tuning (batch normalization's averages kept), or always the training pass, as PyTorch's `train()` does. Decided (2026-12-31): as proposed.
3. **Weights shared with the nested model,** as Keras shares them: training the outer model would train the nested model object too. That needs two models over one store.
4. **`trainable` of `import()` for every format,** so that a saved model's freezing changes without nesting it again. Today only ONNX files take it.
5. **Keras's export of a nested model** as Keras's own nested Functional model, where the nested model has layers.
6. **An ONNX file's batch normalizations in training form,** with their batch statistics and averages updated, so that an ONNX network fine-tunes as PyTorch's `train()` does (the zoo's open question 8).
7. **A network for the website's planned demos** ("Teach it with your camera", "Cat or dog?"): MobileNetV3-Small's ImageNet weights shipped as a model file (2.5 M parameters, about 5 MB in bfloat16), under torchvision's BSD-3-Clause and ImageNet's terms. Also JPEG decoding in `datasets/`, for Oxford-IIIT Pets in Node (the zoo's open question 5).
8. **A lesson on reusing a trained network** among the website's lessons.
9. **Generation through a nested model:** its decoding pass and states as the outer model's.
10. **In 0.2.0, or after it?** 0.2.0 is prepared on `main` and not tagged. Proposed: after it, so that the checks run for 0.2.0 still stand. Decided (2026-12-31): after it, as proposed; every step is on `dev`, and `main` holds 0.2.0 as it was.
11. **A dataset's batches of large images loaded faster.** `fit()` stacks each batch on the host and uploads it while the step before runs: 77 MB of float32 images for a batch of 128 at 224 × 224, about 28 ms on the RTX 3090 (2.8 GB/s), which a frozen network's step (4 ms with its batch on the device) waits for, and which a whole step (25 ms) overlaps only in part ([step 4's time](#step-4-real-models-and-the-time-what-was-found-2026-12-31)). Images held as uint8 and scaled on the device would move a quarter of the bytes; the stacking could be done off the main thread, or the batch put together on the device from the samples' own buffers.

## Risks

- **Two copies of the weights:** the outer model's and the nested model's, until the nested one is disposed. GPT-2 small would hold 500 MB more on its resource. While they are copied, the host holds one group at a time.
- **Copying a large network at build:** thousands of nodes per pass, in three passes. Step 4 measures it with the first step's time.
- **Batch normalization's mode is the usual trap of fine-tuning:** averages updated by small batches, or not at all. The default and the documents must say it plainly, and the zoo compares both modes with PyTorch.
- **Random numbers:** a nested model's dropout draws other numbers than the model's own training does, since its streams are the outer node's. The bit-for-bit tests use networks without dropout, as the zoo does.
- **Scopes with "/":** code that takes a node's scope for a layer name (sections, precision plans' earlier casts, the summary, the diagnostics) sees `<layer>/<name>`. Step 2's tests cover each.
- **Precision plans on both sides:** a nested model with a plan of its own, under the outer model's `compile.precision`, goes through "a plan replaces an earlier one", whose casts are found by their place. Step 2 tests it.

## Not in this plan

- Weights shared live between two models.
- The website's demos (open question 7).
- Generation through a nested model.
- Copying the weights from one device's memory to another's without the host.
