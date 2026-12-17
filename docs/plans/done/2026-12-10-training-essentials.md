# Plan: Training essentials (metrics, weights, regularizers, fit helpers, importing weights, text generation)

**Status:** done (2026-12-10). The owner confirmed the [decisions](#decisions) on 2026-12-10, with two changes: weighted losses divide by the sum of the weights by default, and the other way can be chosen; early stopping has a parameter for restoring the weights. All nine steps are done: the metrics of classes; class and sample weights in the losses; `getWeights()`, `setWeights()` and `summary()`; regularizers; early stopping and `reduceOnPlateau`; gradient accumulation; safetensors files and PyTorch's layouts; generation with a key-value cache; and the examples and documents.
**Date:** 2026-12-10
**Related:** the core plan's [Losses and metrics](../2026-11-27-core-architecture.md#losses-and-metrics) and its open question 10 (weights per sample); [the optimizers, losses and initializers plan](2026-12-08-optimizers-losses-initializers.md), whose "Not in this plan" list and open questions 1 and 4 this takes up; [the distributed training plan](../2026-12-10-distributed-training.md), whose steps 14 (the key-value cache in sections) and 15 (microbatches) build on steps 6 and 8 here.

## Goal

Close the gaps that a user coming from Keras or PyTorch meets first:

1. **Metrics:** precision, recall, F1, AUC, top-k accuracy, mean IoU.
2. **Unbalanced data:** weights per class and per sample.
3. **Access to a model:** read and set its weights in code, and print a summary.
4. **Regularizers:** L1 and L2 as options of the layers.
5. **Helpers of `fit()`:** early stopping, and a learning rate that falls when training stalls.
6. **Gradient accumulation:** the effect of a large batch on a small device.
7. **Importing weights:** safetensors files, with PyTorch's layouts converted.
8. **Fast text generation:** a key-value cache, so that a new token does not compute the whole text again.

The rules of every part hold: everything is written in ops, so it runs on every backend; compiled steps agree with the interpreter bit for bit on the CPU; a model file keeps what training needs. A model that uses none of this keeps the graph it has today.

## What exists

- **Metrics** (`src/metrics/`): `PSNR`, `MeanAbsoluteError` and three accuracies. A metric adds each batch to accumulator variables (`update()`) and computes its value from them (`result()`). On several resources the accumulators are **added up** (`Parallel.metrics()`), so a metric must be a function of sums.
- **Losses** give one value per sample. `finishModel()` (`src/model/build/finish.js`) takes their mean over the batch, times `lossWeights`. On several resources, gradients are averaged by the number of samples of each share.
- **Weights** leave a model only in a file (`export()`) and enter it only from a `.gw` file (`loadWeights()`). Variables have stable names (`dense_1/kernel`).
- **Regularizers:** `context.addLoss()` in a layer of one's own. No built-in layer uses it. Every optimizer has decoupled `weightDecay`.
- **`fit()`** (`src/model/fit.js`) has the callbacks `onEpochEnd` and `onBatchEnd`, and a `signal` that stops it. The learning rate is `optimizer.learningRateAt(step)`, asked for at every step.
- **Split training** (`src/model/build/split.js`): on several resources, training is already a gradient step and an update step.
- **Safetensors** are written (`src/model/pytorch/safetensors.js`), but not read.
- **Generation:** the examples call `predict()` on the whole window for each character. Sequences have a fixed length per model, and variables have no batch dimension.

## Design

### 1. Metrics

| Metric | Value | Accumulators |
|---|---|---|
| `Precision`, `Recall`, `F1` | of yes-or-no answers, or of classes | right, predicted and actual, per class |
| `MeanIoU` | the mean over classes of right / (predicted + actual − right) | the same three |
| `AUC` | the area under the ROC or the precision-recall curve | positives and negatives per threshold |
| `TopKCategoricalAccuracy`, `SparseTopKCategoricalAccuracy` | the share of positions whose true class is among the k best | right, count |

- **One base for four metrics.** Precision, recall, F1 and IoU all follow from three counts per class, so no confusion matrix is needed. The counts add up over resources as they are.
- **`kind`** says what the targets are: `"binary"` (the default, with `threshold` 0 for scores, as `BinaryAccuracy`), `"categorical"` (one-hot) or `"sparse"` (class numbers, with `ignoreClass`). It must fit the loss, which `targetFormats()` checks already.
- **`average`** for classes: `"macro"` (the default), `"micro"`, `"weighted"`, or `classId` for one class. The predicted class is `argMax`, the first of those that tie. A position with a NaN score predicts no class.
- **Division by zero** gives 0, as in Keras. `MeanIoU` leaves out classes that appear neither in the targets nor in the predictions, also as Keras.
- **AUC** counts scores in 200 thresholds (`thresholds`) after a sigmoid, as Keras's, so it is an approximation. `fromScores: false` takes probabilities as they are.
- **Top-k needs no sorting op:** the true class is among the k best if fewer than k scores are larger than its own.

**Done (2026-12-10):**

- The seven metrics agree with Keras's within 1e-5 (`tests/reference/keras-metrics.test.js`). On three resources they give exactly what one gives, and compiled steps agree with the interpreter bit for bit (`tests/unit/training/metrics-classification.test.js`).
- On WebGPU and WebGL every metric but `AUC` gives exactly the CPU's value. `AUC` calculates a sigmoid, which may move a score at a threshold into the next bucket. The float64 totals are always on the host; besides them, only `"webgl"` works there, for the int32 counts.
- `Metric.build()` is now given the output's shape without the batch dimension, since the counts need the number of classes. A metric that ignores it works as before.
- Models with the metrics that existed before export the same files, byte for byte.

### 2. Weights per class and per sample

**Classes:** an option of the loss, so it is part of the graph and saved with it.

```js
new gw.losses.SparseSoftmaxCrossEntropy({ "classWeights": [1, 5, 2] });
new gw.losses.BinaryCrossEntropy({ "positiveWeight": 10 });
```

`classWeights` is on the softmax cross-entropies and their focal forms: a position's loss is multiplied by the weight of its true class (for one-hot targets, the sum of target × weight). `positiveWeight` is on the two binary ones.

**Samples:** the loader returns a `weight` beside `x` and `y`, and the model is told to expect it.

```js
const dataset = new gw.data.Dataset(async (row) => ({ x, y, "weight": row.trusted ? 1 : 0.2 }), { "batch": 32 });
const model = await gw.model.create({ ..., "sampleWeights": true });
```

- With `sampleWeights: true` the graph has one more input, `sampleWeight`, float32 `[batch]`, and each per-sample loss is multiplied by it in `emitLosses()`. A missing `weight` counts as 1. A `weight` given to a model without the option is a `TypeError`, not ignored.
- Metrics stay unweighted.
- The weight travels wherever `y` does: `sample.js`, `cache.js`, `dataset.js`, `feeds.js`, `places.js`, `batch-shares.js`, the sections and the remote replicas.
- The saved losses include the multiplication, so the graph itself says that the model takes weights. `load()` with new losses keeps the input.

**What the mean divides by** is an option of every loss, for both kinds of weights:

```js
new gw.losses.SparseSoftmaxCrossEntropy({ "classWeights": [1, 5, 2], "divideBy": "weights" });   // the default
```

| `divideBy` | The loss of a batch | As in |
|---|---|---|
| `"weights"` (default) | Σ weight × loss / Σ weight | PyTorch's `weight` |
| `"samples"` | Σ weight × loss / number of samples | Keras's `class_weight` and `sample_weight` |

- Without weights the two are the same, and the graph is today's.
- With `"weights"`, a loss gives two values per sample: its weighted sum and its weight. An output with several positions per sample counts every position of the batch alike, as PyTorch does. The losses that `fit()` and `evaluate()` report are divided the same way, over the whole pass.
- A batch whose weights are all 0 has a loss of 0 and no gradient, where PyTorch gives NaN.
- **Several resources:** a share's own sum of weights is the wrong divisor, and with several outputs each loss has its own. So a small step first calculates the mean weight of the whole batch on the primary (it needs only targets and sample weights), and every share divides its mean loss by it. The shares' gradients are then averaged by their sizes, as ever. (The plan was to divide by the sum and add the gradients up; with the mean, the averaging stays as it is.) Only weighted models run this step.

**Done (2026-12-10):**

- **Values and gradients** agree with PyTorch's for `"weights"` and with Keras's for `"samples"`, within 1e-5 (`tests/reference/pytorch-loss-weights.test.js`, `keras-loss-weights.test.js`).
- **Training:** a weight of 2 trains as the same sample twice, within rounding. Weights of 1 train bit for bit as none (`tests/unit/training/loss-weights.test.js`).
- **Several resources** agree with one within 2e-5, also where a share's weights are all 0; sections agree bit for bit (`tests/unit/model/weighted-resources.test.js`). Another instance's resource can hold a share or be the primary.
- **Models without weights** are unchanged: graphs, logs and checkpoints of every loss were compared before and after, on one resource, on two and in sections.
- **On a GPU**, class weights are calculated there. A step reads one more number per loss with class weights, together with the losses.
- **`positiveWeight`** follows the same default as the rest. PyTorch's own `pos_weight` divides by the number of values, so its equal here is `divideBy: "samples"`.
- **Label smoothing** comes first and the weight of the true class after it, as in Keras. PyTorch weighs each class's smoothed term instead.
- **`weightOf(yTrue, ops)`** gives a loss of one's own the same choice of divisor.

### 3. Access to a model

```ts
/** Copies of the weights, by variable name. The caller frees them. */
getWeights(options?: { names?: string[]; weights?: "declared" | "master" }): Promise<Record<string, data.Tensor>>;
/** Copies values into the weights. The tensors stay the caller's. */
setWeights(values: Record<string, data.Tensor>, options?: { strict?: boolean }): Promise<void>;
/** The layers, their output shapes and parameter counts. String(summary) is a table. */
summary(): Summary;
```

- `getWeights()` gives what a model file holds as weights: those of the layers, the averages of BatchNormalization included, without optimizer state or metrics. A scaled weight gives the values its codes stand for.
- `setWeights()` shares its second half with `loadWeights()`: match names, check shapes, convert to the dtype each variable is kept in, then `runner.weightsChanged()`. This half moves out of `load.js` into a file of its own.
- `strict` defaults to **false** here: setting one weight is the common case. A name the model lacks is always an error.
- Both go through the call queue, so they also work from a callback of `fit()`.
- `summary()` is made from the graph: nodes carry their layer's name (`scope`), also in a file, so it works for loaded models. `type` (`"dense"`) is known only for a model built in code, and null for a loaded one. Shared variables count once.

**As built (2026-12-10):**

- **Set back, weights change no result**, bit for bit, when they are read with `weights: "master"`: on one resource, on two, in sections, on another instance and on the GPU backends (`tests/unit/model/weights.test.js`, and a case in both GPU `training.js` files). Early stopping (step 5) should therefore keep the masters.
- **The declared values** of a narrow float also predict the same when set back, but its master is then the rounded value. Those of a scaled weight predict the same only to rounding: the scale found again from them can differ in its last bit.
- **`setWeights()` sets all or nothing:** names, tensors and shapes are checked before the first weight changes.
- **`summary()` of a model built in code** takes its layers from the build, not the graph, so that it also lists layers that calculate nothing (a Dropout with the rate 0). A loaded model's summary is otherwise the same, without the types. The batch dimension is the text `"batch"`, as in messages and files.

### 4. Regularizers

A new namespace, `gw.regularizers`: the base class `Regularizer` (`call(weight, ops)` returns a scalar), `L1`, `L2` and `L1L2`, with Keras's formulas (`l1 · Σ|w|`, `l2 · Σw²`) and defaults (0.01 for `L1` and `L2`, 0 for both of `L1L2`).

```js
new gw.layers.Dense({ "units": 64, "kernelRegularizer": new gw.regularizers.L2({ "l2": 1e-4 }) });
```

- **Options:** `kernelRegularizer` and `biasRegularizer` wherever a layer has the matching initializer; `recurrentRegularizer` on the recurrent layers; `depthwiseRegularizer` and `pointwiseRegularizer` on those convolutions; `embeddingsRegularizer` on the embeddings.
- **One place emits them.** `addVariable()` takes a `regularizer`, so a layer of one's own can use it too, and `emitPass()` adds the term in the training pass, once per variable, also for shared layers. Frozen variables get none.
- The terms are `extraLosses`, which files, sections and replicas handle today. As with `addLoss()`, they are minimised but not part of the reported losses. Keras does report them, and the documentation says so.

**As built (2026-12-10):**

- **A step of SGD agrees with Keras's** within 1e-5 for Dense, Conv2D, Embedding and LSTM layers with each regularizer (`tests/reference/keras-regularizers.test.js`).
- **Every initializer option has a regularizer beside it**, so PReLU has an `alphaRegularizer` too, as in Keras. A test holds new layers to it.
- **A narrow weight's term** is of the rounded values that the layer uses, calculated in the dtype of its master, whose sums do not overflow. So it is the same whether the layer, the compile option `precision` or a plan made the weight narrow.
- **Models without regularizers** are unchanged: graphs, logs and checkpoints were compared before and after.
- **The factors** must be 0 or more. Keras also takes negative ones.

### 5. Helpers of `fit()`

Options, not callback classes: both need what a callback does not have (the weights, the learning rate), and `fit()` already checks its options by name.

```js
await model.fit(dataset, {
    "epochs": 200,
    "validationData": validation,
    "earlyStopping": { "patience": 10, "minDelta": 0.001, "restoreBestWeights": true },
    "reduceOnPlateau": { "factor": 0.2, "patience": 4, "minLearningRate": 1e-6 }
});
```

- **`monitor`:** `"loss"` (the default: the losses times their `lossWeights`) or a metric's name. A metric also needs `mode`, `"min"` or `"max"`: a loaded model knows its metrics only by name, so the direction cannot be guessed. The values are those of `validationData`, or of training where there is none. NaN never counts as better.
- **`restoreBestWeights`** (default true) keeps a copy of the best epoch's weights on the host and puts it back when `fit()` ends, whether by patience, by the signal or after the last epoch. The optimizer's state is not restored. With false, the model keeps the weights of its last step, and no copy is made.
- **`reduceOnPlateau`** multiplies a `rateScale` that the runner applies to `learningRateAt(step)`, so it works with numbers, schedules and functions. A checkpoint saves `rateScale` beside `step` and `epoch`.
- `Logs` gets `learningRate`, the rate of the epoch's last step.
- The helpers' own counters (epochs waited, best value) start afresh with each `fit()` and are not in a checkpoint.

**As built (2026-12-10):**

- **The weights are restored bit for bit** on one resource, on two, in sections, on another instance, on WebGPU and on WebGL, masters of narrow and scaled weights included (`tests/unit/model/monitor.test.js`, and a case in both GPU `training.js` files).
- **`patience`, `minDelta`, `factor` and `minLearningRate` count as Keras's:** 400 random series of values stopped at the same epoch and gave the same rates as `EarlyStopping` and `ReduceLROnPlateau`.
- **Defaults:** `earlyStopping` needs a `patience` (Keras's 0 stops at the first epoch that is not better); `reduceOnPlateau` has Keras's `patience` 10 and `factor` 0.1. `minDelta` is 0 for both, where Keras's plateau has 0.0001. There is no `cooldown`.
- **The weights kept are of the best value**, also where it is less than `minDelta` better. Keras keeps those of the last value that counted.
- **Both act before `onEpochEnd`**, so that the weights kept are those that were measured, and a checkpoint saved in the callback has the next epoch's rate.
- **Where `fit()` rejects**, the weights stay those of its last step.
- **An optimizer given to `load()`** in place of the file's trains with its own rate, not the lowered one. One given because the file could not hold it (a rate that is a function) goes on with the lowered rate.
- **Checkpoints of other trainings** are unchanged: `rateScale` is only in a file where it is not 1.

### 6. Gradient accumulation

An option of the optimizer, so that a model file and a checkpoint keep it:

```js
new gw.optimizers.AdamW({ "learningRate": 3e-4, "accumulationSteps": 8 });
```

- **Two steps, not a `select` around every update.** The *accumulate* step adds each gradient times its batch size to a variable `optimizer/<variable>/accumulated`, and the batch size to a count. The *update* step divides by the count, clips, runs the optimizer and sets the sums to zero. This is the split that `split.js` makes, with variables on the device in between instead of graph inputs.
- **Eight batches of 32 train like one of 256**, apart from the order of additions, and from layers that look at a batch (BatchNormalization, Dropout).
- **With weights** and `divideBy: "weights"`, a batch counts by its sum of weights instead of its size. That is exact for one loss; with several losses of different weights, the batches count by their sizes, which is close to one large batch but not equal to it.
- **Counting:** random numbers follow the batches; the learning rate and Adam's corrections follow the updates.
- A group that an epoch leaves incomplete goes on in the next epoch or `fit()`. The sums are optimizer state, so a checkpoint in the middle of a group resumes bit for bit.
- **Cost:** one more copy of the trained weights.
- **Several resources:** with replicas, the primary accumulates the averaged gradients. Sections are refused with a clear error at first. Step 15 of the distributed plan then uses the same sums for its microbatches.

**As built (2026-12-10):**

- **Four batches of 8 train as one of 32** within 1e-5, with SGD and momentum, Adam with `clipNorm`, and AdamW with a schedule, also with a smaller last batch; on two resources (also balanced), on another instance, on WebGPU and on WebGL (`tests/unit/model/accumulation.test.js`, and a case in both GPU `training.js` files).
- **The step that runs the optimizer is a step of its own, `apply`,** started right after the group's last batch. On several resources the update step adds up, and the primary runs `apply`.
- **What a batch weighs** is fed by the host (`optimizer:batchWeight`), its number of samples; where the one loss divides by the samples' weights, their sum, made in the graph on one resource and added up from the shares' sums on several. A test checks a group with a batch whose weights are all 0.
- **A checkpoint in the middle of a group resumes bit for bit**, and a group goes on over epochs.
- **Nothing changes unasked:** with `accumulationSteps` 1, graphs, logs, weights and checkpoint bytes were compared before and after, for six optimizers on one resource and on two.

### 7. Importing weights

Two layers, so that a file nobody planned for can still be read.

**Reading a file:**

```js
const { tensors, metadata } = await gw.data.readSafetensors(source, { "names": (key) => key.startsWith("encoder.") });
```

The header is checked before anything is allocated, as for model files: lengths, overlaps, dtypes, sizes. int64, which GradWeaver lacks, becomes int32 where every value fits and is refused otherwise. With `setWeights()`, this is enough for any conversion by hand.

**Into a model:** `loadWeights()` recognises the format by its first bytes and gets two options.

```js
await model.loadWeights(source, {
    "layout": "pytorch",
    "names": { "conv_1": "features.0", "norm_1": "features.1", "scores": "classifier" }
});
```

- **`names`** maps a layer's name to the prefix of its module in the file. Without it, the names must be equal, with `.` for `/`.
- **`layout`:** `"gradweaver"` (the default: weights as this library and Keras shape them, which is also what our own PyTorch export writes) or `"pytorch"`, which converts per layer type:

| Layer | PyTorch | Conversion |
|---|---|---|
| Dense | `weight` [out, in] | transposed |
| Conv1D to Conv3D | `weight` [out, in / groups, ...size] | to [...size, in / groups, out] |
| Transposed and depthwise convolutions | `weight` [in, out / groups, ...size]; [channels · multiplier, 1, ...size] | to the layer's own order |
| BatchNormalization | `weight`, `bias`, `running_mean`, `running_var` | renamed; `num_batches_tracked` is skipped |
| LayerNormalization, GroupNormalization | `weight`, `bias` | renamed |
| Embedding | `weight` | as it is |
| MultiHeadAttention | `in_proj_weight` [3 · E, E], or three matrices; `out_proj` | cut in three, transposed |
| LSTM, GRU | `weight_ih_l0`, `weight_hh_l0`, two biases | transposed; an LSTM's biases added; a GRU's gates reordered |

- A square matrix looks the same transposed, so shapes cannot tell the layout. The conversion therefore needs the layer types, which only a model built in code has. A loaded model is refused with a message that names `readSafetensors()` and `setWeights()`.
- **Keras:** its layouts are ours already. Its `.weights.h5` is HDF5, which we do not parse. The documentation has a Python script of a few lines that writes such a model as safetensors.
- Equal weights do not mean equal outputs: PyTorch's normalizations use an epsilon of 1e-5 where ours default to 0.001, and its strided convolutions pad both sides alike. The documentation lists what to set.

**As built (2026-12-10):**

- **Code:** `src/model/safetensors/` (the reader, the writer moved out of `pytorch/`, the dtype codes) and `src/model/import/` (GradWeaver's keys, PyTorch's layouts, the conversions). `gw.data.readSafetensors()` takes `names` as a function or a list of keys, and passes over the others without holding them (`skip()` of the byte reader).
- **Every row of the table, and more, gives PyTorch's outputs** within float32 precision (`tests/reference/pytorch-import.test.js`, 22 modules): Linear; Conv1d to Conv3d, grouped and dilated, strided; ConvTranspose1d to 3d; depthwise in 1-D and 2-D; BatchNorm, LayerNorm, GroupNorm and RMSNorm; Embedding; MultiheadAttention with one projection matrix and with three; RNN, LSTM, GRU; a bidirectional LSTM; a Linear under TimeDistributed; and an nn.Sequential through `names`. A test with the GRU's gates or the kernels' axes wrong fails.
- **The kernels share one permutation:** `[out, in, ...size]` to `[...size, in, out]` covers Linear, every convolution and the transposed ones, since ours is `[...size, out, in]` where PyTorch's is `[in, out, ...size]`.
- **The PyTorch export loads back unchanged**, layers with names that are no identifiers and quantized exports included (as a model file of the same quantization gives them). Damaged files are refused before anything is read of their tensors (a test reads the data only if asked).
- **A module saved on its own** has keys without a prefix: `names` takes `""` for it.
- **Keras:** the website's page "Import from TensorFlow" has the script, which needs only NumPy (it writes the file itself); `tests/reference/keras-import.test.js` runs it as the page has it. Its fixes: Keras's `*_cell` segment dropped, `attention_output` as `output`, weight names in camelCase, and the depthwise kernels and attention's projections reshaped (the same values in the same order).
- **The layers of a model** in `built.layers` now carry `prefix` (the layer whose variables they use) and `inner` (the layers built inside them, with their types), from a `prefix` in the layer state that `buildInner()` sets.

### 8. Text generation with a key-value cache

**What a token costs.** Today each one runs all `steps` positions through every layer. With a cache, only the new position runs, and attention looks at the stored keys and values of the earlier ones.

```js
const model = await gw.model.create({ ..., "generation": true });
const tokens = await model.generate(prompt, {
    "length": 400, "temperature": 0.8, "topK": 40, "seed": 1, "stop": endToken,
    "onToken": (token) => process.stdout.write(characters[token])
});
```

- **A fourth pass through the layers**, beside training, inference and master: the *decoding* pass, on inputs `[batch, 1]` and a scalar `position`. It is built only with `generation: true`, and saved with the model, so a loaded model generates too.
- **What each layer does in it:**
    - layers that treat every step alike (Embedding, Dense, Activation, Dropout, Add, normalization over the features) run as they are, and say so with a static flag;
    - `PositionEmbedding` picks the row of `position`;
    - `MultiHeadAttention` and `GroupQueryAttention` with `causal: true` project the new step, put its key and value into the cache, and attend to positions 0 to `position`;
    - SimpleRNN, LSTM and GRU carry their states;
    - any other layer (Flatten, attention that is not causal, a convolution over steps) is refused by `model.create()`, by name.
- **The cache is inputs and outputs of the step**, not variables, since variables have no batch dimension. Tensors on a GPU stay there between steps, as `predict()`'s do. Writing one position is `select(equal(positions, position), new, cache)`, so **no new op is needed**. It copies the cache once per token, which is of the order of what attention reads anyway; writing in place can follow if a measurement asks for it.
- **The prompt** takes one inference pass that also fetches each layer's keys and values, which are the cache in its own layout.
- **A full context:** `generate()` keeps the last half of the text, fills the cache again with one pass, and goes on. Text longer than the context therefore differs from what a window moved by one token would write.
- **Sampling** runs on the host from a seed (`src/core/random.js`): temperature (0 takes the best token), `topK`, `topP`. One prompt or several of equal length.
- **Below `generate()`**, `model.decoder()` gives the scores and leaves the choice to the caller (`feed(tokens)`, `reset()`, `dispose()`), for beam search or constrained output.
- Predictions run on the primary. A cache held by each section stays step 14 of the distributed plan.

**As built (2026-12-10):**

- **The scores agree with `predict()`'s at every position, bit for bit on the CPU** (`"js"` and `"wasm"`), token by token and with a prompt at once, for attention, grouped attention with RMS normalization, the three recurrent layers, and attention before a GRU; on WebGPU within float32 (exactly equal there too, on lavapipe); for float16 models and precision plans within their precision; loaded from a file, from a checkpoint, and on two replicas (`tests/unit/model/generation.test.js`, and the GPU cases on WebGPU and WebGL).
- **A token at a context of 256 on `"wasm"`, one thread: 14.6 ms by `predict()`, 0.40 ms by a step**, 37 times faster (the goal was 5); at 64, 2.5 ms and 0.23 ms; on 8 threads, 5.2 and 0.33 ms (`tests/bench/inference/generation.mjs`). A prompt of the whole context at once costs what one `predict()` does, a quarter of token by token.
- **On a GPU the CPU is faster** for a model of this size: on the RTX 3090 through OpenGL in WSL (GL over D3D12, not a native backend), a token took about 2 ms with the cache or without, the wait for its scores. The website's page says so: write with a small model on `"wasm"`, measure a large one on both.
- **The decoding pass** is `decode()` of each layer (`Layer.decode()`: `call()` where the class sets `static stepwise = true`, else an error marked `NOT_STEPWISE`, which `model.create()` names). The states are graph inputs and outputs named `decode:state:<layer>/<name>`, asked for with `context.state()` and set with `setState()`; reading `context.position` gives the model its window. Normalization layers and Softmax and Concatenate decode where their axes leave the steps alone (`requireStepsApart()`).
- **The prompt** runs through a fifth step, `prefill`: the inference pass, fetching its outputs and what attention gave `context.prefill()` (its keys and values before the heads are repeated). It exists only where every state has such a value, so a model with recurrent layers reads its prompt token by token (their last state would be the padding's).
- **The model takes one input**, of steps; `generate()` wants tokens ([batch, steps]) and scores as the first output, and `decoder()` takes any input as a tensor [batch, steps, ...]. `generate()` has an option `scores: "probabilities"` for a model that ends in a softmax. Sampling is on the host, from `Random(seed, "generate")`.
- **Saving:** a key `decoding` of the description, absent without generation, so older files and other models are as they were; a file without it loads and refuses `generate()`. Graph hashes of attention, recurrent, normalization and position models without the option are those of before step 8.

## Steps

Each step lands on its own, with its tests, declarations, `docs/architecture/api.md` and the website's pages. As usual the CPU comes first, then the GPU backends.

| | Step | Size | Needs | Done when |
|---|---|---|---|---|
| 1 | **Metrics** (done) | M | | Each agrees with Keras's, or with a float64 loop where definitions differ, and gives the same on one and on three resources |
| 2 | **Class and sample weights** (done) | M | | With `"weights"`, a weight of 2 trains as the same sample twice, and values agree with PyTorch's; with `"samples"`, with Keras's; weights of 1 agree with the unweighted loss; replicas and sections agree with one resource as they do today |
| 3 | **`getWeights()`, `setWeights()`, `summary()`** (done) | S | | Weights read and set back change no result, on every backend, for master and scaled weights and in sections |
| 4 | **Regularizers** (done) | S | | Gradients agree with Keras's; a model without them has the graph hash it had |
| 5 | **Early stopping, `reduceOnPlateau`** (done) | S | 3 | The restored weights are the best epoch's, bit for bit; a resumed checkpoint keeps the reduced rate |
| 6 | **Gradient accumulation** (done) | M | | n batches agree with one n times as large within rounding; a checkpoint inside a group resumes bit for bit |
| 7 | **Safetensors and PyTorch's layouts** (done) | L | 3 | For every row of the table, a PyTorch module's weights give its outputs within float32 precision; our own PyTorch export loads back unchanged; damaged files are refused before anything is allocated |
| 8 | **Generation** (done) | L | | Scores of the decoding pass agree with `predict()`'s at every position within float32 precision; at a context of 256 on `"wasm"`, a token takes at most a fifth of the time it takes today |
| 9 | **Examples and documents** (done) | S | all | See below |

**Order.** Steps 1 to 5 are small or medium, and each helps most users, so they come first. Step 7 opens the library to existing models, and is a good point for the first release (`0.1.0`). Step 8 is the largest and touches the model build, saving and precision plans; nothing else waits for it.

**Step 9:** a tutorial on unbalanced data (`classWeights`, `F1`, `AUC`, early stopping); a tutorial that loads PyTorch weights and fine-tunes them; `examples/nlp/shakespeare/` writing with `generate()`; the README's features; this plan moved to `done/`.

**As built (2026-12-10):** `examples/classification/rare-faults/` (made-up sensor readings, one in fifty a fault: `positiveWeight` plain, 5 and balanced, which finds 52%, 80% and 95% of the faults at the same AUC; `classWeights` for three states; early stopping on the precision-recall AUC and on macro F1; about 5 s). `examples/getting-started/12-from-pytorch/` (`train.py` trains a small 1-D convolutional network in PyTorch and writes `model.safetensors` and `check.json`, committed; `main.mjs` loads the weights with `"layout": "pytorch"` and `names`, agrees with PyTorch's scores within 3.4e-6, and fine-tuned on 300 signals of a drifted sensor goes from 76% to 93% of them told apart, where the same network trained on them from the start gets 76%; about 10 s). Both run in CI. Shakespeare's two tutorials write with `generate()` (`generation: true`, `onToken`). The README lists the metrics, the weights in losses, `getWeights()`, `setWeights()` and `summary()`, with the examples.

## Where the code goes

- `src/metrics/`: `class-counts.js` (the shared base), `precision-recall.js`, `iou.js`, `auc.js`, `top-k.js`.
- `src/losses/classes.js`: the weight of a position's class. `src/model/build/losses-metrics.js`: the sample weight.
- `src/regularizers/` and `src/types/regularizers.d.ts`; the namespace in `src/index.js` and `src/index.d.ts`, and in the list of `AGENTS.md`.
- `src/model/`: `weights.js` (get and set, shared with `load.js`), `summary.js`, `monitor.js` (what early stopping and the plateau share), `build/accumulate.js`.
- `src/model/safetensors/`: the reader, and the writer moved out of `pytorch/`; `src/model/import/`: PyTorch's layouts, by layer type.
- `src/model/generation/`: the decoder, sampling, `generate()`; `src/model/build/decoding.js`: the pass.

## Testing

- **Against Keras and PyTorch** (`tests/reference/`): metrics, regularizers and class weights against Keras 3; every row of the layout table against PyTorch modules.
- **Conformance:** no new primitive op is planned. If one turns out to be needed, it gets its definition, reference kernel and cases as the rules say.
- **Nothing changes unasked:** the graph hashes of models that use none of this are pinned before step 1 and compared after each step.
- **Files:** each new option survives export and load; checkpoints resume bit for bit; files from before this plan load.
- **GPU cases** in `tests/cases/webgpu/` and `tests/cases/webgl/`: training with weights, accumulation and regularizers, and generation, each compared with the CPU.

## Risks

- **The decoding pass touches many parts.** Whatever walks the passes must learn of it: `saved.js`, `upgrade.js`, `quantize.js`, `precision/edit.js` and `precision/tensors.js`. It is therefore an optional part with a key of its own in the model's description, not a fourth entry in `PASSES`.
- **Small steps on a GPU.** A decoding step is little work with a read of the scores after it, so on a GPU the wait may cost more than the arithmetic. Step 8 measures it and says where the CPU is faster.
- **PyTorch models vary.** The table covers `torch.nn` modules. Published models often name and join their weights in their own way (GPT-2 keeps query, key and value in one matrix), and then need `readSafetensors()` and a few lines of code.
- **Size of the API.** This adds a namespace, six model methods or functions and about a dozen options. Each is opt-in, with Keras's name where it has one.

## Not in this plan

- **ONNX import and reading HDF5.** ONNX brings whole graphs, not only weights, and needs a plan of its own.
- What published language models need besides: tokenizers, rotary position embeddings, LoRA layers, packed int4 weights on a GPU (step 10 of the distributed plan).
- Weights per time step, and weighted metrics.
- Activity regularizers and weight constraints; a moving average of the weights; more optimizers; the CTC loss.
- Regression metrics such as RMSE and R², which are easy to add to step 1's files later.
- Native GPU backends, and fixing CI.

## Decisions

Confirmed by the owner on 2026-12-10 (2 and 4 as the owner changed them):

1. **Class weights belong to the loss, sample weights to the dataset**, the latter only with `sampleWeights: true`, so that other models keep their graphs.
2. **Weighted losses divide by the sum of the weights by default** (PyTorch), or by the number of samples (Keras) with `divideBy: "samples"`. The proposal had only the latter.
3. **Early stopping and the plateau are options of `fit()`**, not a namespace of callback classes.
4. **Early stopping has a parameter `restoreBestWeights`**, Keras's name. It defaults to true, where Keras's is false: the best weights are what most users expect to get.
5. **`accumulationSteps` belongs to the optimizer**, as in Keras, and an incomplete group is carried over.
6. **Regularizer terms are not in the reported losses**, as `addLoss()` promises today.
7. **Safetensors only**, with PyTorch's layouts converted and a script for Keras.
8. **Generation is opt-in** (`generation: true`), and a full context continues from its last half.

## Open questions

1. **Sharded files** (`model-00001-of-00003.safetensors`): should `loadWeights()` take a list of sources that count as one? Until then, one call per file with `strict: false` works, without the check for missing weights.
2. **Padding in generation:** prompts of different lengths in one batch need a position per sample and a mask. Is one length enough at first?
3. **`ignoreClass` still counts padding in a sample's mean** (the second half of the core plan's open question 10). With `classWeights`, ignored positions weigh 0 since step 2, so weights of 1 for every class give the mean over the counted positions. Without them the mean is as before, so that existing models report the same losses. Is that enough, or should it be an option of its own?
