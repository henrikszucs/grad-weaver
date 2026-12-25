# Plan: Porting PyTorch models (what a port meets, made the library's)

**Status:** in progress: steps 1 to 7 done (2026-12-25; what was found: [step 1](#step-1-padding-as-pytorch-pads-what-was-found-2026-12-25), [step 2](#step-2-batch-normalization-and-recurrent-biases-as-pytorch-keeps-them-what-was-found-2026-12-25), [step 3](#step-3-layer-scale-class-tokens-stochastic-depth-what-was-found-2026-12-25), [step 4](#step-4-the-layout-of-a-layer-of-ones-own-what-was-found-2026-12-25), [step 5](#step-5-gpt-2s-file-as-published-what-was-found-2026-12-25), [step 6](#step-6-onnx-exports-that-fine-tune-what-was-found-2026-12-25), [step 7](#step-7-torchoptims-rules-what-was-found-2026-12-25)). The owner asked on 2026-12-25 for this plan, after a look at what could come next: what a user porting a PyTorch model meets, which [the model zoo](done/2026-12-20-model-zoo.md) found model by model and left as the owner's open questions (1 to 4, 8, 10 to 12), and the differences that the website's page on importing from PyTorch tells users to work around. On the same day the owner asked for the [steps](#steps) to be carried out, in the order proposed, until the plan is done. The [decisions](#decisions-proposed) are carried out as proposed; the owner may still change them.
**Date:** 2026-12-25
**Related:** [the model zoo](done/2026-12-20-model-zoo.md) (what each port worked around, and its open questions), [the zoo's gaps and float32](done/2026-12-21-zoo-gaps-and-float32.md) (open question 1: `sort` and `topK` on the radix sort of its Part 2), [faster than PyTorch](done/2026-12-16-faster-than-pytorch.md) (open question 2: loss scaling for float16), [the first release](2026-12-14-first-release.md) (what its steps found: GPT-2's `Conv1D` matrices; what it left out: `einsum`, sorting and top-k), [WebGPU's speed](done/2026-12-22-webgpu-speed.md) (what is left: padding as a copy), [training essentials](done/2026-12-10-training-essentials.md) (generation's design, its §8), [the model formats plan](done/2026-12-12-model-formats.md) (the importers; its fourth review: PyTorch's pools' padding, and ONNX's `TopK` not read), the website's page on importing from PyTorch (`docs/website/pages/docs/import/pytorch.html`, its "Settings to match").

## Goal

A user porting a PyTorch model writes its architecture with GradWeaver's layers, imports its published weights, and follows its training recipe. The zoo did that for 19 models and found where it could not be done as PyTorch does it. A port wrote a workaround (a `ZeroPadding2D` before a convolution or a pool, a layer of its own for a parameter, weights renamed by its Python side); or it trained otherwise than PyTorch's model (one LSTM bias where PyTorch trains two, the batch's variance in the running average where PyTorch keeps the unbiased one, an ONNX import fine-tuned at 0.0001 where PyTorch's model trains at 0.01); or it could not be written at all (an encoder–decoder that writes, a router or a detector that needs `topK`, float16 without loss scaling). This plan makes each of those the library's own: a layer, an option of one, an op, or a conversion of the weights import, so that a port computes and trains as the PyTorch module does and takes its weights from the module's own keys. What stays different is convention (channels last; Keras's defaults where an option has one, PyTorch's behaviour a setting away), which the website says once.

**Done when**, every zoo test passing on every backend here as today:

- the zoo's ports (`tests/zoo/models/`) use the library's layers and their options for every module they port: no `ZeroPadding2D` before a convolution or a pool, no layer of a port's own for a layer scale or a class token, and every weight imported by `importWeights()` with `strict: true` (`importWithOwn()` of `models/own-layers.js` gone);
- the zoo's PyTorch side (`tests/zoo/python/`) runs PyTorch's models as they are: the running variance compared as PyTorch keeps it (`zoo.py`'s conversion gone), the LSTM's state bias trained (`sequences.py`), ViT's class token and positions and ConvNeXt's layer scale read at their own keys (`vision.py`'s renames gone), GPT-2 imported from its published file (`text.py`'s renames gone);
- the GAT subtracts each node's largest score before its exponentials, as PyTorch's does;
- EfficientNet-B0's ONNX import fine-tunes at PyTorch's learning rate;
- the translator writes beside PyTorch's greedy decoding, and a mixture of experts routes by `topK` beside PyTorch's;
- ResNet-18 and BERT train in float16 with loss scaling beside PyTorch's `GradScaler`;
- the website's "Settings to match" says which option gives each of PyTorch's behaviours, and names the conventions, with no workaround left in it;

or what keeps a part from it is measured and named here.

## Where it stands

What the zoo's ports do today where PyTorch has a module or an op that the library lacks or defines otherwise:

| PyTorch | The ports today | Found in |
|---|---|---|
| Convolutions and pools padded by a number of positions on both sides (`padding=1`); a max pool's padding as −∞; `ceil_mode`; an average pool that counts its padding (`count_include_pad=True`, its default) | a `ZeroPadding2D` before a "valid" layer (`conv()` of `torch-blocks.js`, ResNet's max pool in `resnet.js`), exact for a max pool only after a ReLU; an average pool that counts its padding has no layer | zoo, step 1 |
| `padding_mode`: "reflect", "replicate", "circular" | not met; the `pad` op has the modes, no layer gives them | the website |
| BatchNorm's running variance unbiased, n / (n − 1) times the batch's | the batch's; the PyTorch side converts its own (`norm_counts()` and `step_changes()` of `zoo.py`) | zoo, step 1; open question 1 |
| LSTM's and RNN's two biases, both trained | one, their sum (`importWeights()` adds them); the PyTorch side holds `bias_hh` at zero (`sequences.py`) | zoo, step 8; open question 11 |
| Parameters of no module of their own: ConvNeXt's `layer_scale`, ViT's `cls_token` and `position_embeddings` | layers of the ports' own (`own-layers.js`), the parameters renamed by `vision.py` and set with `setWeights()` | zoo, step 6; open question 10 |
| Stochastic depth (torchvision's `StochasticDepth`, timm's `DropPath`) | at 0 on both sides | zoo, steps 3 and 6 |
| The weights of a module of one's own (the graph layers' `att_src`, `att_dst` and `bias`) | set by hand from the keys a port lists (`OWN` of `own-layers.js`) | zoo, step 9 |
| GPT-2's published file: `Conv1D` modules that hold [in, out], query, key and value joined in `c_attn` | renamed and transposed by `text.py`; the GPT-2 example rearranges them and calls `setWeights()` | the first release, step 9 |
| A batch normalization kept apart when an ONNX export is fine-tuned | folded into its convolution by PyTorch's exporter (its default optimization): the import fine-tunes at 0.0001, where PyTorch's model trains at 0.01 and 0.001 (`FINE_TUNING` of `harness/onnx.js`) | zoo, step 3; open question 8 |
| `torch.gather` along a dimension, `scatter_add_` | none: no op picks an element per position along an axis (`classValue` picks one per row) | |
| `torch.topk`, `torch.sort`, `torch.argsort` | none: `generate()` sorts its scores on the host (`src/model/generation/sampling.js`); a detector and a router wait | zoo; open question 2 |
| A largest by index (`index_reduce_(..., "amax")`, PyTorch Geometric's `scatter_max`) | the GAT's softmax adds its exponentials without each node's largest (`own-layers.js`), which large scores overflow | zoo, step 9; open question 12 |
| `torch.einsum` | written as products; the ONNX import has a lowering of its own (`src/model/onnx/import/ops/einsum.js`) | zoo |
| `torch.optim`'s rules: SGD's and Adam's `weight_decay` added to the gradient, SGD's momentum buffer of gradients, RMSprop's and Adagrad's epsilon outside the root, PyTorch's defaults | Keras's: the decay decoupled in every optimizer, SGD's velocity holding the learning rate, epsilon 1e-7 (inside the root for RMSprop and Adagrad); an L2 regularizer of half the decay on every weight comes nearest | the website's optimizers page |
| float16 training with `torch.amp.GradScaler` | float16 trains without loss scaling, and the zoo trains it only where it is stable so | zoo, open question 4; faster than PyTorch, open question 2 |
| An encoder–decoder that writes (`torch.nn.Transformer`, BART, Marian, Whisper) | the translator trains but does not write: generation takes one input, and decoding refuses cross-attention and masks | zoo, step 11; open question 3 |

What the plan builds on:

- **Padding.** The convolution ops take explicit zeros already (`pads`, [before, after] per axis, `src/ops/definitions/conv-shapes.js`), on every backend's kernels, so a convolution needs only its layer to give them. The pooling ops (`maxPool`, `avgPool`, `maxPoolGrad`; composite, `src/ops/definitions/composite/pool.js`) take "valid" or "same", through the same `convolved()` that takes pads; `"webgpu"`, `"vulkan"` and `"cuda"` run `maxPool` and `maxPoolGrad` with kernels of their own (`maxPool.windows`, `src/backend/webgpu/shaders/pool.js`). The ONNX import reads PyTorch's pools by putting a pad before a "valid" pool, works out `ceil_mode` (`src/model/onnx/import/ops/spatial.js`), and refuses an average pool whose padding is neither "same" nor counted, or that `ceil_mode` widens. The `pad` op has PyTorch's modes ("constant", "reflect", "replicate", "circular"; `composite/pad.js`).
- **Biases.** A GRU's two biases are one bias [2, 3 · units] (`resetAfter`, `src/layers/recurrent/cells.js`), the input's and the state's: the pattern for an LSTM's.
- **The weights import.** `layout: "pytorch"` converts by layer type (`LAYOUTS` of `src/model/import/pytorch.js`), each layer from the keys under its module (`names`); a layer of a type the table lacks, any layer of one's own among them, is missing.
- **ONNX.** The import reads a `BatchNormalization` node apart, in inference form, its averages variables that do not train (`src/model/onnx/import/ops/normalize.js`): what fine-tuning as PyTorch does needs, where the file keeps the node. The folding the zoo met is the exporter's: torch 2.14.1's `torch.onnx.export(..., dynamo=True)`, as the zoo calls it, writes none of EfficientNet-B0's 49 BatchNormalization nodes, and all 49 with `optimize=False` (measured 2026-12-25). The zoo's open question 8 and the comment in `harness/onnx.js` put the folding in the import.
- **Picking and sorting.** `gather` and `scatterAdd`, and `indexSelect` and `indexAdd`, are each other's gradients; an index that names no row picks zeros and adds nothing, on every backend (`src/ops/definitions/gather.js`, `pick.js`). No op has two outputs: the interpreter and the kernels give one (`src/core/runtime/interpreter.js`), and an op of one's own with several becomes one op per output, whose equal work the compiler merges (`src/ops/several.js`). The only sort on a GPU is the radix sort of the listed kernels (`src/backend/webgpu/shaders/index-lists.js`): stable, of 8-bit digits, its keys row numbers; its lists serve `scatterAdd.listed` and `indexAdd.listed`, and only their walk adds (`sumAlongList()`), so a largest by index can walk the same lists. `argMax` has the order this plan follows: the first of the values that tie as numbers (−0 and +0 tie), and the first NaN.
- **Training.** A step's assignments apply together at its end, and no op runs conditionally, so skipping an update is a `select(ok, new, old)` on each assignment, as the averages' first update is already (`src/model/build/average.js`). The optimizer's update is built in one place, `optimizerUpdate()` (`src/model/build/scope.js`: clipping, the rule, the averages), wherever a step updates: the fused step, accumulation's "apply", the primary's update of several resources, each phase's. `clipNorm` already sums over all of an optimizer's gradients (`src/optimizers/optimizer.js`). A float16 value has float16 gradients, while the loss and the seed are float32, and a gradient reaches its float32 master through the read's cast. Adam keeps its own count of updates (`optimizer/step`); the model's count of steps is the host's (`counters.step`), which feeds `random:step` and the learning rate.
- **Generation** (`src/model/build/decoding.js`, `src/model/generation/`). One model input, whose steps are the context (`generationLength()`). A decoding pass of one step, whose layers keep states (attention's keys and values [batch, positions, heads, size], written at the step's position by a select; a recurrent layer's states), started from one inference pass over the prompt where every state can start from it (`prefill`). Attention decodes only a causal self-attention without a mask (`decode()` of `src/layers/attention/heads.js`), and `decoder()` cannot reorder or copy its states.

## Design

### Layers as torch.nn defines them

- **Padding as numbers.**
    - **Convolutions.** The convolution layers (Conv1D to Conv3D, DepthwiseConv1D and 2D, SeparableConv1D and 2D) take for `padding`, beside "valid" and "same" (and Conv1D's "causal"), a number for every side, one per axis for both its sides, or [before, after] per axis: the forms ZeroPadding takes (`bordersOf()` of `src/layers/borders.js`). They reach the op as `pads`, so PyTorch's `padding=1` is `padding: 1`.
    - **Transposed convolutions** take PyTorch's ConvTranspose `padding`: the zeros of the convolution they transpose, so that the result has (size − 1) · stride − 2 · padding + dilation · (kernel − 1) + outputPadding + 1 positions.
    - **`paddingMode`** ("zeros" by default, or "reflect", "replicate", "circular"), as PyTorch's `padding_mode`, makes the padding a `pad` op before a "valid" convolution.
    - **Pooling layers** take numbers too. A max pool's padding holds the dtype's lowest value, as now. An average pool counts its padding where `countPadding` is true (PyTorch's `count_include_pad`, whose default is true there and false here, as in Keras). `ceilMode` keeps a last window that starts inside the input or its padding before (PyTorch's `ceil_mode`); the ONNX import has that arithmetic already.
    - **The pooling ops** get `pads` as the convolutions have it, and `ceilMode`; `avgPool` also gets `countPadding`, and a window's part past the padding never counts, as in PyTorch. `maxPool.windows` and `maxPoolGrad.windows` take them. The ONNX import then reads every MaxPool and AveragePool without a pad before it and refuses none for its padding, and the exports write the attributes.
    - **Speed.** The zoo's mobile networks lose the copies their pads made: 10 `concat.copy` dispatches, 2.0 ms of MobileNet-V3-small's 8.8 ms prediction ([WebGPU's speed](done/2026-12-22-webgpu-speed.md#what-is-left-measured-2026-12-23)). This is measured when the step is done.
- **BatchNormalization's unbiased average.** `movingVariance: "unbiased"` (default "batch") makes the running variance take the batch's unbiased variance, as PyTorch's `running_var` does. That is n / (n − 1) times the batch's, where n is the number of values each feature has in the batch (its samples times its positions). The layer still normalizes with the batch's own variance, as both libraries do. A feature of one value, which PyTorch refuses, takes the batch's variance, so the averages stay finite. `momentum` stays the share kept (0.9 for PyTorch's 0.1): a convention, which the website states.
- **Two biases for LSTM and SimpleRNN.** `recurrentBias: true` gives the layer PyTorch's `bias_ih` and `bias_hh` as one bias [2, gates · units] (the input's, then the state's), as a GRU's is with `resetAfter`.
    - The layer adds the two rows before its op (`ops.lstm` takes their sum, as it takes its one bias now). So each row gets the sum's gradient and its own weight decay, as PyTorch trains them.
    - `unitForgetBias` puts its 1 in the input's row.
    - `importWeights()` reads both rows where the layer has two, and adds them where it has one, as today.
    - Bidirectional's backward copy takes the option too.
- **Layers for what PyTorch's models hold as parameters.**
    - **`LayerScale`**: a trained factor per channel (the last axis), `initialValue` 1e-6 by default, as torchvision's ConvNeXt has it.
    - **`ClassToken`**: a trained vector put before each sample's steps, [batch, steps, features] to [batch, 1 + steps, features], with an `initializer`.
    - **`StochasticDepth`**: `rate`, and `mode` "row" or "batch", as torchvision's `StochasticDepth`. While training, it drops a sample's input (or the whole batch's) with probability `rate` and scales the rest by 1 / (1 − rate); it goes on a residual branch, before its sum. Its draws come from `randomUniform`, as Dropout's do: the same on every backend, but not PyTorch's. So the zoo compares stochastic depth at 0, as it compares dropout, and checks the rate by its statistics.
    - All three cast their variables to the input's dtype, as the library's layers do. The ports' own layers had to do this by hand ([zoo, step 6](done/2026-12-20-model-zoo.md#step-6-convnext-tiny-and-deit-tiny-what-was-found-2026-12-20)).

### Weights as they are published

- **A parameter at its own key.** For a parameter of no module (ConvNeXt's `features.1.0.layer_scale`, ViT's `vit.embeddings.cls_token` and `vit.embeddings.position_embeddings`), the whole key is the address. `names` gives the layer that key, and the layout reads the tensor there (or under the module's `weight`, or `gamma` as in timm), dropping its axes of size 1 ([dim, 1, 1], [1, 1, dim]). A `PositionEmbedding` takes the first rows of a parameter [1, positions, dim], as it does of an nn.Embedding's table. ViT's positions at another size than its training's stay the port's to make ([open question 2](#open-questions)).
- **The PyTorch layout of a layer of one's own.** A class says where its variables are with `static pytorchLayout`, which maps each variable's name to a key under the layer's module ("" for the module's own key). The value is copied as it is, or with its axes of size 1 dropped. `importWeights(..., { layout: "pytorch" })` then takes such a layer as one of the table's, `strict` included; a layer that says nothing is missing, as now. This is what the zoo's graph layers need. A layout that converts more (a transpose, a split) is a conversion of the table's, kept for the library's own layers.
- **GPT-2 as published.** transformers' GPT-2 keeps its matrices in `Conv1D` modules: [in, out], as a Dense layer's kernel is, where an nn.Linear keeps [out, in]. Its query, key and value are joined in one `c_attn` [E, 3E].
    - MultiHeadAttention's layout reads GPT-2's attention by its keys: `c_attn` cut in three, and `c_proj`, as they are. No other module has those names.
    - For a Dense layer, the shapes cannot tell a square `Conv1D` from an nn.Linear. So an option of `importWeights()`, `conv1d` (true, or the layers it names), says which modules are `Conv1D`.
    - The causal-mask buffers that some of these files hold (`attn.bias`, `attn.masked_bias`) are passed over, as BatchNorm's count of batches is.
    - The GPT-2 example and the zoo's GPT-2 then import OpenAI's `model.safetensors` as it is, with `names` for the modules' prefixes.
- **ONNX exports that fine-tune.** The import fine-tunes what the file holds. A file whose normalizations the exporter folded into its convolutions trains in another parametrization ([zoo, step 3](done/2026-12-20-model-zoo.md#step-3-mobile-networks-with-their-published-weights-what-was-found-2026-12-20)). PyTorch's exporter folds them by its default optimization and keeps them apart with `optimize=False`, and the import already reads each one apart, its averages frozen, as PyTorch's fine-tuning in inference mode has them. So the library itself does not change: the zoo's ONNX path keeps checking the default export's predictions, and fine-tunes an export made with `optimize=False` at PyTorch's rate. The website's page on importing ONNX says to export a model that will be fine-tuned that way.

### Training as torch.optim trains

- **torch.optim's rules.** Every optimizer takes `form`: "keras" (the default, today's) or "pytorch", which means the rule and the defaults of the torch.optim class of the same name:
    - SGD's buffer of gradients, with `dampening`: b = μ · b + (1 − dampening) · g, then w −= lr · b; Nesterov's form is w −= lr · (g + μ · b).
    - The weight decay of SGD, Adam, RMSprop, Adagrad and the others is added to the gradient. AdamW's stays decoupled, as it is now.
    - RMSprop's and Adagrad's epsilon goes outside the root.
    - The defaults are PyTorch's: epsilon 1e-8 (Adagrad's 1e-10), AdamW's decay 0.01, RMSprop's alpha 0.99, Adagrad's starting sum 0 and the others. Each is taken from torch 2.14.1, the version here, and checked against it by the reference test.

  So `torch.optim.SGD(params, lr, momentum=0.9, weight_decay=5e-4)` is `new gw.optimizers.SGD({ "learningRate": lr, "momentum": 0.9, "weightDecay": 5e-4, "form": "pytorch" })`. With a constant learning rate the two forms of SGD step alike; under a schedule only PyTorch's form steps as PyTorch does. The default stays "keras", so no model trains otherwise, and the update graphs that `tests/unit/training/optimizer-rules.test.js` pins keep their hashes.
- **Loss scaling.** Every optimizer takes `lossScale`:
    - "auto" (the default): dynamic where the model trains layers in float16, none elsewhere;
    - "dynamic";
    - a number, for a fixed scale;
    - false, for none;
    - or `{ initial, growthFactor, backoffFactor, growthInterval }`, for a dynamic scale with these settings. The defaults are `GradScaler`'s: 65,536 to start, doubled after 2,000 steps without a value that is not finite, halved at one.

  Where it is on, a step goes as follows:
    - **The objective** is multiplied by the scale, a float32 variable of the optimizer (`optimizer/lossScale`, with its count `optimizer/lossScaleSteps`). So the gradients, float16 where the layers are, grow by the scale, and those that would underflow do not.
    - **The check.** `optimizerUpdate()` divides each gradient by the scale, in float32, before clipping (as `scaler.unscale_()` comes before `clip_grad_norm_`). It then reduces over all the gradients whether each is finite, as `clipNorm` sums their squares.
    - **Skipping.** Every assignment of the update is `select(finite, new, old)`: each weight's master, the optimizer's state, its count of updates, and the averages of `ema`. So a step with an overflow changes no weight and no optimizer state, as `scaler.step()` skips `optimizer.step()`, and Adam's count counts only the updates made.
    - **What still updates.** The batch normalizations' averages and the metrics update as in any step, since PyTorch's forward pass updated them before the scaler looked.
    - **The scale** and its count change in the same step: halved at an overflow, with the count back to 0; doubled when the count reaches the interval.
    - **What is reported.** The losses reported are the unscaled ones. The model's count of steps counts every step, so a schedule and the random draws go on as PyTorch's scheduler and generator do.
    - **Accumulation** scales each batch's gradients and checks their mean in "apply"; the scale changes only there.
    - **Several resources** check the averaged gradients on the primary. A replica's residual of float16 gradients (`src/model/build/split.js`) is set back where its step was skipped, so that an infinity does not stay in it.
    - **Phases**: each phase's optimizer keeps its own scale.
    - **Sections** pass the check between stages through the host, as they pass `clipNorm`'s sum.
    - **Rounds** refuse loss scaling by name, as they refuse accumulation, until [open question 5](#open-questions) is answered.
    - **Checkpoints** keep the scale and its count, so a resumed training scales as the uninterrupted one would.
    - **Models without float16 layers** build no part of it ("auto"), and their update graphs keep their hashes.

### The ops that PyTorch code reaches for

- **Picking along an axis.**
    - **`takeAlong(x, indices, axis)`** is PyTorch's `gather` (NumPy's `take_along_axis`, ONNX's GatherElements). The indices have x's rank and the result their shape: each position picks x's element at its index along the axis.
    - **`addAlong(values, indices, axis, size)`** is `scatter_add_` into zeros of `size` along the axis (ONNX's ScatterElements with `reduction="add"`).
    - Each is the other's gradient, as `gather` and `scatterAdd` are. An index that names no position picks 0 and adds nothing, as with every picking op. Sums go in the indices' order, in float64 on the CPU, rounded once.
    - On the GPUs, `takeAlong` runs an invocation per result. `addAlong` uses the listed kernels' lists where output elements × indices are many, as `scatterAdd` does.
    - They serve the top k's values, an action's value in reinforcement learning, and the routing of a mixture of experts.
- **Sorting.**
    - **The order.** `argSort(x, axis, descending)` is PyTorch's `argsort` with `stable=True`: int32, with no gradient. Its order is `argMax`'s: NaN above every number, −0 and +0 equal, ties by position with the earlier first (when descending too).
    - **Composite ops on it.** `sort(x, axis, descending)` is `takeAlong(x, argSort(...))`. `argTopK(x, k, axis, largest)` is the first k of the sort (PyTorch's `topk` with `sorted=True`, ties by position). `topK(x, k, axis, largest)` is `takeAlong(x, argTopK(...))`. The values' gradient is `takeAlong`'s. A model that takes both a top k's values and its indices has two equal `argTopK` nodes, which the compiler merges, as it merges the outputs of an op of one's own (`src/ops/several.js`).
    - **The reference kernel** sorts each row stably, in that order.
    - **On `"webgpu"`, `"vulkan"` and `"cuda"`**, a row that fits a workgroup's memory is sorted there (bitonic, each key with its position, so equal keys keep their order). A longer row goes through the listed kernels' radix sort, with keys that order floats as numbers: their bits with the sign turned, NaN made the largest, −0 made +0, and the row as the higher digits. `argTopK` of a small k uses a selection of the k best per row, where that is measured faster than the sort.
    - **On WebGL**, a bitonic network, one draw per stage.
    - **Every dtype**, as for every op: float64 where `"vulkan"` and `"cuda"` hold it, on the host elsewhere.
    - **Formats.** The ONNX import reads TopK (both its outputs), GatherElements and ScatterElements with `reduction="add"`, and the exports write them.
- **A largest by index.** `indexMax(values, indices, axis, size)` is `indexAdd` with the largest in place of the sum. In PyTorch it is `index_reduce_(axis, indices, values, "amax", include_self=False)` on a tensor of the dtype's lowest value; in PyTorch Geometric, `scatter_max` over edges.
    - A row no index reaches holds the dtype's lowest value (−Infinity, an integer's smallest, false), as `reduceMax` of nothing does. A row with a NaN holds NaN, and +0 wins over −0, as with `reduceMax`.
    - Its gradient is `indexMaxGrad`, a composite op, as `reduceMaxGrad` is: each value that reaches its row's largest (or NaN) gets a share of the row's gradient, values that tie sharing it.
    - On the GPUs it walks the listed kernels' lists with a largest in place of the sum (`maxF32`'s rule for NaN and −0), and goes directly where the lists would be short. On WebGL each result element walks every index, as `indexAdd` does there.
    - The GAT's softmax then subtracts each node's largest, as PyTorch's does.
- **einsum.** `einsum(equation, a, b?)` is a composite op. Its decomposition is the ONNX import's lowering (transposes, reshapes and one `matmul`, or a `reduceSum` of one operand), moved to `src/ops/definitions/composite/einsum.js`, and the import calls it. A diagonal (a letter twice in one operand), more than two operands, and a letter summed in one operand alone stay refused by name. The PyTorch export writes `torch.einsum`.

### Encoder–decoders that write

- **Generation of several inputs.** `generation: { input }` (an Input layer of the model, or its name) names the input that is written step by step. The model's other inputs are held: given once per sequence, whole, as `predict()` takes them. `generation: true` stays the option for a model of one input.
- **What runs once.** What depends on the held inputs alone (an encoder, a source's padding mask) is not in the decoding pass. Each of its values that a stepping layer reads becomes a state of the pass, set once per sequence by the prompt's pass, which runs over the held inputs and the prompt together. Where the prompt cannot run as one pass (a recurrent layer), a pass of the held part alone sets those states, and the prompt goes token by token, as now.
- **Attention** decodes three more kinds:
    - a cross-attention, whose query is the step and whose keys and values come from a held value: their projections are made once per sequence and held as its states, [batch, source steps, heads, size];
    - a held mask (the source's padding), used as it is;
    - a mask of the written sequence (the target's padding), whose value at each position is kept beside the keys, so that the cache's positions stay masked as they were written.
- **The API.** `generate(prompt, { length, inputs })` takes the held inputs in the model's order, with null in the written input's place, as `predict()` takes a list: tensors, or arrays of tokens (one per prompt). `decoder().feed(steps, { inputs })` takes them with the first steps, and `reset()` forgets them.
- **Saved models** keep which input is written and which are held. Such a file gets a `MODEL_FORMAT` (or `GRAPH_FORMAT`) of its own, so that an older reader refuses it rather than misreading it.
- **In sections**, the held states stay on the section that reads them, as the other states do.
- **In the zoo**, the translator writes beside PyTorch's greedy decoding: the loop of PyTorch's translation tutorial over `torch.nn.Transformer`. A published encoder–decoder is [open question 4](#open-questions).

## Steps

The order proposed; the owner chooses. Each step ends with its tests and the documents it touches: the declarations, `docs/architecture/api.md`, the website's pages of its layers, ops, optimizers or import, and the README's "Getting started" and the examples where they show what changed. Where `src/` changed, the step also rebuilds `dist/`, and runs `npm run features` where ops changed. A new op comes with what AGENTS.md lists:

- a definition, and a reference kernel or a decomposition;
- a gradient;
- the tests of graph rules, kernels and autodiff;
- conformance cases;
- an entry in the exports' tables or `NOT_EXPORTED`;
- its use in `everyOp()`;
- its row on the website's Ops pages.

Steps 10, 11 and 13 need the PyTorch environment (`.venvs/pytorch`); every step that changes a port runs the zoo. Steps 1, 2, 3, 5, 6, 7, 9, 11, 12 and 13 are independent of each other once their order is chosen. Step 4 follows 3 (they share the conversions of a parameter's key), 8 follows 7 (both change the optimizers' base class), 10 follows 9, and 14 comes last.

1. **Padding as PyTorch pads** ([design](#layers-as-torchnn-defines-them): padding as numbers). **Done when**:
    - every padding form of the convolutions and pools computes what torch.nn's module does (`tests/reference/pytorch-import.test.js`): Conv2d with `padding=1` and stride 2, and with `padding_mode="reflect"`; ConvTranspose2d of kernel 3, stride 2, `padding=1` and `output_padding=1`; MaxPool2d with `padding=1` and `ceil_mode=True`; AvgPool2d counting its padding and not;
    - the pooling ops' conformance cases with pads pass on the CPU and the GPUs;
    - the ONNX import reads PyTorch's pools without a pad op;
    - the zoo's ports (`torch-blocks.js`, `resnet.js`) pad by number and pass on every backend;
    - MobileNet-V3-small's and EfficientNet-B0's predictions are measured beside the release's (`tests/bench/zoo/zoo.mjs`).
2. **Batch normalization and recurrent biases as PyTorch keeps them** ([design](#layers-as-torchnn-defines-them): the unbiased average, two biases). **Done when**:
    - `zoo.py` compares the running variance as PyTorch keeps it, and `sequences.py` trains `bias_hh`;
    - ResNet-18's and the LSTM's tests pass in float64 within what they pass by today (1.1e-10 and 1e-14);
    - the reference tests take a training step of a BatchNorm2d and of an LSTM with two biases, beside PyTorch's.
3. **Layer scale, class tokens, stochastic depth** ([design](#layers-as-torchnn-defines-them), and [a parameter at its own key](#weights-as-they-are-published)). **Done when**:
    - ConvNeXt's and DeiT's ports use `LayerScale`, `ClassToken` and `PositionEmbedding`, read at torchvision's and transformers' keys, and `vision.py` hands the state dicts over as published;
    - EfficientNet's, ConvNeXt's and DeiT's ports have `StochasticDepth` (at 0 where the zoo compares);
    - its statistics are tested: the rate's share of samples dropped, the rest scaled, inference unchanged, the same draws on every backend and after a checkpoint is resumed;
    - the zoo passes as before.
4. **The layout of a layer of one's own** ([design](#weights-as-they-are-published)). **Done when**:
    - the GCN's and GAT's layers declare their layouts and import with `strict: true`, and `importWithOwn()` is gone;
    - a custom layer's layout and its refusals (a key the file lacks, a shape that does not fit) are tested in `tests/unit/model/import.test.js`.
5. **GPT-2's file as published** ([design](#weights-as-they-are-published)). **Done when**:
    - the zoo's GPT-2 imports `model.safetensors` as OpenAI published it (`text.py` hands it over without renames) and passes;
    - the GPT-2 example drops its rearranging (`examples/nlp/gpt2/model.mjs`);
    - `conv1d` is tested: a square matrix read as it is with the option, transposed without it.
6. **ONNX exports that fine-tune** ([design](#weights-as-they-are-published)). **Done when** EfficientNet-B0's ONNX import, exported with `optimize=False`, fine-tunes at PyTorch's learning rate (SGD at 0.01) beside PyTorch's model in inference mode; the harness counts that export's BatchNormalization nodes, so that a torch that folds them anyway fails by name; `FINE_TUNING` of `harness/onnx.js` is PyTorch's rate, and its comment says where the folding happens; and the website's ONNX page says how to export a model to fine-tune.
7. **torch.optim's rules** ([design](#training-as-torchoptim-trains)). **Done when**:
    - each optimizer with `form: "pytorch"` steps as torch.optim's class does from the same weights and gradients, over a schedule whose rate changes (a new `tests/reference/pytorch-optimizers.test.js`, as `keras-optimizers.test.js` is beside Keras);
    - the zoo's ports use the form where they port a torch.optim recipe, and pass;
    - the update graphs of `form: "keras"` keep their hashes.
8. **Loss scaling** ([design](#training-as-torchoptim-trains)). **Done when**:
    - a model whose float16 gradients underflow without it trains with it (`tests/unit/training/`);
    - a step with a gradient that is not finite changes no weight, optimizer state or count of updates, updates the batch normalizations' averages, and halves the scale;
    - the scale doubles after its interval;
    - accumulation, several resources, phases and sections scale and skip as the design says, and rounds refuse it by name;
    - a checkpoint resumes the scale;
    - the GPU cases train float16 with it beside the CPU (`mixedTrainingAgrees`);
    - the zoo's harness gains float16, and ResNet-18 and BERT train in it beside PyTorch's autocast and `GradScaler` (their losses by the yardstick, the skipped steps counted on both sides);
    - a model without float16 keeps its update graph's hash.
9. **Picking along an axis** ([design](#the-ops-that-pytorch-code-reaches-for)). **Done when** `takeAlong` and `addAlong` run on every backend in every dtype; agree with PyTorch's `gather` and `scatter_add_` (a new `tests/reference/pytorch-ops.test.js`); and the ONNX import reads GatherElements and ScatterElements' "add".
10. **Sorting and the top k** ([design](#the-ops-that-pytorch-code-reaches-for), after step 9). **Done when**:
    - `argSort`, `sort`, `argTopK` and `topK` run on every backend in every dtype;
    - their conformance cases pass on the CPU and agree exactly on the GPUs: ties, NaN, −0, rows longer than a workgroup's memory, a k of 1 and of the whole row;
    - they agree with PyTorch's (`stable=True`);
    - the ONNX import reads TopK;
    - a mixture of experts joins the zoo and passes beside PyTorch's on every backend: a block of 8 experts, each token routed to its best 2 as in Mixtral, in torch.nn, on Tiny Shakespeare's windows as the language models use them. It comes with its test file, its port, its PyTorch side, and its row in the zoo's plan.
11. **A largest by index** ([design](#the-ops-that-pytorch-code-reaches-for)). **Done when** `indexMax` runs on every backend, its listed kernel agrees with its direct one, it agrees with PyTorch's `index_reduce_` with "amax", and the GAT's port subtracts each node's largest and passes beside a PyTorch side that does so too.
12. **einsum** ([design](#the-ops-that-pytorch-code-reaches-for)). **Done when** `einsum` is an op of the builder, agrees with `torch.einsum` on the equations that the ONNX import's tests take, and the import calls it.
13. **Encoder–decoders that write** ([design](#encoderdecoders-that-write)). **Done when**:
    - the zoo's translator, created with `generation: { "input": target }`, writes beside PyTorch's greedy decoding on every backend: its tokens, and the decoding pass's scores along the text float64 writes, compared as GPT-2's are;
    - `generate()` and `decoder()` take held inputs;
    - a saved model with held inputs writes after it is loaded;
    - the refusals are tested;
    - `COVERS` in `tests/categories.js` runs the translator's test for `src/model/generation/`;
    - generation's page and `docs/architecture/model.md` lose their sentences saying that a model in sections does not generate, which `model.d.ts` and `sections-generation.test.js` contradict.
14. **The documents, and what is left.** **Done when**:
    - the website's "Settings to match" says which option gives each of PyTorch's behaviours (`padding`, `paddingMode`, `countPadding`, `ceilMode`, `movingVariance`, `recurrentBias`, `form`, `lossScale`) and names the conventions (channels last, the normalizations' epsilon, BatchNorm's momentum as the share kept, MultiheadAttention's order of inputs), with no workaround left but what [open question 3](#open-questions) leaves;
    - the page on importing from PyTorch has the new rows (layer scale, class token, positions, GPT-2's `Conv1D`, layers of one's own);
    - the layers', ops' and optimizers' pages have theirs;
    - `docs/architecture/api.md` and `model.md` say what changed;
    - the open questions' outcomes are here, and this plan is in `done/`.

### Step 1: padding as PyTorch pads, what was found (2026-12-25)

- **The layers.** `padding` takes ZeroPadding's forms on every convolution and pooling layer (`paddingOf()` in `src/layers/spatial.js`, which now holds the forms that `borders.js` had). A convolution passes them as the op's `pads` with "valid", as "causal" always was. `paddingMode` other than "zeros" is the op `pad` in PyTorch's mode before the convolution, which then pads nothing (`prepared()` in `convolution.js`): the depthwise and separable layers take it too, and a transposed convolution refuses it, as PyTorch's does. A transposed convolution's padding of numbers is PyTorch's (`paddedAxis()` in `transpose.js`), its `outputPadding` 0 where not given.
- **The ops.** `maxPool`, `maxPoolGrad` and `avgPool` gained `pads` and `ceilMode`, and `avgPool` `countPadding`, all with defaults: an older file loads with them, and an older reader refuses a newer file's by name ("has no attribute"), as conv2d's `pads` did on 2026-12-07, so `GRAPH_FORMAT` stays. `windowAxes()` (`pool-windows.js`) places the windows from the pads, with PyTorch's rule for a last window of ceilMode (it starts inside the input or its padding before); `windowCounts()` gives each window's count, which with `countPadding` runs to the padding's end and no further, as PyTorch's divisor does. The GPUs' pool kernels needed nothing new: their windows already took a position outside x as padding, so `maxPool.windows` and `maxPoolGrad.windows` (WGSL, and so `"vulkan"`'s and `"cuda"`'s) only read the geometry from the new attributes.
- **The pools' padding is smaller than the window on each side**, which the layer checks when it is made: every window then holds a position of the input, under ceilMode too. PyTorch asks for at most half the window, so every PyTorch pool fits.
- **The formats.** The ONNX import passes a pool's `pads`, `ceil_mode` and `count_include_pad` to the op: its pad before a "valid" pool, the blocks of −Infinity of a max pool and the refusal of other averages are gone. PyTorch's ResNet with `MaxPool2d(3, 2, 1, ceil_mode=True)`, from both exporters, imports without a pad op (`tests/reference/onnx-import.test.js`). The ONNX export writes the attributes, and ONNX Runtime computes what `predict()` does with `ceil_mode` and `count_include_pad` together (`tests/reference/onnx-export.test.js`, the new cases of `tests/helpers/onnx-cases.js`). The PyTorch export pads after each axis what a last window of ceilMode reaches, and gives `_avg_pool` the counts with `countPadding`. The Keras and TensorFlow.js exports refuse each new option by name; for a convolution padded by numbers they suggest a ZeroPadding before it, but not for a pool, where those zeros would be among its values.
- **Against PyTorch** (`tests/reference/pytorch-import.test.js`): Conv2d with `padding=1` and stride 2; `padding_mode` "reflect", "replicate" and "circular"; ConvTranspose2d with `padding=1` and `output_padding=1`; MaxPool1d and MaxPool2d with padding and `ceil_mode`; AvgPool2d counting its padding (PyTorch's default) and not; AvgPool3d with `ceil_mode`. Each agrees within 1e-4, and the PyTorch export of such a model runs in PyTorch as `predict()` does (`tests/reference/pytorch.test.js`).
- **The zoo.** `conv()` of `torch-blocks.js` passes PyTorch's padding as it is, and ResNet's max pool takes `padding: 1`: no ZeroPadding is left in the ports. ResNet-18, MobileNetV3-Small, EfficientNet-B0, the U-Net and DDPM's U-Net pass as before on every backend.
- **Speed** (`tests/bench/zoo/zoo.mjs`, float32 on the RTX 3090, the ports as the release had them and as they are now, each run a process of its own). The pads' copies are gone from the predictions: MobileNetV3-Small's (a batch of 128) takes 7.6 ms where it took 10.7 on `"cuda"`, 6.7 for 8.6 on `"vulkan"` and 7.7 for 9.8 on `"webgpu"` (the 2.0 ms that [WebGPU's speed](done/2026-12-22-webgpu-speed.md#what-is-left-measured-2026-12-23) found in its copies); EfficientNet-B0's (64) 18.0 for 20.8, 16.6 for 19.2 and 18.2 for 21.3. The training steps are 2 to 7% faster, but for MobileNet's on `"cuda"`, which took 44.8 to 53.3 ms run to run, alternated with HEAD's sources, and 45.8 to 49.5 ms with these: the same. The release's baseline had that step at 39.7 ms (`tests/bench/baselines/2026-12-23-release-zoo.json`): the machine's state today, not the change, is what moved it.

### Step 2: batch normalization and recurrent biases as PyTorch keeps them, what was found (2026-12-25)

- **The running variance.** `movingVariance: "unbiased"` multiplies the batch's variance by n / max(n − 1, 1) before it joins the average, n the values a feature has in the batch: `reducedCount()` of `src/ops/definitions/rules.js`, a tensor of the batch's size times the positions, as the normalizations' gradients count them. A feature of one value keeps its variance, 0, where PyTorch refuses to train. The layer keeps the option as `averagedVariance`: `movingVariance` was already the average's variable. The default builds the graph it did.
- **Two biases.** `recurrentBias: true` makes a SimpleRNN's or an LSTM's `bias` [2, gates · units]; their `weightsOf()` (`cells.js`) adds the rows where the one bias was added, so `ops.lstm` and the cells take what they took, and each row gets the sum's gradient. The rows are cast to the sequence's dtype first where that is wider (`biasRows()`): a precision plan keeps ops on weights alone in their own dtype, so under `compile.precision: "float64"` the slices and the sum were float32, and the rows' changes 2.7e-8 from float64's. A GRU's two biases of `resetAfter` go through the same helper, which closes the GRU's part of [the zoo's](done/2026-12-20-model-zoo.md#open-questions) open question 7. A GRU refuses the option by name: its two biases are `resetAfter`'s, which enter the cell apart. With `unitForgetBias`, the 1 is in the input's row and the state's is the initializer's. Bidirectional's backward copy takes the option from the forward layer's settings. `importWeights()` reads `bias_ih` and `bias_hh` into the two rows (`stacked`), and still adds them up into one bias without the option.
- **The exports.** The Keras and TensorFlow.js exports refuse both options by name, as step 1's; their table names the property a layer keeps an option in where that is not the option's name.
- **Against PyTorch** (`tests/reference/pytorch-training.test.js`, new): a BatchNorm2d's running mean and variance, gamma and beta after two steps of SGD; an LSTM's and an RNN's two biases after two steps from PyTorch's state dict, and the trained models' predictions: each within 1e-5, in float32.
- **The zoo.** `zoo.py` compares `running_var` as PyTorch keeps it (its `norm_counts()` and the rewrite in `step_changes()` are gone), the ports' BatchNorm2d takes `movingVariance: "unbiased"` (`norm()` of `torch-blocks.js`), and `sequences.py` trains `bias_hh` beside the port's LSTM with `recurrentBias`. ResNet-18, MobileNetV3-Small, EfficientNet-B0, the U-Net, the LSTM, the GRU and the TCN pass on every backend. In float64 the LSTM's bias changes 3.7e-15 to 8.7e-15 from PyTorch's (PyTorch's own runs 3.6e-15 apart), and its run's loss 6.3e-16 after 18 steps; the GRU's bias 7.2e-15, where it was 6.7e-8, and its run's loss 1.8e-15, where it was 2.3e-9. The TCN's Conv1D kernels stay 2.7e-8 apart: the reshape of a kernel is the same question's.

### Step 3: layer scale, class tokens, stochastic depth, what was found (2026-12-25)

- **The layers.** `LayerScale` and `ClassToken` (`src/layers/parameters.js`) hold one trained variable each, `gamma` [channels] and `token` [features], cast to the input's dtype. Each checks that its input is floats of the features its variable was made for, which a `share()` node on other inputs would otherwise broadcast. `StochasticDepth` (`dropout.js`) is Dropout with one draw per sample, or one for the batch, broadcast over the rest; at rate 0, and outside training, it adds no op, so a port at 0 builds the graph it did. The Keras and TensorFlow.js exports refuse the three by name, as any class they do not write.
- **Its draws** are the same on every backend: a GPU case (`tests/cases/webgpu/training.js`) trains a residual network of the three on `"webgpu"`, `"vulkan"` and `"cuda"` beside the CPU, its losses within 1e-4. The batch's one draw (`mode: "batch"`) is a value of one element, which the placement keeps on the host beside the step's count, as small work. The share dropped, the scale of the rest, the seed, the step and a checkpoint resumed are `tests/unit/layers/layers-parameters.test.js`'s.
- **A parameter at its own key.** `ownKey()` of `pytorch.js` takes the layer's own key where the file has it, else its module's `weight` (or timm's `gamma`, for a LayerScale). `squeezed()` of `convert.js` reads a tensor whose shape is the weight's with axes of 1 among it, and `firstRows()` passes over axes of 1 before the rows (ViT's [1, positions, dim]). Tested against tensors written by hand (`import.test.js`) and against PyTorch's own, a `ParameterDict` of the three on a channels-first input (`pytorch-import.test.js`).
- **The zoo.** ConvNeXt's and DeiT's ports use `LayerScale`, `ClassToken` and `PositionEmbedding`, and import torchvision's and transformers' state dicts as published: `vision.py` lost its renames, and the two tests their `importWithOwn()` (the GCN's and the GAT's stay until step 4). EfficientNet's, ConvNeXt's and DeiT's ports have `StochasticDepth`, at torchvision's and timm's rates per block (`stochasticDepth`, 0 where the zoo compares). The harness finds a parameter's key at the layer's own name (`PARAMETERS` of `harness/layout.js`). ConvNeXt-Tiny, DeiT-tiny, EfficientNet-B0, MobileNetV3-Small, ResNet-18, the GCN and the GAT pass on every backend as before: ConvNeXt's float64 runs end within 5.6e-16 of PyTorch's losses, DeiT's within 2.7e-15.
- **The documents.** The website's rows (LayerScale on the core page, ClassToken beside PositionEmbedding, StochasticDepth beside the dropouts) and its page on importing from PyTorch, which no longer sends a parameter of no module to a layer of one's own; `api.md`, and `model.md`'s paragraph on importing weights, which also had step 2's two biases to catch up on.

### Step 4: the layout of a layer of one's own, what was found (2026-12-25)

- **Declared on the class.** `static pytorchLayout` maps each variable's name to its key under the layer's module (`""` for the module's own key). `declaredLayout()` of `pytorch.js` reads each key with step 3's `squeezed()`, as it is or with axes of 1 dropped (PyTorch Geometric's `att_src` [1, heads, size] for a variable [heads, size]). It adds to the table's layout of the layer's type, so a subclass of a library layer can declare a variable of its own beside those the table converts. A variable it does not name is missing ("PyTorch's layout of a … layer has nothing for it"), and a layout that maps a name to anything but a string is refused by name. `built.layers` now gives inner layers their layer object too, so a layer of one's own inside TimeDistributed is read at the wrapper's module.
- **Tests** (`tests/unit/model/import.test.js`): graph attention's parameters, a parameter at the module's own key, one inside TimeDistributed, and a Dense with a scale of its own; a key the file lacks, a shape that does not fit, a variable the layout does not name, a class without a layout, and a layout that is no map of keys.
- **The zoo.** The GCN's and GAT's layers declare their layouts (`models/own-layers.js`) and import with `strict: true`, as every port does: `importWithOwn()`, its table `OWN` and the harness's `load` hook are gone. Both pass on every backend as before; their float64 runs stay 1.6e-8 from PyTorch's, the loss's sample weights in float32 that [the zoo's step 9](done/2026-12-20-model-zoo.md#step-9-graphs-what-was-found-2026-12-20) found.
- **The documents.** The declarations (`Layer.pytorchLayout`), the website's page on custom layers (an example) and its page on importing from PyTorch (a row), `api.md`, `model.md` and `testing-and-tools.md`.

### Step 5: GPT-2's file as published, what was found (2026-12-25)

- **Its attention by its keys, its Conv1D by an option.** MultiHeadAttention's layout reads GPT-2's attention where the file has `c_attn.weight`: the query's, key's and value's kernels a third of its columns each, as they are (`columnBlock()` of `convert.js`), their biases thirds of `c_attn.bias`, the output `c_proj` as it is. Its saved causal masks, `attn.bias` and `attn.masked_bias`, are passed over: `COUNTERS` of `pytorch.js` are now functions of the module, since GPT-2's are told by its keys. `importWeights()` takes `conv1d`, true or a list of Dense layers' names, which read a `Conv1D`'s [in, out] as it is; it is refused without `layout: "pytorch"`, as anything but true, false or a list of strings, and where it names no Dense layer of the model.
- **The example and the zoo.** `loadGpt2Weights()` of `examples/nlp/gpt2/model.mjs` is one call, `importWeights(file, { layout: "pytorch", names, conv1d: true })`, where it was 70 lines of `readSafetensors()`, cutting columns and `setWeights()`; `tests/reference/gpt2.test.js` gives the same scores as before, 5.3e-5 from PyTorch's at most, and the same tokens. The zoo's PyTorch side hands GPT-2's state dict over as published (`text.py`'s renames and transposes are gone), and `modelTest()` takes `conv1d`, for the import and for the layout of the comparisons (`harness/layout.js` reads a change of `c_attn` by its columns). GPT-2 passes on `"js"`, `"webgpu"` and `"cuda"` in float32 and bfloat16, as before: in float32 its predictions are 2.2e-6 from float64's on the GPUs (PyTorch's float32 2.25e-6), and every backend writes float64's 16 tokens. `"vulkan"` was left out of this run (its loader pointed at no driver, `VK_DRIVER_FILES`), since GPT-2 in float32 is not run on it on this machine; the import does not depend on the backend.
- **The declarations' table was behind.** `ImportWeightsOptions.layout` listed the modules of the release; it now has those of steps 2 to 5 (two biases, parameters of no module, `pytorchLayout`, GPT-2's attention and `Conv1D`), and its note on settings no longer says that our padding is no number. `api.md`'s signature of `importWeights()` had not shown `pytorchLayout` since step 4: it does now, with `conv1d`.
- **The documents.** The declarations (`conv1d`), the website's page on importing from PyTorch (two rows, and a section on GPT-2's file, where it said such a file needs `setWeights()`), the example's README (its table of tensors, now all of one call), `api.md`, `model.md` and `testing-and-tools.md`.

### Step 6: ONNX exports that fine-tune, what was found (2026-12-25)

- **The library did change.** The design said it would not, since the import reads a BatchNormalization node apart. But the file PyTorch exports with `optimize=False` was refused: it holds a `CastLike` for each batch normalization (49 in EfficientNet-B0, 34 in MobileNetV3-Small), which the default optimization folds away. They feed only the batch's statistics of PyTorch's `native_batch_norm`, which no output reads. So the import now reads only the nodes the outputs need, whether the option `outputs` names them or not (`chosenOutputs()` of `src/model/onnx/import/index.js`), and reads `CastLike` too, a Cast to its second input's dtype (folded where both are known). Test: `tests/unit/model/import-edge-cases.test.js`.
- **The zoo.** `zoo.py` exports each model twice, by default (`model.onnx`) and with `optimize=False` (`model-unfolded.onnx`), counts each file's BatchNormalization nodes and the model's BatchNorm modules (EfficientNet-B0: 0 and 49 of 49), and fine-tunes PyTorch's model in inference mode, 4 steps of SGD at 0.01 on the step's batch (`fine_tuning()`, in its float64 and float32 runs). `harness/onnx.js` checks the default export's predictions, as before, and imports the other: its predictions, and its 4 steps at PyTorch's rate (`FINE_TUNING`, whose comment says where the folding happens), each step's loss against PyTorch's; where an export with `optimize=False` keeps fewer nodes than the model has normalizations, it fails by name. EfficientNet-B0 passes on every backend: its fine-tuning losses are 0.3 to 0.5 times PyTorch's own float32 distance from float64's, and 4 steps take the batch's loss to 0.95 of where it started (where the folded file fine-tuned at 0.0001, the zoo's step 3). MobileNetV3-Small passes too, its losses 0.9 to 1.4 times PyTorch's distance, its batch's loss at 0.82.
- **Found: `"source"` never named a safetensors file's extra keys.** That layout passes over a file's tensors of no float dtype (counters), by the dtype its entries carry; a safetensors file's entries carried only the file's code ("F32"), so every key passed as a counter, and `strict` let a state dict of a module whose export folded its normalizations load into the folded weights without a word (2.1e-2 off in a probe). The reader's entries now carry GradWeaver's dtype as the other readers' do (`src/model/safetensors/reader.js`); test: `tests/unit/model/import-edge-cases.test.js`. A probe showed the rest: an export with `optimize=False` keeps the state dict's names, so a state dict comes into its import with `"source"` exactly.
- **The documents.** The website's page on importing ONNX (how to export a model to fine-tune, and that nodes no output reads are not read), the declarations (the layout "source"), `formats.md`, and the zoo's open question 8.

### Step 7: torch.optim's rules, what was found (2026-12-25)

- **One option, three changes.** Every optimizer takes `form`, "keras" (the default) or "pytorch". Form "pytorch" adds the weight decay to the gradient, `g + weightDecay * w`, before the rule (`updateEach()` reads the weight first), but AdamW's (`static pytorchDecoupled`), which stays decoupled as before; keeps SGD's and RMSprop's buffers without the learning rate, in a slot `b`, so that a checkpoint of one form does not pass for the other's; and adds epsilon where torch.optim does, RMSprop's and Adagrad's outside the root and Adamax's to |g| inside the max. Adam, AdamW, Adadelta and Nadam keep their graphs but for the defaults: torch.optim's rules are theirs, but for the order of rounding. The defaults that differ are each class's `static pytorchDefaults`, torch 2.14.1's as its constructors have them, which `defaultOf()` picks by form.
- **torch.optim's options that Keras lacks.** SGD's `dampening`, of form "pytorch" alone, since its first update takes the gradient whole (a select on the count of updates, only where there is a dampening); Nesterov's momentum is refused with a dampening or without a momentum, as torch.optim's is. Adagrad's `learningRateDecay` (`lr_decay`) and Nadam's `momentumDecay` (`momentum_decay`) mean the same in either form, so both take them: Keras's Nadam is torch.optim's with a `momentum_decay` of 1, and form "keras" keeps its graph at that default. Lion refuses form "pytorch", as torch.optim has no Lion. Not done: `maximize`, the `decoupled_weight_decay` of Adam (which is AdamW) and of NAdam, and torch.optim's other classes.
- **Checked against torch 2.14.1.** `tests/reference/pytorch-optimizers.test.js` runs 18 cases, each class with torch.optim's defaults alone (its learning rate too) and with its options and a weight decay under a learning rate that changes from step to step, from 0 (set into the groups before each step, as a scheduler does), 8 steps each: every weight within 2e-6 of torch.optim's, on the first run. The same cases in form "keras" fail 16 of the 18; the two that pass are Adam's defaults, whose epsilon of 1e-7 against 1e-8 is below float32's precision at gradients of about 1, and AdamW with a given decay, which is the same in both forms.
- **Form "keras" is what it was.** The update graphs of 15 settings of the optimizers in form "keras" hash as they did at d00d1f13, now pinned in `tests/unit/training/optimizer-forms.test.js`, beside the defaults of each form, the refusals, the settings through a file (which name the form where it is "pytorch") and SGD's dampened buffer worked out by hand.
- **The zoo.** Its runs port torch.optim recipes, so the harness's SGD and AdamW are of form "pytorch", and the specs no longer give AdamW's `epsilon` of 1e-8, which was there to meet torch.optim's default: `zoo.py` hands torch.optim only what a spec gives, so the two sides' defaults meet. The 17 models but GPT-2 and SmolLM pass on every backend, `"vulkan"` too (85 of 85); GPT-2 and SmolLM pass on `"js"`, `"webgpu"` and `"cuda"`, `"vulkan"` left out as at step 5.
- **The documents.** The declarations, the website's Optimizers page (the option, and "From PyTorch", which listed the differences that the form now closes), its page on importing from PyTorch, the lesson's link, `api.md` (the forms), the README's features, and the PyTorch example, which fine-tunes with torch.optim's Adam.

## Where the code goes

- **Padding**:
    - `src/layers/conv/convolution.js` and `transpose.js`; `src/layers/borders.js` (its forms, shared); `src/layers/pooling/windows.js`;
    - `src/ops/definitions/conv-shapes.js`, `composite/pool.js`, `pool-grad.js` and `pool-windows.js`; `src/backend/webgpu/shaders/pool.js`;
    - `src/model/onnx/import/ops/spatial.js`, `src/model/onnx/export/spatial.js`, `src/model/pytorch/spatial.js`.
- **Normalization and biases**: `src/layers/normalization/batch.js`; `src/layers/recurrent/recurrent.js`, `cells.js` and `bidirectional.js`; `src/model/import/pytorch.js`.
- **The new layers**: `LayerScale` and `ClassToken` in a file of their own in `src/layers/`; `StochasticDepth` beside Dropout (`src/layers/dropout.js`, or a file of its own past 250 lines). Their layouts go in `src/model/import/pytorch.js`, and the conversion that drops axes of size 1 in `src/model/import/convert.js`.
- **A layer's own layout**: `src/layers/layer.js`, `src/model/import/pytorch.js`, `src/types/layers.d.ts`.
- **GPT-2**: `src/model/import/pytorch.js` and `index.js` (the option), `src/types/model.d.ts`; `examples/nlp/gpt2/model.mjs`; `tests/zoo/python/text.py`.
- **ONNX for fine-tuning**: `tests/zoo/python/zoo.py`, `tests/zoo/harness/onnx.js`, `docs/website/pages/docs/import/onnx.html`.
- **Optimizers**: `src/optimizers/optimizer.js` (`form`, the decay added to the gradient) and each optimizer's file; `src/types/optimizers.d.ts`.
- **Loss scaling**:
    - a file of its own in `src/optimizers/`;
    - `src/model/build/scope.js` (`optimizerUpdate()`); `finish.js` and `phases.js` (the objective scaled); `accumulate.js`;
    - `src/model/parallel.js` and `src/model/build/split.js` (the residual), the sections' stages;
    - `src/model/save.js` (checkpoints).
- **Ops**:
    - definitions: `src/ops/definitions/pick.js` (`takeAlong`, `addAlong`, `indexMax`); a new `src/ops/definitions/sort.js` (`argSort`); `composite/sort.js` (`sort`, `argTopK`, `topK`), `composite/index-max-grad.js`, `composite/einsum.js`;
    - reference kernels in `src/ops/reference/`;
    - GPU kernels in `src/backend/webgpu/shaders/` (a new `sort.js`: rows in a workgroup, and the radix sort's float keys over `index-lists.js`; `pick.js`: along an axis, and the largest along a list) and `kernels/list.js`; WebGL's in `src/backend/webgl/shaders/`;
    - the exports' tables (`src/model/pytorch/ops.js`, `src/model/onnx/export/ops.js`) and the ONNX import's (`src/model/onnx/import/ops/`);
    - conformance cases in `tests/cases/conformance/`.
- **Generation**:
    - `src/model/build/decoding.js`, `src/model/index.js` (the option), `src/model/generation/` (`generate.js`, `decoder.js`, `stepper.js`);
    - `src/layers/attention/heads.js`, `src/layers/mask.js`;
    - `src/types/model.d.ts` and `layers.d.ts`.
- **Tests beside PyTorch**: `tests/reference/pytorch-import.test.js` (padding, biases, parameters), and new files for the ops and the optimizers; the zoo's mixture of experts in `tests/zoo/` (its test file, `models/`, `python/`).

## Risks

- **Options reach far.** Each option reaches the imports and exports (ONNX's and PyTorch's; Keras's format cannot hold padding by numbers, so the Keras export refuses such a layer by name), saved models, and the website's tables. A default that changed would change models silently, so the defaults stay as they are and tests pin them (the optimizers' hashes among them).
- **Sorting on the GPUs is work of its own.** The order must be exact on every backend: the results are integers, compared exactly (`tests/cases/conformance/agreement.js`). The radix passes need memory for long rows (GPT-2's 50,257 a row), and WebGL's draws must stay within the 2 s after which Windows resets the GPU.
- **Loss scaling touches every training path**, as phases did ([the first release](2026-12-14-first-release.md#risks)): the fused step, accumulation, several resources and their residuals, sections, phases, checkpoints. Some combinations may be refused by name at first.
- **The decoding pass's build changes** for held inputs, and the forms of sections and saved models change with it.
- **The zoo's time.** Each file must stay within its 10 minutes in `npm run test:all`, and the mixture of experts, float16 and the translator's writing add comparisons.
- **PyTorch's exporter** changes with torch's and onnxscript's versions (2.14.1 and 0.7.2 here), which `npm run dependency` does not pin: an exporter that folds the normalizations even with `optimize=False` fails step 6's count by name.

## Not in this plan

- Weight normalization and spectral normalization: parametrizations of a layer's weight (the TCN's paper trains with the first, GANs' discriminators with the second), a design of their own.
- SentencePiece's Unigram tokenizer (T5, Marian, Llama 2), which every published translator but BART needs ([the first release](2026-12-14-first-release.md#open-questions), open question 3).
- Eager ops, and dynamic shapes other than the batch ([the core plan's](2026-11-27-core-architecture.md#open-questions) open questions 2 and 3).
- A detector's non-maximum suppression, whose number of boxes depends on the data: `topK` and masks make a fixed-size form of it writable, and a detector in the zoo is for later.
- A spectrogram for speech (Whisper's log-mel front end).
- The ports' speed (the work of [faster than PyTorch](done/2026-12-16-faster-than-pytorch.md)), TF32 (its open question 1), and what `precision: "float64"` means ([the zoo's](done/2026-12-20-model-zoo.md#open-questions) open question 7).
- Loss scaling for bfloat16, whose range is float32's.
- PyTorch's parameter groups beyond `excludeFromWeightDecay`.

## Decisions (proposed)

1. **PyTorch's behaviour as options of the layers and optimizers that exist, with their defaults unchanged** (Keras's): no model or file changes meaning, and a port says what it ports. No classes of PyTorch's names beside them.
2. **Padding as numbers in `padding`**, in the forms ZeroPadding takes, given to the ops as `pads`; the pooling ops take `pads` as the convolutions do, with `ceilMode` and `countPadding`.
3. **The names `movingVariance: "unbiased"`, `recurrentBias: true`, `paddingMode`, `countPadding` and `ceilMode`**, which the owner may change.
4. **A parameter is read at its own key, and a layer of one's own declares `static pytorchLayout`**, its values copied as they are or with axes of size 1 dropped; anything more belongs to the library's table.
5. **GPT-2's `Conv1D` by an option (`conv1d`), not by shapes**, which cannot tell a square matrix's layout; its attention by its keys' names.
6. **`form: "pytorch"` on every optimizer**, giving the rule and the defaults of torch.optim's class of the same name, rather than an option per difference.
7. **Loss scaling as an option of the optimizer (`lossScale`), on by default where layers train in float16**, with `GradScaler`'s settings. A skipped step changes no weight and no optimizer state, but does update batch normalization's averages and the metrics, and the model's count of steps counts every step. This is rather than Keras 3's wrapper optimizer, or loss scaling off by default as in PyTorch.
8. **No op gives two values.** `topK` and `sort` are composite ops of `argTopK` and `argSort` with `takeAlong`, whose gradient is `addAlong`, and the compiler merges the equal work where a model takes both values and indices. Ops of two outputs would change the interpreter, the kernels and placement.
9. **`argMax`'s order for every sort**: NaN above every number, −0 and +0 equal, ties by position. This is deterministic on every backend, and is PyTorch's `stable=True`.
10. **`indexMax`'s empty rows hold the dtype's lowest value**, as `reduceMax` of nothing does (PyTorch Geometric gives 0); NaN and ties follow `reduceMax`, and its gradient `reduceMaxGrad`.
11. **`einsum` is a composite op**, its decomposition the ONNX import's lowering.
12. **Encoder–decoders by `generation: { input }`**: the other inputs are held, what depends on them alone runs once per sequence and is held as states, and cross-attention holds its projections.
13. **StochasticDepth's draws are the library's own**, compared with PyTorch at rate 0, as Dropout's are.

## Open questions

1. **Beam search**: a `Decoder.reorder(rows)` that moves each state's rows (a beam's choice), and `generate({ beams })` on it, as transformers' `num_beams`, its top k of beams × tokens on the device. In this plan after step 13, or a plan of its own?
2. **ViT's positions at another size**: should the import interpolate them (bicubic, as transformers does), or the port's script, as the zoo's does?
3. **Resize's PyTorch modes as options** (`F.interpolate`'s "nearest", which picks other pixels than ours; its bicubic's −0.75; `align_corners`), and PixelShuffle's order of channels: the zoo met none of them, but super-resolution and diffusion ports would.
4. **A published encoder–decoder in the zoo**: BART-base, whose tokenizer is GPT-2's byte-pair (to be checked), writing beside transformers' `generate()`. Marian and T5 wait for SentencePiece.
5. **Loss scaling in rounds** (a scale per replica, averaged with the weights?), and one scale for all phases (PyTorch's recipe for several optimizers uses one `GradScaler`).
6. **A mixture-of-experts layer in the library** (routing, capacity, the load-balancing loss), or the ops alone, as this plan has it?
7. **`generate()`'s top k on the device**: read back the k best scores and their tokens in place of the vocabulary's whole row. The tokens would be the same; the gain is measured by `tests/bench/inference/generation.mjs`.
8. **ScatterElements' other reductions on import** ("max", "min", "mul", and the assignment of "none"): ops of their own, or refused as now?
