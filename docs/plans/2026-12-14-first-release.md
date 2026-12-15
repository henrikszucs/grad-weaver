# Plan: What the first release needs (generative models, larger networks, pretrained language models)

**Status:** in progress: the owner said to start on 2026-12-14, step by step; the [decisions](#decisions) stand as proposed until changed. Done: steps 1 to 10 (2026-12-14; steps 7 to 10 beside the others, by agents), and [the limits they found, lifted](#the-limits-lifted-after-the-steps) (2026-12-14: `create()` without losses, the two `"webgpu"` kernels, `"wasm"` beyond 4 GiB, phases and averages on several resources, a shared BatchNormalization that trains). Next: step 11, the release, whose tag, news post and `npm publish` are the owner's to start.
**Date:** 2026-12-14
**Related:** [core architecture](2026-11-27-core-architecture.md) (its open questions 2, eager mode, and 3, dynamic shapes, which this plan leaves open); [the training essentials plan](done/2026-12-10-training-essentials.md) (`fit()`'s helpers, importing weights, generation, which this builds on); [the model formats plan](done/2026-12-12-model-formats.md) (ONNX and PyTorch files, which steps 6, 9 and 10 read); [the ops and layers plan](done/2026-12-07-ops-and-layers.md) (the catalog).

## Goal

The first public release should train and run more than 90% of the feed-forward networks a user is likely to bring, and show it with an example of each family:

| Family | Example that proves it | State today |
|---|---|---|
| Dense networks | `examples/classification/`, `examples/regression/` | Ready |
| Convolutional networks | `examples/image/mnist/`, `cifar10/` (with `resnet.mjs`, step 2) | Ready; ResNet-50 measured (step 2) |
| Recurrent networks | `examples/nlp/shakespeare/lstm.mjs` | Ready; unrolled at graph build, so an LSTM past about 550 steps gets the `many-ops` warning |
| Small language models | `examples/nlp/shakespeare/`, `examples/nlp/gpt2/` | Ready: GPT-2 small runs with its published weights and writes PyTorch's tokens (step 9). Found there: a `"wasm"` training step at context 1,024 does not fit 4 GiB, and `scatterAdd` takes 27% of a `"webgpu"` step |
| VAE | `examples/image/vae/` | Ready (step 1) |
| Diffusion, trained here | `examples/image/diffusion/` | Ready (step 5) |
| GANs, ESRGAN | `examples/image/gan/`, `examples/image/super-resolution/` | Ready (step 6), on one resource; ESRGAN at its own size (23 blocks, four times) is not measured |
| Stable Diffusion, pretrained | `examples/image/stable-diffusion/` | Ready on `"webgpu"` (step 10): a picture in 24 s, ONNX Runtime's for the same seed. Not on `"wasm"`: the U-Net's weights do not fit 4 GiB |

"Should work" is a reading of the declarations, not a measurement: the first steps exist to replace it with one.

## What exists

Checked in the declarations (`src/types/`) and the sources on 2026-12-14:

- **Training:** `fit()` with callbacks, early stopping, `reduceOnPlateau`, gradient accumulation, `clipNorm` and `clipValue`, schedules with a warmup, several losses with `lossWeights`, sample and class weights. Ten optimizers. `Layer.addLoss()` for a term a layer adds.
- **Layers:** convolutions in 1-D to 3-D (transposed, depthwise, separable), pooling, `Resize`, `DepthToSpace` (pixel shuffle), padding (`pad` with "reflect", "replicate", "circular"); batch, layer, group (so instance) and RMS normalization; `MultiHeadAttention` (causal, cross, masks), `GroupQueryAttention`; `Embedding`, `PositionEmbedding`; the recurrent layers. Activations include "gelu", "geluExact", "silu" and "mish".
- **Generation:** `generate()` with `temperature`, `topK`, `topP`, and the decoding pass with cached keys and values.
- **Files:** import and export of ONNX, Keras, TensorFlow.js, PyTorch's files and safetensors; ONNX's external data past 2 GB.

What is missing, each confirmed by a search that found nothing:

1. **Training two networks in turn.** `Model` has `fit`, `evaluate`, `predict` and no single step; there is no access to gradients; `src/model/build/layers.js` refuses a layer that is "already part of another model". A GAN cannot be written.
2. **An average of the weights (EMA)**, which diffusion models and most GANs are evaluated with.
3. **Tokenizers:** no byte-pair or WordPiece encoding anywhere in `src/`.
4. **Rotary positions** (Llama-style models) and **tied weights** (GPT-2's output layer is its embedding table).
5. **Size:** the largest models in `tests/bench/` are `cifar10-cnn` and the Shakespeare Transformer of width 64. Memory, compile time and step time of a model of 25 to 900 million parameters are unknown.
6. **Release mechanics:** not published to npm, no git tag; CI runs by hand, and its Vulkan, Bun and Deno parts (added 2026-12-08) have never run.

## Design

### Training phases: several steps in one model

A GAN is two networks with opposed losses, each updated by its own optimizer while the other stands still. Two ways to offer it:

- **(a) Phases of one model** (proposed). The model's graph already holds the training pass, the inference pass and the optimizer's update. A model with `phases` holds one training step per phase: its own losses, its own optimizer, and the layers it trains. `fit()` runs the phases in turn on each batch.
- **(b) Layers shared between models, and `model.trainStep(batch)`.** Closer to how PyTorch users write a GAN, but variables would live in two graphs, which saving, replicas, precision plans and the "one model per layer" rule all assume they do not.

(a) keeps one graph, one file and one compile per resource, so saving, checkpoints, distribution and export need no second concept. A sketch, whose exact shape is step 3's first task:

```js
const model = await gw.model.create({
    "inputs": [lowRes, highRes],
    "outputs": [generated],
    "phases": [
        {
            "name": "discriminator",
            "trains": name => name.startsWith("discriminator/"),
            "objectives": [discriminatorLoss],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 1e-4 })
        },
        {
            "name": "generator",
            "trains": name => name.startsWith("generator/"),
            "objectives": [contentLoss, perceptualLoss, adversarialLoss],
            "objectiveWeights": [0.01, 1, 0.005],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 1e-4 }),
            "every": 1
        }
    ]
});
```

- **Objectives** are values of the graph, one per sample: the output of a layer that calculates a loss from other layers' outputs (a custom layer, written with the op builder as every loss is). A relativistic loss needs the discriminator's scores of the real and the generated batch together, which a `losses` entry (one output against one target) cannot express.
- **`trains`** picks the variables a phase updates; the gradient is taken for those only. Every other variable is constant in that phase, including the running averages of a BatchNormalization the phase does not train.
- **The discriminator on two inputs** is `discriminator.share()`. A shared BatchNormalization that trains is refused today, and ESRGAN's discriminator has them: step 3 decides between joining the real and generated batches along the batch dimension (one call, the statistics of both) and allowing a shared one whose averages one of its nodes updates.
- `losses`, `optimizer` and `phases` exclude each other at `create()`. Logs give each phase's objectives by name. A checkpoint holds each phase's optimizer state.
- The phases are steps of the same graph, so the rule holds as it is: compiled and interpreted agree bit for bit on the CPU.

### An average of the weights

An optimizer option, as Keras's `use_ema`: `"ema": { "decay": 0.999 }`. The averages are variables of the optimizer's update (not trained, saved in a checkpoint). `evaluate()`, `predict()`, `generate()` and `export()` take `"weights": "average"`; the default stays the trained weights, so nothing changes for a model without the option.

### Tokenizers

`gw.data.tokenizers`, plain JavaScript without dependencies, reading the files models ship with:

- `BytePair`: GPT-2's (`vocab.json` and `merges.txt`, bytes as its 256 symbols) and CLIP's (lowercased, `</w>` at word ends, the start and end tokens, padding to 77), and Hugging Face's `tokenizer.json` where it describes one of these.
- `WordPiece`: BERT's `vocab.txt`.
- `encode(text)` to an Int32Array, `decode(ids)` to text; a stream's partial characters are held until whole, for `generate()`'s `onToken`.

Each is tested against the ids the original tokenizer gives for a fixed set of texts (`tests/reference/`, where a Python with `tokenizers` is found, and a stored copy of the ids in `tests/unit/` otherwise).

### Rotary positions and tied weights

- **Rotary positions:** `rotary: true` on `MultiHeadAttention` and `GroupQueryAttention` rotates queries and keys by their positions before the `attention` op, so the op and its kernels do not change. The decoding pass rotates by the position of the step it is at.
- **Tied weights:** a layer whose kernel is another layer's table, transposed. Proposed: `new gw.layers.Dense({ "units": vocabulary, "tiedTo": embedding, "useBias": false })`; the variable is saved once, and the PyTorch layout reads `lm_head.weight` or the embedding's key for it.

### Proof at size

A new benchmark, `tests/bench/large.mjs` (the existing ones stay as they are), which builds and measures without datasets:

| Model | Parameters | What it stresses |
|---|---:|---|
| ResNet-50, 224 × 224 | 26 M | depth, BatchNormalization, residuals |
| GPT-2 small, context 1024 | 124 M | attention's memory, a large embedding, `scatterAdd` on WebGPU |
| U-Net of Stable Diffusion 1.5, 64 × 64 latents | 860 M | size, GroupNormalization, cross-attention, float16 storage |

For each, on `"wasm"` and `"webgpu"`: time to build, to compile, per training step (the first two) and per prediction; the planned peak memory against what the device reports; beside PyTorch and ONNX Runtime where `.venvs/` has them. What it finds decides the work: a limit hit (WebGPU's `maxBufferSize`, compile time that grows faster than the graph) becomes a step of this plan before the release; a slowness becomes a line in the release notes and a later plan.

## Steps

Each step ends with its tests, the documents the change touches ([AGENTS.md](../../AGENTS.md#what-to-update-together): declarations, README, `docs/architecture/api.md`, the website's pages, `npm run features`), and a rebuilt `dist/`.

1. **A VAE** (`examples/image/vae/`, MNIST): a sampling layer with `randomNormal`, the KL term through `addLoss`. Expected to need no change to the library; whatever it does need is fixed here, with its test.
   - **Done (2026-12-14), without a change to the library.** A custom layer of two inputs draws the code with `context.randomNormal()` and adds the divergence with `context.addLoss()`; the decoder alone is a second model of new layers with the same names, filled by `getWeights({ names })` and `setWeights()`. 15 epochs of the 60,000 images in 37 s on `"webgpu"` (reconstruction loss 0.188 on test images), 6 epochs of 20,000 in 27 s on `"wasm"`.
   - **Found:** the decoder-only model predicts and never trains, but `create()` requires `losses` and an `optimizer` (the model formats plan's decision 15: "`create()` unchanged"), so the example makes up both. [Open question 5](#open-questions).
   - **Found:** `addLoss()` terms are not reported: `fit()` logs the reconstruction loss alone, so the divergence cannot be watched. Left as it is, and said in the example.
2. **A ResNet** (`examples/image/resnet/`, ResNet-20 on CIFAR-10), and `tests/bench/large.mjs` with ResNet-50. The first measurement at size.
   - **Done (2026-12-14), without a change to the library.** The example is `examples/image/cifar10/resnet.mjs`, beside `main.mjs` as the examples' rules place a second network for a task: ResNet-20 (73 layers, 274,042 weights), SGD with Nesterov momentum, `schedules.CosineDecay` with a warm-up, L2 on the kernels, augmentation in the dataset's loader. 86.6% of the test images after 12 epochs, 81 s on `"webgpu"`.
   - **Measured** (`tests/bench/large.mjs`, `large_reference.py`; RTX 3090, i7-12700KF, 8 threads): ResNet-50 trains and predicts on both backends. `"webgpu"`, batch 16: 108.5 ms a step against PyTorch's 37.1 on CUDA (2.9 times), 21.6 ms a prediction against 12.2 (1.8 times); the first step compiles for 7.7 s; planned peak 3.5 GB, 4.5 GB held. `"wasm"`, batch 2: 967 ms a step against PyTorch's 239 (4 times), 265 ms a prediction against 56.6 (4.7 times). No limit hit: slowness for a later plan, by this plan's rule. [tests/bench/README.md](../../tests/bench/README.md) has the table.
3. **Training phases:** the design above settled (objectives, the shared BatchNormalization), then `phases` in `create()`, `fit()` and the logs, checkpoints, the model file (`MODEL_FORMAT` raised), replicas. Tests: a two-phase model against the same two updates done by hand in the interpreter, bit for bit.
   - **Done (2026-12-14)** as designed above, with these choices: `trains` is a function of a variable's name; an objective is a layer output, one float per sample or more (their mean); a variable belongs to one phase at most; there is no `every` ([open question 2](#open-questions) stays open). `src/model/build/phases.js` holds it; [model.md](../architecture/model.md) (**Phases**) says how it is built. The model file is format 3 where it holds phases, with `optimizers` in the header; checkpoints, `import()`, `compile.precision` and `gw.precision.apply()` work.
   - **Tested** (`tests/unit/model/phases.test.js`): two phases that share nothing train as two separate models do, bit for bit (weights, logs, `evaluate()`); a phase whose objective passes through another's variables leaves them as they were; each phase's step agrees with the interpreter bit for bit; a checkpoint resumes bit for bit; `"wasm"` gives `"js"`'s numbers and `"webgpu"` agrees within float32 (tried by hand).
   - **Not in this step, refused by name:** more than one resource, a `"remote"` one, `distribution` (so no replicas, as the step's list had them: the split training step is a piece of its own), `metrics`, `sampleWeights`, `generation`, gradient accumulation. Sections and precision plans were expected to refuse at first; precision plans work.
   - **Changed with it:** a dataset's loader may return `{ x }` without `y` (a model with phases has no targets). The shared BatchNormalization ([open question 1](#open-questions)) is not decided: a discriminator applied to real and made samples with `share()` cannot hold a BatchNormalization that trains, so step 6's first GAN uses none there.
4. **The average of the weights**, in the optimizers and the passes that read weights.
   - **Done (2026-12-14).** `ema: { decay }` on every optimizer; `{ weights: "average" }` on `predict()`, `evaluate()` and `getWeights()`; `export()` takes `{ average: true }` (its `weights` option was taken, by the PyTorch export's file kind). `generate()` does not read averages yet.
   - **How:** the averages are optimizer state, updated in the training step after the optimizer's update; the first update makes each the weight, so a model that got its weights from a file or `setWeights()` averages from those. Reading builds no pass: a view of the variable store gives each weight's average under the weight's name ([model.md](../architecture/model.md), **Averages**). One more copy of the trained weights in memory.
   - **Tested** (`tests/unit/model/weight-averages.test.js`): the averages against the formula in float32, bit for bit, on `"js"`; training unchanged by them; a model given the averages as its weights predicts and evaluates the same; a checkpoint resumes them bit for bit; the step agrees with the interpreter in float16, float32 and float64; phases and accumulated gradients. By hand: the same numbers on `"wasm"`, and within float32 on `"webgpu"`.
   - **Not in this step:** reading the averages on several resources or in sections (refused by name: the optimizer's state is the primary's).
5. **Diffusion** (`examples/image/diffusion/`, a small U-Net on MNIST): timestep embeddings from `sin` and `cos`, noise added in the graph, the average of step 4, a sampler whose arithmetic is JavaScript on values read back. The example reports what the read-back per sampling step costs: the number that decides whether eager ops (the core plan's open question 2) come next.
   - **Done (2026-12-14), without a change to the library.** A U-Net of residual blocks with `GroupNormalization` and "silu" (377,761 weights), the time (continuous, a cosine schedule) as sines and cosines through a custom layer and added to each block's channels by another, `Resize` and `Concatenate` on the way up, Adam with `ema: { decay: 0.995 }`, DDIM sampling in 40 steps. 12 epochs of MNIST in 127 s on `"webgpu"` (loss 0.046); most of the eight pictures it draws are digits, and visibly cleaner with the averaged weights than with the last ones.
   - **Changed from the step's text:** the noise is mixed in by the dataset's loader, not in the graph: the model then takes the noisy image and the time and gives the noise, with an ordinary loss, and the same model samples.
   - **Measured, for eager ops** (the core plan's open question 2): a sampling step of 8 pictures takes 9.3 ms on `"webgpu"`, the prediction and its 6,272 values read back together (40 steps: 0.4 s); the sampler's arithmetic in JavaScript was not timed apart from it. At this size nothing asks for eager ops; step 10's latents (4 × 64 × 64 per picture, 16,384 values) are the next measurement.
6. **GANs:** a small one first (`examples/image/gan/`, MNIST), then super-resolution after ESRGAN (`examples/image/super-resolution/`): residual-in-residual dense blocks, `DepthToSpace`, a relativistic loss, a perceptual loss on a frozen VGG whose weights come from a PyTorch file. Open until tried: whether `importWeights()` can fill only the VGG part of a larger model.
   - **First part done (2026-12-14), without a change to the library:** `examples/image/gan/`, a generator of transposed convolutions with BatchNormalization and a discriminator without it (its layers shared by the real and the drawn image), as two phases with Adam (0.0002, beta1 0.5), the generator with `ema`. 8 epochs of MNIST in 45 s on `"webgpu"`; many of the pictures it draws are digits. `predict()` asks for every model input, so drawing feeds zeros in the place of the real images.
   - **Second part done (2026-12-14), without a change to the library:** `examples/image/super-resolution/`, CIFAR-10's photos from 16 × 16 to 32 × 32: 3 residual-in-residual dense blocks with residual scaling, `DepthToSpace`, a relativistic average discriminator (its objectives take a mean over the batch), the pixels' distance, and with `--vgg` the distance of VGG19's features. 4 epochs of 20,000 photos in about a minute on `"webgpu"`: 25.7 dB against 23.7 dB for plain enlarging; with the perceptual loss 25.3 dB and the real photos' sharpness.
   - **Answered:** `importWeights()` fills only the VGG part of the larger model: `layout: "pytorch"`, `strict: false` and `names` (layer name to `features.<n>`), from torchvision's 575 MB file read as a stream; a stand-in of three convolutions gave PyTorch's outputs within float32.
   - **Found:** ESRGAN's objective weights (pixels 0.01, discriminator 0.005, perceptual 1) assume a generator trained on the pixels first; from nothing, the discriminator wins at once and the result is worse than plain enlarging (22.4 dB). The example weighs the pixels 1 and the perceptual loss 0.05. Two training stages in one model (the pixels alone, then all three) would need objective weights that change during training, or a model's layers moved into another: not there.
   - **Not as ESRGAN:** no batch normalization in the discriminator ([open question 1](#open-questions) stays open), twice the size, VGG's third group.
7. **Tokenizers.**
   - **Done (2026-12-14).** `gw.data.tokenizers.BytePair` (GPT-2's and CLIP's, from `vocab.json` and `merges.txt` or a `tokenizer.json`) and `WordPiece` (BERT's, from `vocab.txt` or a `tokenizer.json`): `encode()` to an Int32Array, `decode()`, and `decoder()`, whose `push(token)` is what `onToken` writes. Special tokens written in a text are found only with `parseSpecial`.
   - **Tested** against Python's `tokenizers` 0.23.3 on the three real vocabularies: the same ids for 32 fixed texts and 4,000 made-up ones (`tests/reference/tokenizers.test.js`); the fixed texts' ids are stored with the excerpt of each vocabulary they need, so the unit tests pin them without a download. Tiny Shakespeare is 338,025 GPT-2 tokens, as nanoGPT counts them, in 0.1 s.
   - **Found:** the ids follow Hugging Face's `tokenizers`, not the first implementations, where the two differ: whitespace is Unicode's White_Space, lowercasing is done character by character (a final capital sigma becomes "σ"), BERT's cleaning keeps unassigned characters, and CLIP's text is not repaired with ftfy. For characters newer than that library's Unicode tables (Unicode 10 and later, in places) the JavaScript engine's tables decide, and ids can differ.
   - **Left out:** pairs of texts for BERT (`[SEP]` between, segment ids), SentencePiece (open question 3), and the vocabularies themselves, which the caller reads: the examples of steps 9 and 10 download them (`datasets/`: `gpt2-tokenizer`, `clip-tokenizer`, `bert-tokenizer`).
8. **Rotary positions and tied weights.**
   - **Done (2026-12-14).** `rotary` on `MultiHeadAttention` and `GroupQueryAttention`: true, or `{ base }` for a base other than 10000; off by default. Each head's queries and keys are rotated before the `attention` op, which did not change, with existing ops (two `slice`s, a `concat`, two products and a sum against constants of cosines and sines; `src/layers/attention/rotary.js`). The pairs are Hugging Face's Llama's (`rotate_half`): feature i of a head's first half with feature i of its second, turned at position p by p · base^(−2i / keyDim), so its weights fit. Queries turn by their steps and keys by their own positions, also those of another sequence. The decoding pass turns the step's query and key by `context.position`, and its cache holds rotated keys, as the prompt's pass prefills it. An odd `keyDim` (or `headDim`) is refused by name.
   - **Done (2026-12-14).** `tiedTo` on `Dense` ([decision 5](#decisions)): an `Embedding` of the same model, whose table, transposed, is the kernel (`matmul` of a `transpose`, one `matmulTransposed` after the rewrite). The Dense declares no kernel: the table is the Embedding's variable, so it is trained by the sum of both uses' gradients, saved and counted once, and frozen by the Embedding's `trainable` (the Dense's freezes its bias alone). The model builds the Embedding first wherever the graph reaches it (`orderLayers()`). PyTorch's layout reads the table at the Embedding's key, or at the Dense's `weight` where the file has that alone, and passes over the Dense's key where both are there.
   - **Tested** (`tests/unit/layers/layers-rotary.test.js`, `layers-tied.test.js`): the rotation and both layers against the formula in doubles (self-attention, another sequence, a base, float64, float16, a packed float); its gradient, the rotation back; a decoding step against the whole sequence, and both models' decoding passes against `predict()` at every position (`tests/unit/model/generation.test.js`, also saved and in sections); training steps and predictions against the interpreter, bit for bit; the table's update against the two gradients of a model with a kernel of its own; `trainable` of either layer; a saved model predicting the same and training on, bit for bit; `setWeights()`, a precision plan for the table; a tied model in sections on two resources, bit for bit; PyTorch's layout with either key or both. Where PyTorch is found (`tests/reference/pytorch.test.js`): the rotation against Llama's lines in PyTorch, and the PyTorch export of a model with both, run there against `predict()`. On `"webgpu"`, the model with both predicts, decodes and trains as on the CPU.
   - **Found:** a tied Dense with a bias becomes a `dense` op that reads a transposed copy of the table, made at every step: the `dense` rewrite takes the product before `matmul-transposed` does. Left, since a tied output layer has no bias (GPT-2's has none).
   - **Left out:** `rotary` on `Attention` and `AdditiveAttention`; a context that slides (rotary positions would allow it: the decoding pass still starts again from the last half of a full context); `tiedTo` for a Dense inside `TimeDistributed` in PyTorch's layout, and for tables other than an Embedding's. The Keras and TensorFlow.js exports, which write layers, refuse both options by name; the ONNX export writes their ops (read back by the ONNX import, not run in ONNX Runtime).
9. **GPT-2 small, pretrained** (`examples/nlp/gpt2/`): built in code, weights from its safetensors file, text in and out through step 7's tokenizer, the same tokens as PyTorch for a fixed seed and prompt; added to `tests/bench/large.mjs`.
   - **Done (2026-12-14).** `examples/nlp/gpt2/`: the network from the layers there are (`model.mjs`: Embedding, PositionEmbedding, twelve blocks of MultiHeadAttention and Dense with LayerNormalization at an epsilon of 1e-5, "gelu", the scores from a Dense `tiedTo` the Embedding), created with `generation: true`; the weights of `openai-community/gpt2` (`model.safetensors`, 548 MB, MIT) from `datasets/` as the entry `gpt2`, which is `onRequest`: checked by its hash as the datasets are, left out of "all the datasets" and of CI. `main.mjs` shows the tokenizer, the likeliest next tokens from `predict()`, and `generate()` at temperature 0 and drawn with `topK`, streamed through the tokenizer's decoder. The context is 1,024 on a GPU and 256 on the CPU.
   - **The weights:** `importWeights()` with `layout: "pytorch"`, `names` and `strict: false` takes the tokens' table and the 25 LayerNorms. The rest is not in a layout it knows: GPT-2's `Conv1D` holds a matrix as [inputs, outputs] (Dense's layout, where `"pytorch"` expects a Linear's and refuses the shape), `c_attn` is the query, key and value projections in one matrix, and the positions' table is cut to the context. Those are read with `readSafetensors()` a block at a time and set with `setWeights()`. A layer's own name must not be a key prefix of the file where its shape differs, since a shape that does not fit is an error also without `strict`: the layers have names of their own.
   - **Against PyTorch** (`tests/reference/gpt2.test.js`, which runs the example's `model.mjs` on the sources beside the network written out in PyTorch on the same file; skipped without the weights): the scores of the next token after three texts differ by 5.3e-5 at most on the CPU (2.0e-4 on `"webgpu"` at a context of 1,024, by hand), the 20 tokens written after each at temperature 0 are the same, and the decoding pass writes what `predict()` scores best on the growing text. The PyTorch code was itself checked once against `transformers` 5.27 (the same 20 tokens).
   - **Measured** (RTX 3090, i7-12700KF; [tests/bench/README.md](../../tests/bench/README.md) has the table): a token takes 8 ms on `"webgpu"` at a context of 1,024 (the example, with printing and drawing: 13 to 19 ms), and on `"wasm"` 145 ms at 256 (1 thread; 90 ms on 8) and 330 ms at 1,024. The example runs in 5 s on the GPU and 33 s on the CPU. `tests/bench/large.mjs --networks gpt2` (random weights, a context of 1,024, AdamW): on `"webgpu"`, batch 4, 620 ms a step against PyTorch's 195 on CUDA (3.2 times), the first step 9.6 s, planned peak 8.1 GB, 10.5 GB held; a prediction 399 ms against 60 (it reads 823 MB of scores back). On the CPU, batch 1: `"wasm"` predicts in 4.7 s against PyTorch's 0.69 (6.9 times) and cannot train; `"js"` trains at 39.8 s a step against 2.5. With the real weights, by hand: 100 steps of AdamW on Tiny Shakespeare (batch 8, a context of 128, 19 s on `"webgpu"`) bring the loss on later scenes from 4.58 to 3.74.
   - **Found, limits:** `"wasm"` cannot train GPT-2 small at a context of 1,024: one 32-bit WebAssembly memory holds 4 GiB, and the step needs 3.5 GB beside 1.5 GB of weights and moments (`Resource "wasm_1" could not allocate 154389504 bytes.`). `"webgpu"` fails at a batch of 12 on 24 GB (`could not allocate 2470232064 bytes`, the scores in one buffer); a batch of 8 holds 18.5 GB.
   - **Found, slowness** (for a later plan, by this plan's rule): `scatterAdd` for the embedding's gradient is 27% of the GPU's time in a training step, as suspected (166 of 611 ms at batch 4). On `"wasm"` the decoding pass's attention runs as its parts, and its two products against the cache on a `"js"` kernel (no `"wasm"` kernel takes a batch of products with a transpose): 122 of a token's 189 ms at a context of 1,024; a token costs more the longer the context, also while it is nearly empty. The prompt runs as one pass over the whole context however short it is: 40 s on one thread at 1,024, which is why the example reads 256 tokens on the CPU.
   - **Fixed with it:** `"wasm"`'s variable store drew every variable's starting values and took its memory when the model was created; now when a variable is first read or set, as the other stores do (`src/core/runtime/variables/memory-store.js`; `tests/unit/core/variable-stores.test.js`). For this model: 5 s less to create, and 1 GB less held where AdamW never runs (613 MB instead of 1,545). The datasets' reader no longer copies a file it has read (`datasets/files.mjs`: 548 MB less at the peak).
   - **Left out:** fine-tuning in the example (measured by hand, above); a sliding context (`generate()` starts again from the last half of a full one); GPT-2's dropout, which matters only for training; a layout of `importWeights()` for GPT-2's `Conv1D` and joined projections (a transposed Linear and a split, which would make the hand-written part one call: not built, as one model's need). [Open question 5](#open-questions) stands: the example gives its model a loss and AdamW; since the fix above they cost no memory until the model trains, on any backend.
10. **Stable Diffusion 1.5, pretrained, inference only** (`examples/image/stable-diffusion/`): CLIP's text encoder, the U-Net and the VAE's decoder, from their ONNX files first (external data), since that path needs no key mapping; the picture compared with ONNX Runtime's for the same seed. The largest step, and the one most likely to find what steps 2 and 9 did not.
    - **Done (2026-12-14):** a sentence to a picture of 512 × 512 pixels on `"webgpu"`, in 24 s on an RTX 3090 (25 steps of DDIM, guidance 7.5). The three files of `onnx-community/stable-diffusion-v1-5-ONNX` (float32, opset 17) import with `gw.model.import()` as models that predict ([open question 5](#open-questions): an import without `losses` is one), the U-Net's 3.4 GB of external data from a `Blob`; the example takes their folder as its argument and downloads nothing. No limit of WebGPU was hit and float16 arithmetic was not needed: the largest weight is 118 MB, the largest value of a step 537 MB (1.07 GB at a batch of 2, which ran too).
    - **The importer gained** ([formats.md](../architecture/formats.md)): `InstanceNormalization` and `GroupNormalization` as one `normalize` over groups of channels in the layout a value is carried in, and PyTorch's GroupNorm (`Reshape`, `InstanceNormalization`, `Reshape` back) read as that without a transpose (the U-Net: 61 of them; 139 transposes are left, most of them attention's heads); the option `outputs`, which names the file's outputs a model gives, the nodes of the others not read; a shape with the batch compared with -1 folded (`Expand` as `torch.expand` writes it, CLIP's causal mask); a weight's values transposed row by row, which took the U-Net's import from 38 s to 10 s (4 s of them still the transposing). Tests: `tests/unit/model/onnx-import-normalize.test.js` (against the formulas), `tests/reference/onnx-import-diffusion.test.js` (a small denoiser of the U-Net's parts from both of PyTorch's exporters and a text encoder as CLIP's, against ONNX Runtime).
    - **Agreement with ONNX Runtime** (its CPU provider, fixed inputs; the largest absolute difference): the text encoder 1.2e-5 on `"webgpu"` and 1.0e-5 on `"wasm"` (values up to 33); the decoder 5.6e-5 and 3.9e-5 (values up to 1); the U-Net 5.9e-6 on `"webgpu"` at a batch of 2 and 3.6e-6 on `"js"` (values up to 4.1). The picture: the same sentence, seed, steps and arithmetic (NumPy around ONNX Runtime) give latents within 5.2e-4 after 25 steps and a picture that differs in 0.5% of its pixels by 1 of 255 (76 dB PSNR against its CPU provider, 79 dB against DirectML). Two runs here give the same file.
    - **Measured** (RTX 3090, i7-12700KF; other test runs and benchmarks shared the machine, the GPU idle at the start of each run): imports 0.9 s (text encoder), 10 s (U-Net), 0.6 s (decoder); the U-Net's first prediction 2.7 s, then 0.19 s at a batch of 1 and 0.71 s at a batch of 2, so the example makes a step's two predictions as two calls that overlap (0.37 s a step); the decoder 0.9 s with its shaders, 0.26 s after; the text encoder 10 ms. ONNX Runtime: 0.17 s a step (a batch of 2) on the same GPU through DirectML, 3.1 s on its CPU provider; the decoder 0.2 s and 3.5 s. Memory: `plan()` gives 1,321 ops and a planned peak of 2.2 GB beside the 3.4 GB of weights; the device holds 5.5 GB in the example's loop (5.7 GB after a prediction of one sample, 6.9 GB of two). The process holds 1 GB in the loop; while the U-Net is imported it peaks at 4 GB, none of it JavaScript's (array buffers at 0 after the import: the GPU runtime's own, given back by the first predictions).
    - **Found, for a later plan:** 46% of the U-Net's time on the GPU at a batch of 1, and 73% at 2, is `webgpu.softmax.rows` on the five tables of 8 × 4,096 × 4,096 scores per sample that attention over the latents makes (15.6 ms each for one sample, 99.9 ms for two; why it grows more than twice was not looked into: two samples are 65,536 rows, one past WebGPU's 65,535 workgroups in a dimension). The file writes attention as `MatMul`, `Softmax`, `MatMul`, which the import keeps as that: read as our `attention` op, the table would not be made. That, and ONNX Runtime's 2.2 times on the same GPU, are slowness, by this plan's rule.
    - **Found, the CPU:** the U-Net does not run on `"wasm"`: WebAssembly's memory ends at 4 GB, its weights are 3.4, and the first step fails (`OutOfMemoryError: Resource "wasm_1" could not allocate 536870912 bytes`, from `WebAssembly memory cannot grow beyond 4294967296 bytes`); float16 storage of the weights, or 64-bit memory, would be needed. The text encoder (0.5 s) and the decoder (43 s, against ONNX Runtime's 3.5 s) run there on 8 threads. On `"js"` the U-Net runs, 4 to 6 minutes a prediction on its one thread.
    - **Found, the import:** CLIP's pooled output (`Gather` of rows `argmax + Range(batch) · 77` from the states flattened over the batch) is not read: `gather` takes no rows of a value merged with the batch, and nothing gives a `Range` over the batch. Stable Diffusion does not use it; `outputs` leaves it out.
    - **Not in this step:** the U-Net in `tests/bench/large.mjs` (its numbers are here); the VAE's encoder (pictures as input), other schedulers, a negative prompt; a GPU with less memory than 24 GB (untried: about 6 GB are held); browsers (a 3.4 GB file there, and WebGPU's limits in them, untried).
11. **The release:** CI run in full once (its Vulkan, Bun and Deno parts for the first time); the website's first news post; the tag `v0.1.0`; `npm publish` (the owner's). One run of the browser tests on macOS and Safari if a machine is at hand; otherwise the README keeps saying they are untested.
    - **Open (2026-12-14).** Run locally on the tree of step 10, in place of CI: `npm run test:all` (5,057 pass, 45 skipped; 2 fail, the timing tests of `rounds.test.js` and `balanced.test.js`, which compare one machine's speed with two and pass alone, three runs of three), `npm run test:wasm` (on the tree of step 9: 1,767 pass), lint, the declarations, the examples against them, and the 25 examples CI runs. CI itself was not started: this machine has no GitHub CLI, so it is the owner's to start (Actions tab), with its Vulkan, Bun and Deno parts still to run for the first time. The tag, the first news post and `npm publish` wait for the owner. macOS and Safari stay untested, as the README says.

Steps 1 and 2 need nothing else and can start at once. 3 precedes 6; 4 precedes 5; 7 precedes 9 and 10; 8 precedes 9.

### What the steps found, for later plans

None of these held a step; each is named where it was found. Those marked **lifted** were fixed afterwards ([below](#the-limits-lifted-after-the-steps)); the list stays as the record of what was found.

- **Speed beside PyTorch:** a training step takes 2.9 times as long on `"webgpu"` and 4 times on `"wasm"` for ResNet-50 (step 2), 3.2 times on `"webgpu"` for GPT-2 small (step 9); Stable Diffusion's step takes 2.2 times ONNX Runtime's on DirectML (step 10).
- **`"webgpu"` kernels (lifted, but for the import's `attention`):** `scatterAdd` is 27% of GPT-2's training step (the embedding's gradient over 50,257 rows); `softmax.rows` is 46% of the U-Net's prediction at batch 1 and 73% at batch 2, where it grows 6.4 times for twice the data (not investigated; 65,536 rows is one past WebGPU's 65,535 workgroups in a dimension). An imported MatMul, Softmax, MatMul is not recognised as the `attention` op.
- **`"wasm"`'s 4 GiB (lifted):** GPT-2 at context 1,024 does not train there, and Stable Diffusion's U-Net does not load (3.44 GB of weights): 16-bit weight storage or 64-bit memory would be needed.
- **`"wasm"` decoding:** attention's products against the cache run a `"js"` kernel (no `"wasm"` kernel takes a batch of products with a transpose): 122 of 189 ms a token at context 1,024. A prompt's pass runs over the whole context however short the prompt is.
- **Phases** (lifted: several resources, metrics, the shared BatchNormalization; not `every` or changing objective weights) (step 3) run on one resource, without metrics, an `every`, or objective weights that change while training (ESRGAN's two stages, step 6); a discriminator shared by two paths cannot hold a BatchNormalization that trains ([open question 1](#open-questions)).
- **Averages** (lifted) (step 4) are read on one resource; `generate()` does not read them.
- **`create()` asks for losses and an optimizer** (lifted; `predict()`'s inputs not) of a model that only predicts ([open question 5](#open-questions)); `predict()` asks for every model input, also those its outputs do not depend on (steps 1 and 6).
- **Weights of other tools:** no layout of `importWeights()` reads GPT-2's `Conv1D` matrices and joined `c_attn` (the example rearranges them and calls `setWeights()`, step 9); CLIP's pooled output is not importable from ONNX (step 10).
- **Not measured:** ESRGAN at its own size; Stable Diffusion on a GPU of less than 24 GB (about 6 GB are held) and in a browser; a U-Net row in `tests/bench/large.mjs`.

### The limits lifted after the steps

The owner's, 2026-12-14: "allow `create()` without losses, and fix the limits found". Each is its own commit.

- **`create()` without losses** makes a model that only predicts ([open question 5](#open-questions), answered).
- **The two `"webgpu"` kernels.** `scatterAdd` took an invocation per result element that looked at every index (158 · 10^9 comparisons for GPT-2's table): `webgpu.scatterAdd.listed` links each row's indices in a first pass and adds along the list in a second, in the indices' order, bit for bit the direct kernel's; 163 ms to 0.6 ms for 4,096 rows into 50,257. `softmax.rows` slowed per row from about 32,768 rows on (not at 65,536, and not by the workgroups' limit: each invocation walked a row of its own, 16 KB from its neighbour's; what in the GPU or driver makes that grow was not found): `webgpu.softmax.shared` gives a row a workgroup whose invocations read neighbouring values; the U-Net's tables take 2.4 ms for one sample (15.8 before) and 5.0 for two (101), GPT-2's loss 4.6 ms (48). GPT-2's training step at batch 4: 612 ms to about 400 (`tests/bench/large-kernels.mjs`, [tests/bench/README.md](../../tests/bench/README.md)). Left: `indexAdd` has the direct kernel alone; the U-Net itself was not timed again; an imported MatMul, Softmax, MatMul is still not read as `attention`.
- **A shared BatchNormalization trains** ([open question 1](#open-questions), answered as PyTorch does for a module called twice): each path normalizes by its own batch, and the moving averages are updated once per path, in the order of the `connect()` calls, the second from the first's result. The model does it for any layer's state (`src/model/build/updates.js`). In a model with phases, the phase that trains the layer updates the averages, through the paths its objectives run through. Tried in the examples and not kept: the super-resolution example's discriminator with it gives 25.42 dB (25.70 without), and the GAN's discriminator gets stronger without better pictures.
- **Phases** run on several resources every way a model without them does (divided batches, rounds, sections, `"remote"`, `"auto"`), take `metrics` (ordinary ones, measuring a model output against a target: the loader gives `y` for the measured outputs alone; counted in the first phase's step) and accumulated gradients (the same `accumulationSteps` for every phase). The super-resolution example reports its PSNR so. Still refused by name: `sampleWeights`, `generation`, `microbatches` in sections. No `every`, and no objective weights that change ([open question 2](#open-questions) stays open).
- **Averages** are read on several resources, in rounds (exchanged with the weights), in sections and on a `"remote"` resource, and by `generate()` (`weights: "average"`).
- **`"wasm"`'s 4 GiB.** A device has a list of 32-bit WebAssembly memories: a region goes to the first with room, a new one is made when none has, and a WebAssembly kernel whose operands lie in several gets them copied into the one that holds most of their bytes for the call (`src/backend/wasm/memories.js`, `together.js`). Chosen over 64-bit memory, which every engine tried has (Node 26, Edge 159, Firefox 162, WebKit 27.2; 4 to 9% on loads and stores, nothing visible on products) but ends at 16 GiB in V8 and would double every kernel's text. Bit for bit one memory's results; nothing measurable below 4 GiB (ResNet-50: 806 to 842 ms a step before, 804 to 819 after). GPT-2 small at a context of 1,024 trains: 16.2 s a step on 8 threads (two memories, 2.9 GB copied a step, about a quarter of a second). Stable Diffusion's U-Net predicts: 26 to 30 s on 8 threads (128 s on one; first written here as 8 threads' time, by a mistake in the script's options), 4.7 GB held. 9 GiB of made-up weights predict (`tests/bench/wasm-memory.mjs`). Left: one value is 4,032 MiB at most, and one kernel's operands together 4 GiB; memories of a real 4 GiB ran in Node alone, the browsers with small ones. Fixed with it: a second threaded `"wasm"` resource made every variable copied at every run.
- **After those, on `"webgpu"` (2026-12-15).** `indexAdd` got `scatterAdd`'s lists (`webgpu.indexAdd.listed`: 37.1 ms to 0.9 ms for a pad's gradient of [4, 514, 512, 64]). The ONNX import reads a MatMul, Softmax, MatMul as the `attention` op where `fusesWell()` says it pays (in the import, not as a rewrite rule: the op needs the sequences before their transposes and scale, and has a gradient of its own): 5 of the U-Net's 32 attentions, 20 transposes and 10 products fewer. The U-Net's prediction: 107 ms at a batch of 1 and 194 ms at 2 (0.19 s and 0.71 s in step 10), planned peak 1.22 GB (2.2), the example's 25 steps 19.8 s (24); ONNX Runtime on DirectML (0.17 s a step, not measured again) is 1.1 times as fast, not 2.2. The largest kernels now are the convolutions (about 45%) and `attention.rows` (20%). The old `softmax.rows`'s slowdown follows the number of rows one dispatch walks at once, each a stream of memory of its own (flat to 16,384 rows, 4.5 times per element from 131,072; not the bytes, the workgroups or the invocations; the cause inside the GPU is not proven): `softmax.rows`, `logSoftmax.rows`, `argMax.rows`, `cumulativeSum.rows` and the generated reductions now walk such rows in bands of 16,384 (`tests/bench/long-rows.mjs`). Left: WebGL's `scatterAdd` and `indexAdd` have the direct kernels' growth; an imported attention with an added mask, or with heads merged into the batch, stays its parts.
- **Checked** on the tree with all of these: `npm run test:all` (5,108 pass, 45 skipped, 1 fails: `sections-benchmarks.test.js`'s timing, which passes alone) and `npm run test:wasm` (1,816 pass).
- **Fixed with them:** replicas in rounds evaluated and predicted with their starting weights after an import or `setWeights()`, until the first training step.

## Where the code goes

- Phases: `src/model/build/` (a file for the phases' steps beside `losses-metrics.js`), `src/model/fit.js`, `src/model/file/format.js`; declarations in `src/types/model.d.ts`.
- The average: `src/optimizers/` (a file of its own), `src/model/` where a pass picks its weights.
- Tokenizers: `src/data/tokenizers/` (`index.js`, a file per kind), in `gw.data`.
- Rotary positions: `src/layers/attention/`; tied weights: `src/layers/core.js`, `src/model/import/pytorch.js`.
- A new folder of `src/` gets its entry in `COVERS` (`tests/categories.js`).

## Risks

- **Phases reach far:** checkpoints, replicas, sections, precision plans and export all read "the" training step. Sections and precision plans may refuse a model with phases at first, by name, rather than delay the step.
- **Size finds a wall late.** If the U-Net does not fit or compile on WebGPU, step 10 slips; steps 1 to 9 do not depend on it, and the release can go without it ([decision 3](#decisions)).
- **Arithmetic in float16** is not done on WebGPU (storage is). At 860 M parameters the weights fit in 16 bits, but intermediate values are 32: the benchmark says whether that is enough.
- **Fixed shapes:** a super-resolution model has one input size. The example upscales by tiles; any size in one model is the core plan's open question 3.

## Not in this plan

- Dynamic shapes other than the batch, and eager ops: the core plan's open questions, measured by steps 5 and 6 and decided after.
- Spectral normalization, `einsum`, sorting and top-k ops, a model used as a layer.
- Layers that augment or preprocess (random flips and crops, rescaling): a dataset's loader does this in JavaScript today.
- Training Stable Diffusion, and LoRA.
- The native GPU backends ([their plan](2026-11-27-desktop-gpu-acceleration.md)).

## Decisions

Proposed, for the owner to confirm or change:

1. **GANs as phases of one model**, not as layers shared between models with a public training step.
2. **The average of the weights is an optimizer option**, and reading it is a choice per call (`"weights": "average"`), not the default.
3. **Stable Diffusion is in the plan but does not hold the release:** if step 10 is not done when steps 1 to 9 and 11 are, the release goes out and says so.
4. **Tokenizers live in `gw.data`**, not in a namespace or package of their own.
5. **Tied weights as a `Dense` option** (`tiedTo`), not a layer of its own.

## Open questions

1. A shared BatchNormalization that trains (step 3): join the batches, or let one node update the averages? **Answered (2026-12-14):** each path updates them in turn, as PyTorch does ([above](#the-limits-lifted-after-the-steps)).
2. Does a phase need `every` (the discriminator updated *n* times per generator update), or is one update each enough for the release?
3. Which tokenizer files beyond GPT-2's, CLIP's and BERT's: SentencePiece (Llama, T5) needs a protobuf model and a different algorithm; left out unless asked for.
4. Is macOS or Safari tested before the release, or named as untested in it?
5. **`create()` without losses** (from step 1): should `create()` make a model that only predicts when it is given no `losses` and no `optimizer`, as `import()` does since the model formats plan's decision 15? `buildModel()` already builds one (`predictsOnly`), so it is a change of `create()`'s checks, the declarations and one test that pins today's refusal. Steps 9 and 10 build networks in code that only predict, and would otherwise build a training step for them: until answered, examples make up a loss and an optimizer.
   - **Answered (the owner, 2026-12-14): yes.** `create()` without `losses` makes a model that only predicts, and then refuses `optimizer`, `metrics`, `lossWeights` and `sampleWeights` by name (a forgotten `losses` is the likelier reason for them); `losses: []` stays an error. The VAE's decoder and GPT-2 are created so (`tests/unit/model/predicting-models.test.js`).
