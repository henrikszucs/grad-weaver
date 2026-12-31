# Benchmarks

How fast GradWeaver trains, on its own and against PyTorch, TensorFlow and TensorFlow.js, how fast it predicts against those and ONNX Runtime, and what quantized files cost in accuracy. `npm test` does not run these: they take minutes, and their numbers depend on the machine.

They are in a folder per kind, with what several kinds use in `shared/` (the benchmarks' models, GradWeaver's side of them, the other frameworks' runners) and the baselines in `baselines/`. `catalog.js` lists every entry point with what it needs and about how long it runs, and `run.mjs` runs them (`npm run bench`):

```sh
npm run bench                                   # the training benchmark (training/train.mjs), as ever
npm run bench -- --list                         # the kinds and benchmarks, what each needs and takes
npm run bench -- large                          # every benchmark of a kind
npm run bench -- large-profile kernels/long-rows   # these, by name
npm run bench -- kernels --quick                # with the catalog's quick arguments: fewer runs and sizes
npm run bench -- large-profile -- gpt2 --backend cuda   # after a second --, arguments for each
```

A quick run checks that a change did not break or grossly slow a benchmark; its numbers are never a baseline. The runner builds `dist/` once first where a benchmark needs it, and passes over one whose datasets, Python or browsers are missing. Moving the benchmarks into these folders (2026-12-17, [the plan](../../docs/plans/done/2026-12-17-closing-the-gap.md)) changed no measurement.

### training/

How fast the benchmarks' models train, alone and beside PyTorch, TensorFlow and TensorFlow.js; optimizers; what distribution's options cost in accuracy.

| Script | What it measures |
| --- | --- |
| `training/train.mjs` (`npm run bench`) | GradWeaver's training speed on every backend this machine has (`"vulkan"` in Node 26.9 or later) |
| `training/compare.mjs` (`npm run bench:compare`) | the same models trained in GradWeaver (`"webgpu"`, `"vulkan"`, the CPU's), PyTorch, TensorFlow and TensorFlow.js |
| `training/optimizers.mjs` | the time of a training step of each benchmark with SGD (with momentum), RMSprop and Adagrad beside its own optimizer (Adam), on `"js"`, `"wasm"` and WebGPU |
| `training/rounds-accuracy.mjs` | the accuracy of each benchmark trained in rounds (`syncEvery`) on two resources beside one resource's, from the same starting weights |
| `training/gradient-accuracy.mjs` | the accuracy of each benchmark trained on two replicas whose gradients are rounded to a smaller dtype (`gradientDType`) beside one resource's, from the same starting weights (`accuracy.mjs` holds what the two share) |
| `training/custom-loop.mjs` | a training loop of one's own over a model (`ops.update()` in a Computation, `custom-loop-cases.mjs`): a training step of mnist-cnn, cifar10-cnn, shakespeare and ResNet-18 by `fit()` and by a loop that writes `fit()`'s step out, on every backend, beside a loop of PyTorch's own (`custom_loop_reference.py`); after a warm-up of 8 s on a GPU, the least of three rounds in turns |

### inference/

How fast they predict, beside PyTorch, ONNX Runtime, TensorFlow and TensorFlow.js; writing tokens; quantized files.

| Script | What it measures |
| --- | --- |
| `inference/inference.mjs` | the same models predicting in GradWeaver, PyTorch, ONNX Runtime, TensorFlow and TensorFlow.js (`inference_reference.py`, `inference-tfjs.mjs`), at batch sizes of 1 and the benchmark's |
| `inference/generation.mjs` | the time of writing a token with shakespeare's network at contexts of 64 and 256: by `predict()` on the whole context, and by a step of the decoding pass (`generation: true`); and a prompt of the whole context fed at once and token by token; on `"js"`, `"wasm"` and WebGPU |
| `inference/generate-tokens.mjs` | the time of a token and of a prompt of `generate()` with GPT-2's vocabulary of 50,257 (GPT-2 small's port at made-up weights, and a model of two blocks of width 64): with temperature 0, `topK` 50, every token drawn and 4 beams, beside a decoder's step with its scores read and the host's choice on a row; and on each resource apart from a model, a row's read, `argMax`, `topK`, `argSort`, a beam step's top of 4 rows, and a prompt's scores read whole or at its last step; on every backend |
| `inference/eager.mjs` | ops on tensors outside a model: eager ops and Computations on each backend, beside TensorFlow.js's and PyTorch's eager ops (`eager-cases.mjs`, `eager-tfjs.mjs`, `eager_reference.py`): a cached call, a new shape, ten element-wise ops as calls and as one Computation, Stable Diffusion's DDIM step |
| `inference/input-gradients.mjs` | a model in a Computation: ResNet-18's prediction by `predict()` and by `ops.predict()`, and with its images' gradient, at batches of 1 and 32 on every backend, beside PyTorch's `torch.autograd.grad` (`input-gradients-cases.mjs`, `input_gradients_reference.py`) |
| `inference/quantized.mjs` | the accuracy of models trained in float32 and of their files with int8 and int4 weights (`export({ quantize })`), and with `--finetune` of the same models fine-tuned through int8 and int4 plans, on the CPU |

### large/

ResNet-50 and GPT-2 small: steps, profiles by kind of work, single products and convolutions, PyTorch's side.

| Script | What it measures |
| --- | --- |
| `large/large-clock.mjs` | the large networks' training step by the clock as one `fit()` of 40 batches (the next loaded while one runs), and a prediction of a batch, its input and outputs on the device, on `"cuda"` and `"vulkan"` in bfloat16 (`--precision`), as the plans compare them with PyTorch's (`large_reference.py --precision bf16 --guide`); with `--kernels` a step's dispatches by kernel, how many under 5 µs, and their GPU time |
| `large/large-profile.mjs` | where the large networks' training step, evaluation and prediction spend their GPU time on `"vulkan"` or `"cuda"`: each dispatch timed by the device, summed by kind of work (products, convolutions, attention, normalization, reductions, the rest) with the TFLOPS or GB/s that the graph's work gives, and by kernel; `large_profile_reference.py` profiles PyTorch's the same way (`torch.profiler`, each kernel given to its aten op) |
| `large/large-products.mjs` | every product and convolution of the large networks' training steps one at a time, taken from the model's graph (of `--precision`'s dtype: `bfloat16` gives ours on the matrix units), on `"vulkan"` and `"cuda"` and in PyTorch (`large_products_reference.py`) in float32, TF32 and bfloat16, each repeated for about 40 ms of work so that the GPU keeps its clocks; the step's products and convolutions together |
| `large/large-products-clock.mjs` | the same cases, or a zoo network's (`unet`, `ddpm`, `convnext-tiny`, ...; `step-products.mjs`), timed by the clock with the GPU kept at its clocks: each case's runs back to back until their time stops falling, and the SM's clock read for each by nvidia-smi (`../shared/gpu-clocks.mjs`), since the short runs of `large-products.mjs`, timed by the device, left the RTX 3090 in P3 on 2026-12-26; beside PyTorch's (`large_products_reference.py`) |
| `large/int8-products.mjs` | what 8-bit integer products would give (step 1 of [8-bit products](../../docs/plans/done/2026-12-17-int8-products.md)): the products' template with int8 operands against itself with bfloat16 ones at GPT-2 small's shapes, on `"vulkan"` and `"cuda"`, and a pass that quantizes the input per row; it times the arithmetic and checks nothing |
| `large/matrix-products.mjs` | square products of n × n matrices (1,024 to 8,192) on `"vulkan"` and `"cuda"` in bfloat16, float16 and float32, with the kernel that ran each, beside `torch.matmul` in float32, TF32 and bfloat16 (`large_products_reference.py`), timed as `large-products.mjs` times them |

### kernels/

Single kernels and ops at given shapes, and where a step's time goes on WebGPU.

| Script | What it measures |
| --- | --- |
| `kernels/webgpu-profile.mjs` | where a prediction's (or training step's) time goes on WebGPU in Node: the GPU time of each dispatch, by `timestamp-query`, per step of the plan and per kernel; with `--backend vulkan`, the same on `"vulkan"` (its timestamps); with `--backend wasm` or `js`, each step's time on the CPU |
| `kernels/kernels.mjs` | the GPU time of single kernels, at the shapes of `cifar10-cnn` |
| `kernels/large-kernels.mjs` | the GPU time of single WebGPU kernels at the shapes of the large networks: `scatterAdd` into GPT-2 small's table of tokens, `softmax` over the scores of Stable Diffusion's largest attention for one sample and more, `logSoftmax` over GPT-2's scores, `indexAdd` as the gradient of a pad and of a roll |
| `kernels/long-rows.mjs` | the GPU time of the WebGPU kernels that take an invocation per row (softmax, argMax, cumulativeSum, the reductions, variance, normalize) at many long rows, whole and as parts of 16,384 rows in dispatches of their own |
| `kernels/vulkan-spans.mjs` | where a `"vulkan"` prediction's or training step's time goes between the host and the GPU: its time by the clock, the GPU's busy time from a timestamp at the start and the end of each command buffer (none between, as a step runs), the dispatches, barriers and submits, how long the device's `submit()` took to resolve, and the calls into Vulkan by function; with `--backends vulkan,cuda`, `"cuda"`'s clock and calls beside it |
| `kernels/vulkan-evaluation.mjs` | an evaluation's step beside a training step's on `"vulkan"` and `"cuda"`: a benchmark trains for an epoch and evaluates the same batches, alternated, and each step's time by the clock, with `vulkan-spans.mjs`'s GPU busy time, dispatches, barriers, submits and calls into Vulkan or CUDA |
| `kernels/vulkan-latency.mjs` | how late a `"vulkan"` submit's end is told: a submit that fills one word of host memory, and the µs until the word arrives, the timeline semaphore and a fence read their end, and `vkWaitSemaphores` returns; recorded each time or once, and a submit of no command buffer |
| `kernels/split-sums.mjs` | split sums in one pass (the last workgroup of a block of results adding up the others' sums, where the device has a fence of its scope) against two: the variance and the mean of each of ResNet-50's batch normalizations at batch 16, x of bfloat16, their passes dispatched back to back, by the clock, on `"vulkan"` and `"cuda"` |
| `kernels/cpu-attention.mjs` | the CPU time of attention and of attention with its gradient on `"js"` and `"wasm"`, at the shapes of `shakespeare` and others |
| `kernels/attention-dropout.mjs` | the time of attention with dropout and its gradient on `"js"` and `"wasm"` (and with `--backends webgpu`, the GPU's): as its parts, as the fused op, and without dropout, with the draws alone, at the shapes of `shakespeare` and others |
| `kernels/depthwise.mjs` | the time of depthwise convolutions, their input and kernel gradients, and the pointwise convolution after each, at the sizes of MobileNet's layers, on `"js"`, `"wasm"` and WebGPU |
| `kernels/conv3d.mjs` | the time of conv3d, its input and kernel gradients (composite: a conv2d per depth tap), the 2-D work alone, and a direct loop, at the sizes of video networks' layers, on `"js"`, `"wasm"` and WebGPU |
| `kernels/pooling.mjs` | the time of maxPool and avgPool (composite: windows of slices and reshapes, then a reduction), alone and with their gradients, and a direct loop of max pooling, at the sizes of pooling layers in 1-D to 3-D networks, on `"js"`, `"wasm"` and WebGPU |
| `kernels/resample.mjs` | the time of resizing a 1024 × 1024 image to half its size and to double with each filter, with and without antialiasing, alone and with its gradient, on `"js"`, `"wasm"` and WebGPU, and with `--browser` on WebGL and WebGPU in a browser |

### browser/

The same in Chromium, Firefox and WebKit, on WebGL, WebGPU and "wasm".

| Script | What it measures |
| --- | --- |
| `browser/browser.mjs` | GradWeaver's training speed in a browser: `"webgl2"`, `"webgl"` (also on bytes), `"webgpu"` and `"wasm"`, in headless Chromium or Edge through Playwright |
| `browser/browser-inference.mjs` | GradWeaver's prediction speed in browsers, as `inference.mjs` times it: `"webgpu"`, `"webgl2"`, `"webgl"` and `"wasm"` in Chromium (or Edge), Firefox and WebKit through Playwright |
| `browser/browser-profile.mjs` | where a training step's time goes on WebGL: the GPU time of each program a step draws, by timer queries |
| `browser/browser-kernels.mjs` | the GPU time of single kernels on WebGL, at the shapes of `mnist-cnn` and of `shakespeare`'s products |
| `browser/browser-large.mjs` | the networks of `large.mjs` (ResNet-50, GPT-2 small) in a browser, on `"webgl2"`, `"webgl"` and `"webgpu"`: build, first and later training step and prediction, planned peak, what the resource holds; a network that fails is reported with the stage and the error |
| `browser/browser-large-kernels.mjs` | single WebGL kernels at those networks' shapes, by the clock: GPT-2's embedding and its gradient (`gather`, `scatterAdd`), `indexAdd`, softmax and logSoftmax of long rows, `cumulativeSum` of long rows, the reductions and `argMax` of GPT-2's scores, a layer normalization |
| `browser/browser-wasm-memory.mjs` | those two in Chromium (or Edge), Firefox and WebKit through Playwright, from the sources, with memories of their real size: what each engine gives as one buffer, 5 GiB of weights in two memories, one weight of 4.4 GiB |

### memory/

"wasm" beyond one WebAssembly memory of 4 GiB.

| Script | What it measures |
| --- | --- |
| `memory/wasm-memory.mjs` | `"wasm"` beyond one WebAssembly memory (4 GiB): a made-up network of 5 GiB of weights predicts, its values in several memories, and what the copies between a device's memories cost a training step |
| `memory/wasm-value.mjs` | `"wasm"` with one value larger than a WebAssembly memory: a made-up network with a Dense kernel of 4.4 GiB predicts and trains a step, the kernels that touch the weight computed in JavaScript; beside `"js"`, whose results must be the same |

### distributed/

Training on two instances, beside PyTorch's distribution.

| Script | What it measures |
| --- | --- |
| `distributed/distributed.mjs` | training on two GradWeaver instances, over a test link of a set bandwidth and latency to a worker thread (`tests/helpers/links.js`) or between two computers over TCP: the other instance's resource alone, both with equal shares and with `distribution: "replicas"`, each beside the distribution plan's cost formula |
| `distributed/distributed-compare.mjs` | GradWeaver's distribution beside PyTorch's on two processes of one computer, one CPU thread each by default, joined over TCP on localhost (`distributed_reference.py`): one process; the batch divided, gradients exchanged at every step (PyTorch's DistributedDataParallel); rounds of averaged weights (PyTorch's local SGD); sections in parts (PyTorch's pipelining, GPipe) |


In a browser, against TensorFlow.js and ONNX Runtime Web: the website's demo "Speed against other libraries" (`#/demos/speed`, `docs/website/js/demos/speed.js`) times `mnist`, `cifar10`, `mnist-cnn` and `cifar10-cnn` training and predicting in the reader's browser, on each backend it has, with the same starting weights in each library (ONNX Runtime's as an ONNX file written in the page); it loads the other two from the jsDelivr CDN.

### zoo/

The model zoo's networks ([the plan](../../docs/plans/done/2026-12-20-model-zoo.md)): each the port that the zoo's test compares with PyTorch's own implementation (`tests/zoo/models/`), timed beside that implementation.

| Script | What it measures |
| --- | --- |
| `zoo/zoo.mjs` | each network (`networks.mjs`) by the clock on every backend here, timed by `timing.mjs`: a training step as one `fit()` of 20 batches whose next is loaded while one runs, the least of three, after 8 s of warm-up (past NVIDIA's Vulkan driver's stall); a prediction of a batch, its input on the device, each waited for. float32 everywhere and bfloat16 on the GPUs, beside PyTorch timed alike on the zoo's own torchvision models (`zoo_reference.py`: float32 without TF32, bfloat16 under autocast, cuDNN choosing its algorithms by trying them, the batch on the device): a GPU backend beside CUDA, a CPU one beside PyTorch's CPU with as many threads (8) |
| `zoo/zoo-browser.mjs` | the same networks in float32 on `"webgpu"` (or the backends named) in Chromium (or the engines named), a page each (`zoo-browser-page.mjs`), timed as in Node |
| `zoo/zoo-beside.mjs` | a training step (or with `--predict` a prediction) of those networks on `"webgpu"` beside `"vulkan"` ([WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md)): each by the clock on its backend's own device (`timing.mjs`), then its dispatches by the GPU's timestamps, kernel by kernel, side by side (how many, their GPU time): `"webgpu"`'s through a GPUDevice of its own with `timestamp-query` and Dawn's timestamps unrounded, each dispatch in a pass of its own (`shared/webgpu-timing.mjs`), which makes small kernels longer on Direct3D 12, so their sum is not the step's time; `"vulkan"`'s through its device's timing. `--precision`, `--top`, `--batches`, `--runs` |
| `zoo/zoo-kernels.mjs` | where a training step of those networks spends its GPU time on `"cuda"` (or `"vulkan"`), kernel by kernel: each dispatch timed by the device, as `large-clock.mjs --kernels` times the large networks', grouped by kernel (how many, how many under 5 µs, their GPU time and share). `"cuda"`'s events overstate small kernels, so a step of many (the recurrent layers') sums to more than its time by the clock; `"vulkan"`'s timestamps do not |
| `zoo/zoo-kernels-clock.mjs` | the same with the GPU at its clocks: `zoo-kernels.mjs` times the one step of a fit of one batch after four such fits, between which the RTX 3090 drops to a slower power state (ConvNeXt-Tiny's bfloat16 step came to 233 ms of GPU time on `"vulkan"`, where it takes 119 by the clock). Here a kernel's time and dispatches a step are its difference between a fit of `--batches` batches and one of `--kept` fewer, divided by `--kept`, after a warm-up as `zoo.mjs`'s; the SM clock is read beside. While it times, `"cuda"` launches each kernel on its own with events (not a step's graph), which starves the GPU of work: its clocks fall (1,365 MHz on ConvNeXt); `"vulkan"`'s timestamps keep them (2,010 MHz, a step's kernels 117 ms of its 120 by the clock) |
| `zoo/zoo-hoisting.mjs` | the work on weights kept between runs, on and off ([the plan](../../docs/plans/done/2026-12-29-work-on-weights-kept.md)): each network built twice on one resource, with `compile.hoisting` true and false, timed in turns by the clock (the least of each side's runs): a prediction (`timing.mjs`'s), an evaluation's batch and a training step (their samples kept on the resource after the first pass), and a token of the language models' generation; then each model's first prediction in a process of its own (built and compiled), the memory its resource holds after it, and on `"vulkan"` and `"cuda"` the dispatches of a prediction (`zoo-hoisting-runs.mjs`: what runs in those processes) |
| `zoo/zoo-start.mjs` | a model's start ([faster bfloat16 starts](../../docs/plans/done/2026-12-29-faster-bfloat16-starts.md)): each network in float32 and in bfloat16 on every backend, in a process of its own each, as a pretrained model starts: its build (`model.create`), its weights imported from a model file of its own (exported from the network in float32 beforehand), its first prediction of a batch and the least of its later ones, each with its whole result read (`data()`, which `timing.mjs` leaves at 4 bytes) |
| `zoo/zoo-fine-tuning.mjs` | fine-tuning a trained network inside another ([nested models](../../docs/plans/done/2026-12-31-nested-models.md), step 4): MobileNetV3-Small's ImageNet network as PyTorch's exporter writes it to ONNX (`zoo_fine_tuning_reference.py export`), imported and nested (`gw.layers.Nested`) cut at its pooled features under a new Dense layer of 100 scores, on made-up 224 × 224 images, on every backend here: a training step with the network frozen (the exporter's default file, `trainable: false`) and with the whole of it trained (the file that keeps its batch normalizations apart, `training: false`), each by `fit()` as `timing.mjs` times the zoo's (its next batch loaded from the host while one runs) and as a loop of one's own (`ops.loss()`, `ops.update()` in a Computation) whose batch stays on the device, as PyTorch's does; and a prediction of the frozen model. float32 everywhere and bfloat16 on the GPUs, beside PyTorch's network cut the same (`zoo_fine_tuning_reference.py time`: float32 without TF32, bfloat16 under autocast) on CUDA, and on the CPU with as many threads |

## The benchmarks

`shared/workloads.mjs` defines them, as data, so that every framework builds the same model. They stay as they are, so that timings can be compared over time; a new benchmark is added, not changed.

| Benchmark | Model | Batch |
| --- | --- | --- |
| `mnist`, `fashion-mnist` | Dense 784 → 128 (relu) → 10 | 128 |
| `mnist-cnn` | two 3 × 3 convolutions (32, 64 filters, relu, each with 2 × 2 max pooling), Dense 64 → 10 | 128 |
| `cifar10`, `cifar100` | Dense 3072 → 512 → 256 (relu) → 10 or 100 | 128 |
| `cifar10-cnn` | three 3 × 3 convolutions (32, 64, 64 filters), Dense 64 → 10 | 128 |
| `california-housing` | Dense 8 → 64 → 64 → 1, mean squared error | 64 |
| `shakespeare` | the [Shakespeare tutorial](../../examples/nlp/shakespeare/)'s Transformer: 64 characters, width 64, 2 blocks of causal attention (4 heads), AdamW | 64 |

The others train with Adam (learning rate 0.001) and softmax cross-entropy.

## A fair comparison

`compare.mjs` writes each benchmark's samples into a temporary folder and runs every framework in a process of its own on them:

- **The same model**: the same layers and GradWeaver's initializers:
  - He-normal Dense and convolution kernels, untruncated
  - Glorot for each attention projection, as a matrix of its own
  - embeddings uniform in [-0.05, 0.05]
  - zero biases

  Also its epsilons and optimizer settings, and its targets: one-hot rows for classes, class numbers for the Transformer's characters.
- **The same arithmetic**: float32 everywhere; on an NVIDIA GPU, TF32 is turned off.
- **The same work**: the same samples, batch size and number of steps (default 100).
- **The same timing**: the first 10 steps compile and are not timed. Then the other steps are timed, `--runs` times over (default 3), and the median counts. Each timed pass ends once the device has finished.
- **Each framework as it is usually used**:
  - PyTorch runs eagerly (no `torch.compile`), with `cudnn.benchmark` on, as training scripts with fixed shapes usually set it. Each pass gathers its shuffled samples into pinned memory, allocated once before the timing, and each batch goes to the GPU without waiting, as a `DataLoader` with `pin_memory` does.
  - Keras (TensorFlow) trains with `model.fit()`, without XLA (`jit_compile=False`), as PyTorch runs eagerly.
  - TensorFlow.js trains with `model.fit()`.
  - GradWeaver trains with `model.fit()` on a `Dataset`, from `dist/`.
- **The CPU with one thread too**: GradWeaver's `"js"` backend and TensorFlow.js's CPU backend run on one thread. PyTorch and TensorFlow run once with all their threads and once with one. TensorFlow's one-thread run gets a process of its own, because its threads cannot change once it has started.

A GPU is compared with GPUs, the CPU with CPUs. The `×` column is a framework's speed against GradWeaver's on the same kind of device: 2.00 means twice as fast as GradWeaver, 0.50 half as fast. The accuracy column shows that every framework really trained the same model.

Not measured:

- **TensorFlow.js on the Transformer**: its Layers API has no MultiHeadAttention.
- **TensorFlow.js's CPU backend on the convolutional networks**: it takes over a minute per step of `cifar10-cnn`.

## Inference

`inference.mjs` times prediction instead of training, on the same models (untrained: each framework starts from its own He-normal values, and speed does not depend on them). A call is a whole prediction, as a server makes one: the batch from host memory to the device, the model, and its scores back in host memory. The first 10 calls compile and are not timed, nor the passes after them until two in a row agree within 5% (at most 10: a GPU's clocks rise under load); then the median of `--runs` passes (default 3) of `--calls` calls (default 100). Every framework runs in a process of its own, GradWeaver too (`inference.mjs --worker`), so that the datasets loaded by the main process do not land in its timings. It runs batch sizes of 1 and the benchmark's own (`--batches` chooses others), and prints each framework's parameters, which show that all built the same model.

- **ONNX Runtime** runs PyTorch's models of `reference_pytorch.py`, exported to ONNX (`torch.onnx.export`, one model of fixed shapes per batch size, as GradWeaver compiles one for each), with its CUDA provider on an NVIDIA GPU and its CPU provider, `session.run()` on NumPy arrays. Its training package has no build for Windows, so it is measured on inference only.
- **PyTorch** runs eagerly in `torch.inference_mode()`, with `cudnn.benchmark` on; **Keras** with `predict_on_batch()`; **TensorFlow.js** and **GradWeaver** with `model.predict()`, then reading the scores.
- **The CPU**: PyTorch and ONNX Runtime with PyTorch's threads and with one, TensorFlow with all its threads and with one (in a process of its own), TensorFlow.js on one, GradWeaver on `--threads` (default 1). TensorFlow.js's CPU backend does not run the convolutional networks (seconds per call).

```sh
node tests/bench/inference/inference.mjs --threads 8               # every benchmark, framework and device
node tests/bench/inference/inference.mjs mnist --devices gpu --frameworks gradweaver,onnxruntime
node tests/bench/inference/inference.mjs --batches 1,32,256 --calls 200 --runs 5 --json results.json
```

Where a prediction's time goes, from the sources (`src/`): on WebGPU, the GPU time of each dispatch through the device's `timing`, on a GPUDevice made with `"timestamp-query"` (each dispatch then gets a compute pass of its own, which costs a little); on a CPU backend, each step's time on the host. Both are summed per step of the plan (its kernel, op, dtype and layer) and per kernel. Dawn's timestamps on D3D12 come in steps of about 2 µs.

```sh
node tests/bench/kernels/webgpu-profile.mjs cifar10                   # predictions at batch 1 and the benchmark's
node tests/bench/kernels/webgpu-profile.mjs shakespeare --train       # training steps instead
node tests/bench/kernels/webgpu-profile.mjs cifar10 --batches 1 --kernels dense=webgpu.dense.split
node tests/bench/kernels/webgpu-profile.mjs shakespeare --backend wasm --threads 8
```

In browsers, `browser-inference.mjs` times predictions the same way (it runs the build), in each engine Playwright has. Firefox gives WebGPU an adapter on Windows only with a window (`--headed`); Playwright's WebKit has no WebGPU on Windows, and in its Windows port every turn of the event loop to a following task takes 15 to 30 ms, which a wait for the GPU or for threads pays there: it is not Safari's.

```sh
node tests/bench/browser/browser-inference.mjs cifar10 shakespeare             # every engine and backend
node tests/bench/browser/browser-inference.mjs --engines firefox --headed      # Firefox's WebGPU on Windows
node tests/bench/browser/browser-inference.mjs --backends wasm --threads 8 --json results.json
```

## Setting up the other frameworks

They are not dependencies of GradWeaver, and all are optional: `compare.mjs` and `inference.mjs` look for each at their start, measures those it finds, and skips the others with a line that says what is missing.

**PyTorch and TensorFlow** run in Python, each in an environment of its own in `.venvs/` (in the repository, ignored by git), since their CUDA builds bring CUDA libraries of different versions at the same paths. Where there is a Python 3, `npm run dependency -- --python` makes them, and installs what is still missing when run again. Where `nvidia-smi` finds an NVIDIA GPU, they get the CUDA builds: PyTorch's (replacing a CPU build), and TensorFlow's CUDA libraries on Linux and WSL (TensorFlow has no GPU on native Windows since version 2.11). That is about 6.5 GB to download; `npm run dependency -- --python --cpu` installs the CPU builds instead (about 900 MB).

Where a framework has no build for the Python yet, pip says so and installs the other; `npm run dependency -- tensorflow --python-path <path>` makes its environment again with another Python (for example `python3.12`). `npm run dependency -- --python --check` shows what the environments have. The comparison uses them, or else the first of `python3` and `python` that has the framework and NumPy; to use a Python of your own, set `GRADWEAVER_PYTHON` to it.

**TensorFlow.js** is installed next to GradWeaver's own packages, without changing `package.json`. Its WebGPU backend runs in Node through the `webgpu` package, as GradWeaver's does. Its Layers API has no MultiHeadAttention, so it does not run `shakespeare`.

```sh
npm install --no-save @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu
```

**ONNX Runtime** (inference only) runs in PyTorch's environment, which exports the models; `onnxruntime-gpu` brings its CUDA provider, which uses the CUDA libraries that PyTorch installed (on a machine without an NVIDIA GPU, `onnxruntime` instead). On Windows:

```sh
.venvs/pytorch/Scripts/python -m pip install onnx onnxscript onnxruntime-gpu
```

On Linux and macOS the Python is `.venvs/pytorch/bin/python`.

## Running

```sh
npm run bench:compare                                     # every benchmark, framework and device
npm run bench:compare -- mnist shakespeare                # only these benchmarks
npm run bench:compare -- --devices gpu                    # only GPUs (gpu, cpu)
npm run bench:compare -- --frameworks gradweaver,pytorch  # only these (gradweaver, pytorch, tensorflow, tfjs)
npm run bench:compare -- --steps 200 --runs 5             # more steps, more timed passes
npm run bench:compare -- --threads 8                      # GradWeaver's "js" backend on 8 threads (default 1)
npm run bench:compare -- --json results.json              # also writes the results
npm run bench:compare -- --baseline baselines/<file>      # shows each result's change since that file
```

The CPU is slow for the larger models: single-threaded JavaScript (GradWeaver's `"js"` backend and TensorFlow.js's CPU backend) takes seconds per step of `cifar10-cnn`. So measure the CPU with fewer steps, for example `--devices cpu --steps 30 --runs 1`.

In a browser (after `npm run build`; it loads the samples in Node and serves them to the page, `browser.html`):

```sh
node tests/bench/browser/browser.mjs                              # every benchmark on webgl2, webgl, webgl:bytes, webgpu, wasm
node tests/bench/browser/browser.mjs mnist --backend webgl2,wasm  # only these benchmarks and backends
node tests/bench/browser/browser.mjs --backend webgl2,webgl2:shared   # also in a context made as an application makes its own
node tests/bench/browser/browser.mjs --steps 50 --runs 3          # fewer steps, more timed passes
node tests/bench/browser/browser.mjs --swiftshader                # WebGL and WebGPU drawn on the CPU
node tests/bench/browser/browser.mjs --json results.json          # also writes the results
```

Where the time of a WebGL step goes, and single WebGL kernels (from the sources, `src/`, so no build is needed; in Chromium or Edge, whose WebGL has timer queries, which Firefox and WebKit lack):

```sh
node tests/bench/browser/browser-profile.mjs mnist-cnn              # each program's GPU time per step, by program and by op
node tests/bench/browser/browser-profile.mjs mnist-cnn --serial     # each draw waited for: right shares, a slower step
node tests/bench/browser/browser-profile.mjs shakespeare --backend webgl --top 40 --sequence --plan
node tests/bench/browser/browser-profile.mjs mnist-cnn --kernels conv2dKernelGradient=webgl2.conv2dKernelGradient.direct
node tests/bench/browser/browser-kernels.mjs                        # every case: convolutions per layer, pooling, products
node tests/bench/browser/browser-kernels.mjs Gradient --runs 50 --kernels conv2dKernelGradient=webgl2.conv2dKernelGradient.split
```

The large networks in a browser, and single WebGL kernels at their shapes (from the sources; each network on each backend, and each kernel case, in a page of its own with a time limit, so that a lost context or a crashed page ends only that one; [the WebGL review](../../docs/plans/done/2026-12-15-webgl-review.md) has the numbers):

```sh
node tests/bench/browser/browser-large.mjs                          # ResNet-50 and GPT-2 small on webgl2, webgl, webgpu
node tests/bench/browser/browser-large.mjs --networks gpt2 --backends webgl2 --batch 1 --predict
node tests/bench/browser/browser-large.mjs --limit 30 --json results.json   # minutes a page may take
node tests/bench/browser/browser-large-kernels.mjs                  # every case on "webgl2"
node tests/bench/browser/browser-large-kernels.mjs scatterAdd --backend webgl --runs 3
```

Two things make these numbers mislead if forgotten. A GPU runs draws that do not depend on each other side by side, and a timer query then counts part of one draw's time towards another: in a step of `mnist-cnn`, a convolution's input gradient seemed to take 30 to 40 ms and its kernel gradient 9 to 13, where alone they took 11 and 35 (the sum stays right); `--serial` waits for each draw before the next (`gl.finish()`), which gives each its own time. And a GPU may compress memory: on the AMD GPU, a kernel that read textures of zeros took 9 ms where on random values it took 23, so `browser-kernels.mjs` fills its operands with random values.

The CPU's attention kernels alone (from the sources, `src/`; operands kept as variables, the time of a step that only sums one taken off; the median of the runs):

```sh
node tests/bench/kernels/cpu-attention.mjs                         # shakespeare's shapes, not causal, 256 steps, heads of 32; "js" and "wasm"; 1 thread and 8
node tests/bench/kernels/cpu-attention.mjs shakespeare --threads 1 --backends js --runs 30
```

The same with dropout of 0.1 on the weights, as the attention layers train with `dropout`: through its parts (as the layers emitted it before step 7 of [the solid-backends plan](../../docs/plans/done/2026-12-08-solid-backends.md)), as the op `attentionDropout` and its gradient, and without dropout, beside the draw of the random numbers alone. The plan's step 7 has the numbers:

```sh
node tests/bench/kernels/attention-dropout.mjs                     # shakespeare's shapes, not causal, 256 steps; "js" and "wasm"; 1 thread and 8
node tests/bench/kernels/attention-dropout.mjs shakespeare --threads 8 --backends wasm
node tests/bench/kernels/attention-dropout.mjs --backends webgpu     # the GPU (Dawn in Node; in WSL, Mesa's lavapipe, on the CPU)
```

Depthwise convolutions (from the sources; operands kept as variables, the time of a step that only sums a value of the result's shape taken off; the median of the runs), each beside the 1 x 1 convolution that follows it in a MobileNet block, which does 2 · channels / 9 times its multiply-adds: a depthwise convolution that takes about as long is too slow. Step 5 of [the ops and layers plan](../../docs/plans/done/2026-12-07-ops-and-layers.md) has the numbers, before and after the `"js"` kernels' grouped loops:

```sh
node tests/bench/kernels/depthwise.mjs                             # MobileNet's six depthwise layers, batch 8; "js" and "wasm"; 1 thread and 8
node tests/bench/kernels/depthwise.mjs 56x56 --threads 8 --backends js,wasm,webgpu --runs 30
```

The convolutions of volumes (from the sources, as above), which are made of a conv2d per depth tap of the kernel: beside them, the 2-D work alone (a conv2d per depth tap of every depth, without picking and placing the depths) and a direct loop over the volume in plain JavaScript on one thread, of the kind a kernel of conv3d's own would start from. Step 6 of [the ops and layers plan](../../docs/plans/done/2026-12-07-ops-and-layers.md) has the numbers:

```sh
node tests/bench/kernels/conv3d.mjs                                # four layers of video networks, batch 2; "js" and "wasm"; 1 thread and 8
node tests/bench/kernels/conv3d.mjs 16x28x28 --threads 8 --backends wasm,webgpu --no-direct
```

Pooling (from the sources, as above), whose windows are slices and reshapes of the input, then `reduceMax` or `reduceMean`: each op alone and with its gradient, beside a direct loop of max pooling in plain JavaScript on one thread, of the kind a kernel of pooling's own would start from. Step 7 of [the ops and layers plan](../../docs/plans/done/2026-12-07-ops-and-layers.md) has the numbers:

```sh
node tests/bench/kernels/pooling.mjs                               # six pooling layers of 1-D to 3-D networks, batch 2; "js" and "wasm"; 1 thread and 8
node tests/bench/kernels/pooling.mjs 112x112 --threads 8 --backends wasm,webgpu --no-direct
```

Resizing (from the sources, as above): `resize` scales an image one axis after another, each axis a `resample` whose table of taps (indices and weights) the host builds once, and its gradient is the transposed `resample`. Each filter scales a 1024 × 1024 RGB image to 512 × 512 (with antialiasing, which widens the filter by the scale, and without) and to 2048 × 2048, alone and with the gradient. With `--browser` the same cases run in headless Chromium, or else Microsoft Edge, timed by the clock as in Node; `--swiftshader` draws WebGL and WebGPU on the CPU. Step 8 of [the ops and layers plan](../../docs/plans/done/2026-12-07-ops-and-layers.md) has the numbers:

```sh
node tests/bench/kernels/resample.mjs                              # every filter; "js" and "wasm"; 1 thread and 8
node tests/bench/kernels/resample.mjs lanczos --threads 8 --backends wasm,webgpu --runs 9
node tests/bench/kernels/resample.mjs --browser                    # "webgl2", "webgl" and "webgpu" in a browser
node tests/bench/kernels/resample.mjs --browser --swiftshader --backends webgpu
```

What an optimizer costs (after `npm run build`): each benchmark's model trained with SGD (with momentum 0.9), RMSprop and Adagrad beside its own optimizer, timed as `train.mjs` times it, with the ratio to the benchmark's own and how well the model does afterwards. Every update is element-wise and fuses into a loop or a shader per variable, so none should cost more than Adam's. Step 2 of [the optimizers, losses and initializers plan](../../docs/plans/done/2026-12-08-optimizers-losses-initializers.md) has the numbers:

```sh
node tests/bench/training/optimizers.mjs                            # every benchmark, every backend this machine has; 1 thread
node tests/bench/training/optimizers.mjs mnist cifar10-cnn --backend js,wasm --threads 8 --runs 3
node tests/bench/training/optimizers.mjs --optimizers sgd,adam --steps 100
```

What a token costs with generation (`generation: true`, the sources, not the build): shakespeare's network (two Transformer blocks of width 64, four heads, 65 characters) at a context of 64 and 256, a token by `predict()` on the whole context and by a step of the decoding pass at the context's last position, with the steps before it in the cache; and a prompt of the whole context fed at once (one inference pass) and token by token. Step 8 of [the training essentials plan](../../docs/plans/done/2026-12-10-training-essentials.md) has the numbers: at 256 on `"wasm"` with one thread, 14.6 ms by `predict()` and 0.40 ms a step; on the RTX 3090 through OpenGL in WSL, about 2 ms either way, the wait for each token's scores:

```sh
node tests/bench/inference/generation.mjs                            # "js" and "wasm", 1 thread, contexts 64 and 256
node tests/bench/inference/generation.mjs --backends wasm --threads 8 --contexts 256,512 --runs 40
GALLIUM_DRIVER=d3d12 node tests/bench/inference/generation.mjs --backends webgpu --api opengl
```

Where a token's time goes in `generate()` with GPT-2's vocabulary (the sources, not the build): a token and a prompt by the way of choosing, beside a decoder's step and the host's choice, then the read and the choice apart on each resource. Step 1 of [the beam search plan](../../docs/plans/done/2026-12-30-beam-search.md#measured-step-1) has the numbers: a drawn token took 13 to 18 ms on the GPUs, 11 to 12 of them the host's sort of the row, and a prompt's scores 10.7 to 13.8 ms to read at a context of 256. Time each GPU backend in a process of its own:

```sh
node tests/bench/inference/generate-tokens.mjs                       # every backend, both models, 1 CPU thread
node tests/bench/inference/generate-tokens.mjs --backends cuda --models gpt2 --cases greedy,topk,sample,beams
node tests/bench/inference/generate-tokens.mjs --backends wasm --threads 8 --context 1024 --runs 3
```

What quantized files cost (after `npm run build`; on the CPU, `"wasm"` by default, whose results are `"js"`'s). Each model trains in float32 on its whole training set, then is exported with `quantize: "int8"` and `"int4"` and loaded again; all three are measured on the whole test set: accuracy, mean loss, and the test samples a file gives another class than the float32 model. The models: the classifier of [08-smaller-models.mjs](../../examples/getting-started/08-smaller-models.mjs) (`tutorial`, on its made-up data), and the benchmarks on images:

```sh
node tests/bench/inference/quantized.mjs                            # tutorial, mnist, mnist-cnn and cifar10-cnn
node tests/bench/inference/quantized.mjs mnist cifar10 --epochs 3   # only these, trained for 3 epochs (default: 10, 5, 3, 10; others 5)
node tests/bench/inference/quantized.mjs --seeds 3 --threads 16     # three models of each (seeds 0, 1, 2), on 16 threads (default 8)
node tests/bench/inference/quantized.mjs --json results.json        # also writes the results
node tests/bench/inference/quantized.mjs --finetune 2               # also fine-tunes each model for 2 epochs through int8 and int4 plans
node tests/bench/inference/quantized.mjs --finetune 2 --rate 1      # at the training's learning rate (default: 0.1 times it)
```

With `--finetune`, each float32 model also gets precision plans (`gw.precision.apply()`): every kernel in int8, every kernel in int4, and "mixed" (the first kernel in int8, the others in int4), and an empty one, `float32`, the control: what the same fine-tuning gives without rounding. Each is measured as applied (the same rounding as the export's), fine-tuned with a new Adam, saved and loaded, and measured again; the time of an epoch is reported beside the float32 training's.

Training on two instances (after `npm run build`; `"wasm"` on one thread on both sides by default): the bytes each step sends and receives, the answers it waits for, the shares `"replicas"` chose, and each time beside the cost formula of [the distribution plan](../../docs/plans/2026-12-10-distributed-training.md#measured-over-a-test-link), whose step 2 has the numbers. In one process, the other instance is a worker thread behind a test link, on networks from none (`loopback`) to `internet` (2.5 MB/s, 15 ms each way); the link holds a message back on the side that receives it, from when it was sent, so a sender that then computes has sent it all the same, as over a socket. Between two computers, one offers its resource over TCP and the other trains, and the connection is measured with echoes:

```sh
node tests/bench/distributed/distributed.mjs                           # mnist and mnist-cnn, every network
node tests/bench/distributed/distributed.mjs cifar10-cnn --networks lan,wifi --steps 10
node tests/bench/distributed/distributed.mjs --serve 8471              # on the computer that offers its resource
node tests/bench/distributed/distributed.mjs --connect desktop.local:8471 --host 400   # on the one that trains
```

What rounds cost in accuracy (after `npm run build`; the datasets from `npm run dependency`): each benchmark trained for the same epochs on one `"wasm"` resource and on two in rounds, from the same starting weights, measured on its test samples:

```sh
node tests/bench/training/rounds-accuracy.mjs                       # mnist, fashion-mnist, cifar10, california-housing; 3 epochs; rounds of 8 and 32
node tests/bench/training/rounds-accuracy.mjs mnist --epochs 5 --sync 4,16,64 --seeds 2
```

And what smaller gradients cost: the same, on two replicas whose gradients are sent in each dtype:

```sh
node tests/bench/training/gradient-accuracy.mjs                     # the same four; 3 epochs; float32, float16, bfloat16 and fp8_e4m3
node tests/bench/training/gradient-accuracy.mjs mnist --epochs 5 --dtypes float16,fp8_e5m2 --seeds 2
```

## Baselines

`baselines/` holds results of `compare.mjs` on the machine GradWeaver is developed on (and of `inference.mjs` there: `2026-12-13-inference-gpu.json`, `-cpu.json`, before the inference-speed plan's kernels, at commit 25ea956; the CPU's with `--calls 30`, the machine otherwise idle), under Windows and in WSL, of `browser.mjs` on a laptop and on that machine (`2026-12-15-browser-gpu.json`, with `browser-inference.mjs`'s `2026-12-15-browser-inference-gpu.json`), of `"vulkan"` beside `"webgpu"` and PyTorch on the GPU (`2026-12-15-vulkan-gpu.json`, `2026-12-15-vulkan-inference-gpu.json`), of `"cuda"` beside them (`2026-12-16-cuda-gpu.json`, `2026-12-16-cuda-inference-gpu.json`), of every framework for the first release (`2026-12-16-release-gpu.json`, `-release-cpu.json`, `-release-inference.json`) and again for the goal of being faster than PyTorch (`2026-12-22-goal-*.json`), and of `quantized.mjs` in WSL. They are the reference that later work is measured against. To see how much a change gained, measure GradWeaver alone against the baseline of the system you are on:

```sh
npm run bench:compare -- --devices gpu --runs 5 --frameworks gradweaver --baseline tests/bench/baselines/2026-11-30-gpu.json
npm run bench:compare -- --devices cpu --steps 30 --runs 1 --frameworks gradweaver --baseline tests/bench/baselines/2026-11-30-wsl-cpu-blocks.json
npm run bench:compare -- --devices cpu --steps 30 --runs 1 --frameworks gradweaver --baseline tests/bench/baselines/2026-11-30-wsl-cpu-wasm-products.json
npm run bench:compare -- --devices cpu --steps 30 --runs 1 --frameworks gradweaver --threads 8 --baseline tests/bench/baselines/2026-11-30-wsl-cpu-8-threads.json
```

**The machine:**
- Windows 11, Intel Core i7-12700KF (12 cores, 20 threads), NVIDIA GeForce RTX 3090 (driver 621.01)
- WebGPU through Dawn on D3D12 (the `webgpu` package 0.6.2), Node 26.13

**The libraries:** GradWeaver at commit `b28ed13`, PyTorch 2.14.1 (CUDA 13.0), TensorFlow 2.22.0-rc1 with Keras 3.16, TensorFlow.js 4.22.0.

### On the GPU, 2026-11-30

`2026-11-30-gpu.json`, from `--devices gpu --runs 5`: 100 steps, the median of 5 timed passes. Milliseconds per training step; in brackets, the speed against GradWeaver's.

| Benchmark | GradWeaver | PyTorch (CUDA) | TensorFlow.js (WebGPU) |
| --- | ---: | ---: | ---: |
| `mnist` | 0.59 | 1.09 (0.54×) | 4.95 (0.12×) |
| `mnist-cnn` | 1.01 | 1.42 (0.71×) | 39.0 (0.03×) |
| `fashion-mnist` | 0.56 | 1.23 (0.45×) | 4.77 (0.12×) |
| `cifar10` | 1.08 | 1.49 (0.72×) | 6.27 (0.17×) |
| `cifar10-cnn` | 1.71 | 1.92 (0.89×) | 53.5 (0.03×) |
| `cifar100` | 1.11 | 1.30 (0.85×) | 6.29 (0.18×) |
| `california-housing` | 0.38 | 1.43 (0.26×) | 5.96 (0.06×) |
| `shakespeare` | 2.71 | 4.04 (0.67×) | — |

These models are small. A step's arithmetic takes a fraction of a millisecond on this GPU, so what counts is each framework's cost per operation: eager PyTorch launches every operation from Python, while GradWeaver runs a compiled step. Large models, where the GPU's arithmetic decides, are not among the benchmarks yet. There, PyTorch's cuBLAS and cuDNN would likely lead. TensorFlow.js on the same WebGPU is 6 to 39 times slower than GradWeaver.

### On the CPU, 2026-11-30

`2026-11-30-cpu.json`, from `--devices cpu --steps 30 --runs 1`: 30 steps, one timed pass. Milliseconds per training step.

| Benchmark | GradWeaver (1 thread) | PyTorch (12 threads) | PyTorch (1 thread) | TensorFlow (20 threads) | TensorFlow (1 thread) | TensorFlow.js (1 thread) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 27.1 | 0.77 | 1.09 | 3.19 | 3.03 | 59.5 |
| `mnist-cnn` | 1,591 | 15.8 | 62.9 | 10.1 | 29.4 | — |
| `fashion-mnist` | 26.3 | 0.64 | 1.00 | 3.16 | 3.05 | 59.1 |
| `cifar10` | 409 | 4.69 | 11.2 | 7.66 | 14.0 | 949 |
| `cifar10-cnn` | 3,687 | 24.5 | 88.3 | 14.4 | 51.1 | — |
| `cifar100` | 420 | 4.35 | 11.3 | 7.95 | 14.2 | 971 |
| `california-housing` | 1.35 | 0.49 | 0.46 | 2.35 | 2.33 | 3.26 |
| `shakespeare` | 1,845 | 17.0 | 54.4 | 22.3 | 54.4 | — |

GradWeaver's CPU backend is single-threaded JavaScript. It is 25 to 42 times slower than PyTorch on one thread, whose kernels are vectorized native code, except on `california-housing`, the smallest model, where it is 3 times slower. It is 2.2 to 2.4 times as fast as TensorFlow.js's CPU backend, also single-threaded JavaScript.

### In WSL, 2026-11-30

The same machine in WSL 2 (Debian 13, Linux 6.18), where PyTorch and TensorFlow both train on CUDA (TensorFlow has no GPU on native Windows), and GradWeaver has no GPU: WSL has no Vulkan driver, which Dawn needs. GradWeaver at commit `9b21d93`, Node 26.13; PyTorch 2.14.1 (CUDA 13.0), and TensorFlow 2.22.0-rc1 with its CUDA 12 libraries and Keras 3.16, on Python 3.14, as `npm run python` (now `npm run dependency -- --python`) installed them. TensorFlow.js was not installed.

`2026-11-30-wsl-gpu.json`, from `--devices gpu --runs 5`: 100 steps, the median of 5 timed passes. Milliseconds per training step; in brackets, PyTorch's change since Windows. GradWeaver's column is from Windows (`2026-11-30-gpu.json`).

| Benchmark | GradWeaver (WebGPU, Windows) | PyTorch (CUDA) | TensorFlow (CUDA) |
| --- | ---: | ---: | ---: |
| `mnist` | 0.59 | 1.10 (+1%) | 3.51 |
| `mnist-cnn` | 1.01 | 1.74 (+23%) | 4.89 |
| `fashion-mnist` | 0.56 | 1.22 (-1%) | 3.71 |
| `cifar10` | 1.08 | 1.45 (-2%) | 5.09 |
| `cifar10-cnn` | 1.71 | 2.40 (+25%) | 6.38 |
| `cifar100` | 1.11 | 1.48 (+14%) | 5.15 |
| `california-housing` | 0.38 | 1.23 (-15%) | 3.68 |
| `shakespeare` | 2.71 | 4.21 (+4%) | 18.7 |

PyTorch is within 4% of its speed on Windows on four models, 14 to 25% slower on `cifar100` and the convolutional networks, and 15% faster on `california-housing`. TensorFlow takes 2.7 to 4.4 times as long per step as PyTorch. GradWeaver on WebGPU under Windows stays the fastest on every benchmark.

`2026-11-30-wsl-cpu.json`, from `--devices cpu --steps 30 --runs 1`: 30 steps, one timed pass, measured in two parts (`mnist-cnn`, `cifar10-cnn` and `shakespeare`, then the others) that the file joins. Milliseconds per training step; in brackets, GradWeaver's change since Windows.

| Benchmark | GradWeaver (1 thread) | PyTorch (10 threads) | PyTorch (1 thread) | TensorFlow (20 threads) | TensorFlow (1 thread) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 28.5 (+5%) | 0.67 | 1.10 | 3.83 | 3.55 |
| `mnist-cnn` | 1,658 (+4%) | 17.1 | 58.8 | 12.8 | 32.4 |
| `fashion-mnist` | 27.0 (+3%) | 0.62 | 0.94 | 3.81 | 4.70 |
| `cifar10` | 424 (+4%) | 5.80 | 12.4 | 9.84 | 15.5 |
| `cifar10-cnn` | 3,754 (+2%) | 26.2 | 77.3 | 18.3 | 54.1 |
| `cifar100` | 431 (+3%) | 6.19 | 12.2 | 10.4 | 15.4 |
| `california-housing` | 1.41 (+4%) | 0.73 | 0.36 | 2.85 | 2.57 |
| `shakespeare` | 1,898 (+3%) | 16.4 | 52.8 | 38.2 | 56.6 |

GradWeaver's CPU backend is 2 to 5% slower than on Windows on every benchmark. It is 26 to 49 times slower than PyTorch on one thread, and 4 times on `california-housing`. PyTorch takes 10 threads by default here, 12 on Windows.

The measurements after each step of the work on the CPU backends since these baselines (the register blocks, the threads, and the `"wasm"` backend's kernels one by one) are in [the WebAssembly plan](../../docs/plans/done/2026-11-30-webassembly-backend.md#benchmark-logs), with the baseline files they made.

### In a browser, 2026-12-01

`2026-12-01-browser-gpu-unsplit.json`, from `browser.mjs` on another machine: a laptop with an AMD Ryzen 7 3750H and its integrated Radeon Vega 10 graphics, Windows 11, headless Microsoft Edge 158 (WebGL through ANGLE on Direct3D 11), GradWeaver at commit `007534a`. 100 steps, one timed pass; milliseconds per training step; `"wasm"` on one thread. CIFAR was not downloaded there.

| Benchmark | `"webgl2"` | `"webgl"` | `"webgl"`, bytes | `"webgpu"` | `"wasm"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 9.84 | 20.6 | 20.9 | 5.55 | 29.2 |
| `mnist-cnn` | 217 | — | — | 18.8 | 899 |
| `fashion-mnist` | 7.05 | 13.1 | 14.0 | 2.65 | 13.9 |
| `california-housing` | 4.39 | 4.26 | 5.16 | 2.39 | 0.85 |
| `shakespeare` | 139 | 340 | 568 | 27.5 | 967 |

It was made before the split kernels of reductions and kernel gradients (`"webgl2"` on `mnist-cnn` since: 113 ms), and before the benchmark measured on 256 test samples, which `"webgl"` now predicts in one batch. This laptop varies a lot from run to run; [the WebGL plan](../../docs/plans/done/2026-12-01-webgl-backends.md#benchmarks) has the measurements after those changes, and what they show.

### In a browser, 2026-12-02

`2026-12-02-browser-gpu.json`, from `browser.mjs` on the same laptop and browser, after [WebGL speed](../../docs/plans/done/2026-12-02-webgl-speed.md) (packed and blocked kernels: GradWeaver at the commit of its step 3). 100 steps, one timed pass; milliseconds per training step; `"wasm"` on one thread.

| Benchmark | `"webgl2"` | `"webgl"` | `"webgl"`, bytes | `"webgpu"` | `"wasm"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 3.55 | 11.7 | 12.5 | 2.81 | 12.9 |
| `mnist-cnn` | 35.4 | 80.6 | 416 | 16.2 | 644 |
| `fashion-mnist` | 3.65 | 12.1 | 13.3 | 2.17 | 11.9 |
| `california-housing` | 2.79 | 4.69 | 4.94 | 2.38 | 0.87 |
| `shakespeare` | 64.9 | 192 | 513 | 27.8 | 838 |

`"webgl2"` is 1.2 to 2.3 times slower than `"webgpu"` on the same GPU, and 3 to 18 times faster than `"wasm"` on one thread but on `california-housing`, whose steps are a few draws of almost nothing. Bytes hold one value a texel, so the packed and blocked kernels do not run there, and the convolutions of `mnist-cnn` and the products of `shakespeare` stay direct. Peak memory of a training step on `"webgl2"` grew with the kernels' own textures: 109 MB on `mnist-cnn` (74 before; `"webgpu"`: 71), 99 MB on `shakespeare` (92; 105).

### In a browser, 2026-12-15

`2026-12-15-browser-gpu.json`, from `browser.mjs` on the development machine (an RTX 3090, an i7-12700KF; Windows 11, headless Microsoft Edge 159, WebGL through ANGLE on Direct3D 11), at commit `0726aa6` (its committed `dist/`), for step 1 of [the WebGL review](../../docs/plans/done/2026-12-15-webgl-review.md). 100 steps, one timed pass; milliseconds per training step; `"wasm"` on one thread. Another GPU than 2026-12-02's laptop, so the numbers do not compare with those; the ratios do.

| Benchmark | `"webgl2"` | `"webgl"` | `"webgl"`, bytes | `"webgpu"` | `"wasm"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 1.21 | 2.08 | 3.11 | 0.70 | 4.98 |
| `mnist-cnn` | 3.06 | 5.34 | 36.7 | 1.17 | 276 |
| `fashion-mnist` | 1.66 | 3.60 | 3.69 | 0.58 | 4.90 |
| `cifar10` | 1.53 | 5.05 | 9.01 | 1.13 | 74.1 |
| `cifar10-cnn` | 4.00 | 8.80 | 58.9 | 1.95 | 483 |
| `cifar100` | 2.59 | 4.65 | 9.03 | 1.17 | 74.8 |
| `california-housing` | 0.93 | 1.74 | 2.89 | 0.65 | 0.28 |
| `shakespeare` | 5.34 | 8.46 | 49.2 | 2.54 | 403 |

`"webgl2"` is 1.4 to 2.9 times slower than `"webgpu"` on this GPU (1.2 to 2.3 on the laptop's), `"webgl"` 1.6 to 3.3 times slower than `"webgl2"`, and bytes up to 12 times slower than `"webgl"`'s floats on the convolutions and products, which run directly there. Peak memory: `"webgl"`'s float texels take four times `"webgl2"`'s words (`mnist-cnn`: 333 MB against 108). Every model reaches the same accuracy on every backend.

Predictions (`2026-12-15-browser-inference-gpu.json`, `browser-inference.mjs`, milliseconds per call of a batch of 1 and of the benchmark's): in Edge `"webgl2"` 0.33 to 1.3 ms for one sample (`"webgpu"`: 0.23 to 0.47) and 0.39 to 3.0 for a batch (0.33 to 1.5). Firefox 162 (its WebGL through ANGLE too, naming the GPU otherwise) 0.50 to 1.0 and 0.51 to 3.8. Playwright's WebKit 27.2 on Windows: `"webgl"` 0.27 to 0.90 and 0.35 to 6.1, but `"webgl2"` 30.5 to 30.8 for any model and batch, the turn of the event loop (15 to 30 ms in that port, above) that a read of WebGL 2 waits to see whether more work follows; WebGL 1 reads at once.

### Quantized files, 2026-12-06

`2026-12-06-wsl-quantized.json`, from `quantized.mjs --seeds 3 --threads 16` in WSL (`"wasm"`), at commit `20a655d`: the accuracy and loss of each model and of its int8 and int4 files, for seeds 0, 1 and 2. [The integer-weights plan](../../docs/plans/done/2026-12-06-integer-weights.md#what-int8-and-int4-cost-now-step-1) has the table and what it shows: int8 costs at most 0.3 points; int4 0.2 or less on the MNIST models, and 9 on `cifar10-cnn`.

### Quantized files, fine-tuned, 2026-12-06

`2026-12-06-wsl-quantized-finetuned.json`, from `quantized.mjs --seeds 3 --threads 16 --finetune 2` in WSL (`"wasm"`), at commit `1008e23`: the models above (the same seeds give the same models, to the digit), each fine-tuned for 2 epochs at a tenth of its training's learning rate with every plan, the float32 control among them. [The integer-weights plan](../../docs/plans/done/2026-12-06-integer-weights.md#trained-through-the-rounding-step-5) has the table and what it shows: against the control, int8 is within 0.1 point on every model, and int4 within 0.06 on the MNIST models and 1.1 under on `cifar10-cnn`, whose export was 9.3 under the trained model.

### CPU attention, 2026-12-07

`2026-12-07-wsl-cpu-attention.json` and `2026-12-07-wsl-cpu-attention-8-threads.json`, from `--devices cpu --steps 30 --runs 3 --frameworks gradweaver` with `shakespeare` alone, on 1 thread and on 8, in WSL: a training step after [the CPU attention plan](../../docs/plans/done/2026-12-06-cpu-attention.md#results), which has the tables (the step before and after, and `cpu-attention.mjs` per kernel). Milliseconds per step: `"wasm"` 408 and 82.6, `"js"` 770 and 145 (893 and 164 before).

### Large networks, 2026-12-14

From `large.mjs` (and `large_reference.py` for PyTorch 2.14.1), under Windows on the machine above, at the commit of step 2 of [the first-release plan](../../docs/plans/2026-12-14-first-release.md): networks far larger than the benchmarks above, on made-up data, to find what size breaks. The networks are in `large-networks.mjs`; a new one is added there. ResNet-50 (25.6 M parameters, 224 × 224 images, 1,157 ops in its training step), a batch of 16 on the GPU and of 2 on the CPU (8 threads); medians of 3 to 5 runs, in milliseconds.

| | Training step | Prediction | First step | Planned peak | Held after |
| --- | ---: | ---: | ---: | ---: | ---: |
| `"webgpu"`, batch 16 | 108.5 | 21.6 | 7.7 s | 3,507 MB | 4,497 MB |
| PyTorch, CUDA, batch 16 | 37.1 | 12.2 | | | |
| `"wasm"`, 8 threads, batch 2 | 967 | 265 | 1.4 s | 552 MB | 835 MB |
| PyTorch, CPU, 8 threads, batch 2 | 239 | 56.6 | | | |

Nothing breaks at this size. A training step takes 2.9 times PyTorch's on the GPU and 4 times on the CPU; a prediction 1.8 and 4.7 times. The first step on the GPU compiles its shaders for 7.7 s.

#### GPT-2 small, 2026-12-14

Added with step 9 of the plan: GPT-2 small (124.4 M parameters: 12 blocks of width 768 with 12 heads, a context of 1,024 tokens, the scores from the table of the 50,257 tokens; 1,312 ops in its training step), with AdamW, made-up tokens and random weights; a batch of 4 on the GPU and of 1 on the CPU (8 threads); medians of 3 to 5 runs, in milliseconds.

| | Training step | Prediction | First step | Planned peak | Held after |
| --- | ---: | ---: | ---: | ---: | ---: |
| `"webgpu"`, batch 4 | 620 | 399 | 9.6 s | 8,091 MB | 10,456 MB |
| `"webgpu"`, batch 8 (`--batch 8`) | 1,137 | 677 | 8.9 s | 15,197 MB | 18,503 MB |
| PyTorch, CUDA, batch 4 | 195 | 60.2 | | | |
| `"wasm"`, 8 threads, batch 1 | does not fit | 4,718 | | | 776 MB (predicting) |
| `"js"`, 8 threads, batch 1 (`--backends js`, 1 run) | 39,762 | 10,674 | 58.2 s | 3,535 MB | 3,770 MB |
| PyTorch, CPU, 8 threads, batch 1 | 2,525 | 687 | | | |

What breaks, and what is slow:

- **`"wasm"` cannot train it at this context.** Its memory is one 32-bit WebAssembly memory, 4 GiB at most; the step needs 3.5 GB (the plan on `"js"`) beside the weights and AdamW's two moments (1.5 GB): `Resource "wasm_1" could not allocate 154389504 bytes.` It predicts, and `"js"` trains, at 40 s a step (16 times PyTorch's). (It trains since a resource has several memories: [below](#wasm-beyond-4-gib-2026-12-14).)
- **`"webgpu"` at a batch of 12:** `Resource "webgpu_1" could not allocate 2470232064 bytes.` (the scores, 12 × 1,024 × 50,257 float32, in one buffer) on a card of 24 GB; a batch of 8 holds 18.5 GB.
- **The embedding's gradient on `"webgpu"`** (`scatterAdd` over 50,257 rows, which looks at each of the batch's 4,096 tokens for every element of the result): 166 ms of the 611 ms that the GPU works on a step of batch 4 (27%, by timestamp queries); the products take 195 ms, attention's gradient 75 ms, the loss's `logSoftmax` 49 ms. A step takes 3.2 times PyTorch's; without that one op it would be 2.3 times.
- **Since then** (2026-12-14, `webgpu.scatterAdd.listed` and `webgpu.logSoftmax.shared`, [webgpu.md](../../docs/architecture/webgpu.md)): a training step of batch 4 takes 398 to 405 ms (3 runs of `large.mjs`, medians of 5 steps) where the commit before took 612 on the same day, 2.1 times PyTorch's. The kernels alone, by `large-kernels.mjs` (10 runs each, a step that reads a small sum taken off; other work ran on the machine, and the numbers held within about 15% from run to run):

    | Kernel, in ms | Before | After |
    | --- | ---: | ---: |
    | `scatterAdd` of 4,096 rows of 768 into 50,257 (GPT-2's embedding gradient, batch 4) | 163 | 0.6 |
    | `scatterAdd` of 16,384 rows of 768 into 50,257 | 663 | 1.6 |
    | `logSoftmax` of [4096, 50257] (GPT-2's loss, batch 4) | 48.1 | 4.6 |
    | `softmax` of [1, 8, 4096, 4096] (Stable Diffusion's largest attention, one sample) | 15.8 | 2.4 |
    | `softmax` of [2, 8, 4096, 4096] | 101 | 5.0 |
    | `softmax` of [4, 8, 4096, 4096] | 297 | 9.5 |
    | `softmax` of [1, 50257] (a token's scores) | 10.3 | 0.1 |
    | `softmax` of [8, 4096, 4096] along axis 1, of [65536, 64] (the kernel of an invocation per row, as before) | 4.4, 0.7 | 4.4, 0.7 |
- **A prediction on `"webgpu"`** reads its scores back to the host, 823 MB for a batch of 4, which PyTorch's number does not include.
- **A prediction on `"wasm"`** takes 6.9 times PyTorch's: by kernel, `dense` 56% of it, the product with the tokens' table 26%, attention 15%.
- **Writing a token** (the decoding pass of `generation: true`, measured with the real weights by `examples/nlp/gpt2/`): 8 ms on `"webgpu"` at a context of 1,024. On `"wasm"`, 1 thread, 145 ms at a context of 256 and 330 ms at 1,024 (8 threads: 90 and 225 ms). At 1,024 and 8 threads, 122 ms of a token's 189 ms on the kernels are attention's two products against the cached keys and values, which run on a `"js"` kernel (`js.matmulTransposed.rows`: `"wasm"` has no kernel for a batch of products with a transpose), and 11 ms are the `select`s that write the caches. The prompt runs as one pass over the whole context, however short it is: 40 s on 1 thread at 1,024 (11 s on 8), 8 s at 256.
- Found and fixed with this step: `"wasm"` drew every variable's starting values and took its memory when a model was created (5 s here, and 1 GB for the moments of an optimizer that never ran); now when a variable is first read, as on the other backends.

#### "wasm" beyond 4 GiB, 2026-12-14

A `"wasm"` resource kept everything in one 32-bit WebAssembly memory, which ends at 4 GiB; it now has several where one does not hold its values, and a kernel in WebAssembly whose operands are in more than one has the smaller part of them copied together for its call ([cpu-backends.md](../../docs/architecture/cpu-backends.md), "Beyond 4 GiB"). Under Windows on the machine above (Node 26.13), 8 threads; other test runs and benchmarks shared the machine, so the numbers of one table were measured in turns, in one sitting.

GPT-2 small at a context of 1,024 (`node tests/bench/large/large.mjs --networks gpt2 --backends wasm`), a batch of 1, medians of 5, in milliseconds:

| | Training step | Prediction | First step | Planned peak | Held after |
| --- | ---: | ---: | ---: | ---: | ---: |
| before | `could not allocate 154389504 bytes` | 4,446 (alone: `--predict`) | | | 776 MB (predicting) |
| `"wasm"`, 8 threads, batch 1 | 16,223 | 3,948 | 25.1 s | 3,667 MB | 5,393 MB |

The resource holds its values in two memories; a training step copies 2,949 MB between them for 287 of its 1,311 ops (about a quarter of a second), a prediction 23 MB for 86. A step takes 6.4 times PyTorch's on the CPU (2,525 ms above), and 0.41 of `"js"`'s (39,762 ms above).

Below 4 GiB nothing changes: a model that fits one memory runs the code it ran. In turns with the commit before (`large.mjs`; three rounds, each a median of 5; milliseconds):

| | before | after |
| --- | ---: | ---: |
| ResNet-50, training step (batch 2) | 842, 830, 806 | 804, 819, 813 |
| ResNet-50, prediction | 228, 224, 226 | 224, 225, 226 |
| GPT-2 small, prediction (one memory, `--predict`) | 3,867, 3,850, 3,910 | 3,827, 4,028, 3,871 |

`wasm-memory.mjs`, a benchmark of its own:

| `large`: Dense layers of 16,384 units (1 GiB of weights each), predicting a batch of 4 | Prediction | First prediction (makes the weights) | Memories | Copied a prediction |
| --- | ---: | ---: | ---: | ---: |
| 5 layers (5,120 MB), 8 threads | 1,714 ms | 6.1 s | 2 | 1 MB, 2 kernels |
| 9 layers (9,217 MB), 8 threads (`--weights 9`) | 3,014 ms | 11.1 s | 3 | 3 MB, 6 kernels |
| 5 layers, 1 thread (`--threads 1`) | 4,753 ms | 9.3 s | 2 | 1 MB, 2 kernels |

| `cost`: a language model (4 blocks, width 256, 256 tokens of 8,000, batch 4; 368 MB), a training step | In one memory | In 3 memories of 128 MB | Copied a step |
| --- | ---: | ---: | ---: |
| 8 threads, three rounds | 860, 810, 790 ms | 837, 858, 840 ms | 406 MB, 189 kernels |
| 1 thread (`--threads 1 --runs 3`) | 3,876, 3,822, 3,839 ms | 3,936, 3,918, 3,949 ms | 406 MB, 189 kernels |

The copies of `cost` took 38 ms a step, timed inside them (about 12 GB a second): 4 to 6% of a step on 8 threads, 2 to 3% on one. A memory keeps its last 64th for the operands copied in; before it did, the 9 layers' prediction copied 4,099 MB (four weights of 1 GiB that filled a memory, each moved to its layer's other operands) and took 3,533 to 4,087 ms, and the 5 layers' on one thread 2,049 MB and 5,459 ms.

**64-bit memory instead** (WebAssembly's memory64) was measured and not taken: the product kernel of `"wasm"` (256 × 768 × 1,024, float32) and a loop of loads and stores (a · b + c in f32x4 over 12 MB), each on a 32-bit and on a 64-bit memory, unshared and shared, the addresses widened at each load and store; medians in milliseconds, two rounds each:

| | product, 32-bit | product, 64-bit | loop, 32-bit | loop, 64-bit |
| --- | ---: | ---: | ---: | ---: |
| Node 26.13 (V8 14.6) | 30.3, 30.9 | 31.0, 30.5 | 14.8, 14.9 | 15.4, 16.1 |
| Edge 159 | 31.2, 30.2 | 30.8, 31.7 | 14.9, 14.6 | 16.0, 15.8 |
| Firefox 162 | 42.2, 31.0 | 32.7, 31.5 | 18.9, 15.3 | 18.6, 16.0 |
| WebKit 27.2 | 39.7, 30.8 | 36.2, 31.3 | 18.0, 14.9 | 16.6, 15.9 |

(Shared memories gave the same within the noise; the first round in Firefox and WebKit warms up.) All four have memory64, also shared, growing past 4 GiB, and multi-memory. So 64 bits cost nothing that shows on products (between 1% less and 5% more) and 4 to 9% on loads and stores, less than expected; but one such memory ends at 16 GiB, every kernel's text would exist twice, and a runtime without it would keep the limit, where several 32-bit memories need nothing new.

#### Kernels at size and Stable Diffusion's U-Net on "webgpu", 2026-12-15

An RTX 3090 (Node, Direct3D 12), an i7-12700KF. Other work ran on the machine; where the GPU was shared, a line says so.

**`indexAdd` along lists** (`webgpu.indexAdd.listed`, as `scatterAdd`'s; `large-kernels.mjs`, 10 runs, a step that reads a small sum taken off; "before" is the direct kernel forced, `--kernels indexAdd=webgpu.indexAdd.direct`):

| `indexAdd`, in ms | Direct | Listed |
| --- | ---: | ---: |
| [4, 514, 512, 64] into 512 rows (the gradient of a pad by 1 of 4 pictures) | 37.1 | 0.9 |
| [4, 4096, 768] into 4,096 steps (the gradient of a roll) | 53.5 | 0.4 |
| [4096, 768] into 768, along the last axis | 2.8 | 0.2 |
| [64, 34, 32, 64] into 32 rows (142 · 10^6 looks: listed from 2^20 on) | 0.07 | 0.02 |

**Rows walked at once** (`long-rows.mjs`; [webgpu.md](../../docs/architecture/webgpu.md)). The kernel of an invocation per row, softmax over the last axis, by the rows of 4,096 floats in one dispatch: 16,384 rows 8.2 ms, 32,768 rows 18 ms, 49,152 rows 51 ms, 65,536 rows 103 ms; 65,536 rows of 2,048 take 50 ms and 32,768 rows of 8,192 take 35 ms (the rows count, not the bytes); 131,072 rows of 2,048 and 262,144 rows of 1,024 both 148 ms. The 65,536 rows as 2 dispatches of 32,768: 33 ms; as 4 of 16,384: 24 ms; as 8 of 8,192: 39 ms. Rows along an inner axis ([4096, 65536] along axis 0): 7.5 ms in one dispatch, 20 ms in bands, so those are not banded. Before and after the bands (the commit before, and this one; the least of 10 runs, since the means moved with the machine's other work):

| Kernel, in ms | [1, 8, 4096, 4096] | [2, 8, 4096, 4096] | [65536, 512] | [262144, 256] | [262144, 128] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `softmax.rows` (forced) | 18.0 to 11.2 | 102 to 22.3 | 11.0 to 2.2 | 34.9 to 7.0 | 11.4 to 2.0 |
| `logSoftmax.rows` (forced) | 14.4 to 10.9 | 58.6 to 22.7 | 6.9 to 1.5 | 19.4 to 4.2 | 6.2 to 1.2 |
| `argMax.rows` | 2.7 to 2.9 | 14.0 to 5.3 | 1.0 to 0.4 | 8.9 to 0.9 | 1.9 to 0.4 |
| `cumulativeSum.rows` | 9.3 to 4.9 | 39.1 to 14.8 | 3.7 to 0.7 | 6.9 to 1.2 | 1.6 to 0.5 |
| `reduceMax.generated` | 0.6 (a workgroup per result) | 1.4 | 0.4 | 8.9 to 1.0 | 2.0 to 0.4 |
| `reduceMean.generated` | 0.6 | 1.4 | 0.4 | 3.5 to 0.9 | 0.2 to 0.3 |
| `variance.groups`, `normalize.groups` (no growth, not changed) | 1.2, 2.6 | 2.5, 8.8 | 0.3, 0.5 | 0.6, 0.8 | 0.5, 0.6 |

**Attention written out, read as the `attention` op by the ONNX import** ([formats.md](../../docs/architecture/formats.md)). The pattern and the op alone, at the U-Net's largest attention (query, key and value [batch, 4096, 8, 40]; scratch scripts on the harness of `large-kernels.mjs` and of `cpu-attention.mjs`):

| | `MatMul`, `Softmax`, `MatMul` | `attention` |
| --- | ---: | ---: |
| `"webgpu"`, one sample | 9.4 ms | 4.1 ms |
| `"webgpu"`, two samples | 13.9 ms | 7.3 ms |
| `"wasm"`, 8 threads, one sample | 1,808 ms | 525 ms |
| `"wasm"`, 1 thread, one sample | 3,982 ms | 3,227 ms |

At heads of 80 and 160 numbers (the U-Net's other self-attentions) and over the text's 77 positions the op is no faster (0.5 to 0.6 ms either way at 1,024 positions): `fusesWell()` keeps those as the nodes.

**The U-Net's prediction** (the ONNX file of step 10, imported from the sources; the median of 7 predictions after the first two, the result read back; the GPU idle but for it):

| | Step 10 (2026-12-14) | The commit before | Now |
| --- | ---: | ---: | ---: |
| A batch of 1 | 0.19 s | 123 ms | 107 ms |
| A batch of 2 | 0.71 s | 230 ms | 194 ms |
| A sampling step: two overlapping calls of a batch of 1 | 0.37 s | 230 ms | 200 ms |
| A sampling step: one call of a batch of 2 | | 227 ms | 195 ms |
| Planned peak (`plan()`) | 2.2 GB | 2.29 GB | 1.22 GB |
| Held on the device after a batch of 1, of 2 | 5.7, 6.9 GB | 5.5, 8.8 GB | 4.4, 5.7 GB |
| The example, 25 steps | 24 s, 0.37 s a step | 21.8 s, 0.26 s a step | 19.8 s, 0.20 s a step |
| `"wasm"`, 8 threads, a batch of 1 (one run each, the machine shared) | | 32 s | 26 s |

By kernel, the GPU's time of a prediction now (timestamp queries, each dispatch a pass of its own; 96 ms at a batch of 1 over 1,260 dispatches, 184 ms at 2 over 1,201): `conv2dBias.split` 27% and 16%, `attention.rows` (the 5 attentions over 4,096 positions) 20% and 19%, `conv2dBias.tiled` 18% and 29%, `dense.tiled` 11% and 13%, `dense.split` 5% and 3%, `matmul.split` 4% and 3%, `matmul.tiled` 3% and 5%, the fused element-wise groups 3%, `normalize.groups` 2% and 3%, `softmax.rows` (17 of the other 27 attentions) 1% and 3%. The commit before: `matmulTransposed.tiled` 15% and `softmax.shared` 11% (the tables' products and softmax), which the op replaced. The convolutions are 45% of a prediction. ONNX Runtime on DirectML takes 0.17 s for a batch of 2 on this GPU (step 10's number, not measured again): 1.1 times as fast, where it was 2.2 times. With another job on the GPU (80% busy before the run), the same sources took 171 and 313 ms and the commit before 201 and 379: the same ratio.

The picture of the example (the default sentence, seed 7, 25 steps) against ONNX Runtime's CPU provider with the same arithmetic: 0.37% of the pixels differ by 1 of 255 (77.2 dB; 0.45% and 76.3 dB before); made with one call of a batch of 2 a step, 0.72% (74.3 dB), which is why the example keeps its two calls. Three runs give the same file. On `"wasm"` the U-Net's result is the same number to every printed digit before and after (the op's CPU kernels do the nodes' arithmetic).

### `"wasm"` beyond one memory: what was left, 2026-12-15

What the several memories had left open ([cpu-backends.md](../../docs/architecture/cpu-backends.md), "Beyond 4 GiB"). The machine above, Node 26.13, in turns with the commit before (the main checkout, whose backends were the same); other work shared the machine on the first of the two days, not during the tables below, but for the browsers' cases, which ran beside the test suites.

**A value larger than a memory** (`wasm-value.mjs`: a Dense kernel of 70,000 × 16,384 float32 weights, 4,375 MB, then relu and a Dense layer of 4; a batch of 2; medians of 3). Before, `"wasm"` refused it (`One value of 4587520000 bytes does not fit a WebAssembly memory`), and `"js"` with more than one thread computed NaN without an error (a typed array of 4 GiB posted to a worker arrives cut to 32 bits of its length: `src/backend/cpu/threads/wide.js`); `"js"` on one thread was right. Now, the same losses and scores to the last bit in all four:

| | Prediction | Training step (SGD) | Held | Kernels a run computed in JavaScript for want of one memory |
| --- | ---: | ---: | ---: | ---: |
| `"wasm"`, 8 threads | 2.04 s | 3.47 s | 8,752 MB | 14 (of 5 predictions and 3 steps) |
| `"js"`, 8 threads | 2.17 s | 11.57 s | 8,751 MB | |
| `"wasm"`, 1 thread | 10.14 s | 14.40 s | 8,752 MB | 14 |
| `"js"`, 1 thread | 11.07 s | 15.88 s | 8,751 MB | |
| `"wasm"`, 8 threads, 60,000 inputs (3,750 MB: it fits a memory) | 0.93 s | 2.50 s | 7,502 MB | 3 (the update: the weight and its gradient are 7.3 GiB together) |

The kernel of 4.4 GiB is computed by `js.dense.rows`; at 3.7 GiB `wasm.dense.simd` takes 0.93 s for six sevenths of the work, so the `"js"` kernel costs about 1.9 times. 140,000 inputs (2,293,760,000 elements) are refused: `Resource "wasm_1" could not allocate 9175040000 bytes.`, cause `One value of 2293760000 elements is more than a "wasm" resource computes outside its WebAssembly memories: at most 2147483647 elements.`

**In the browsers** (`browser-wasm-memory.mjs`, from the sources; Playwright 1.66: Microsoft Edge 159 as Chromium, Firefox 162, WebKit 27.2; memories of their real 4 GiB). What each gives as one buffer, tried at 2, 4, 6, 8, 12, 16 and 32 GiB: an ArrayBuffer, a SharedArrayBuffer and a Float32Array over one of 12 GiB in Edge (16: `RangeError: Array buffer allocation failed`) and of 16 GiB in Firefox (32: `invalid array length`) and WebKit (32: `Out of memory`); every one grows a WebAssembly memory to 4 GiB, shared and not. `large` is `wasm-memory.mjs`'s network of 5 GiB of weights (two memories; the second prediction copies 1 MB between them), `value` the network above predicting (one kernel a prediction in JavaScript); seconds of the second prediction:

| | `large`, 1 thread | `large`, 4 threads | `value`, 1 thread | `value`, 4 threads | 140,000 inputs |
| --- | ---: | ---: | ---: | ---: | --- |
| Edge 159 | 5.29 | 3.71 | 33.11 | 3.41 | `RangeError: Variable "dense_1/kernel" (float32, shape [140000, 16384]: 2293760000 elements) is more than this engine makes the starting values of: Array buffer allocation failed` |
| Firefox 162 | 5.53 | 2.72 | 8.14 | 2.46 | the same, `: invalid array length` |
| WebKit 27.2 | 4.78 | 2.68 | 7.59 | 2.19 | the same, `: Out of memory` |

Every case gives Node's results to the last bit (`large`: the sum 3.0734110418707132; `value`: 0.006310336757451296 and 0.00703717116266489), on a page's main thread, which waits for its workers asynchronously; no page crashed. The first run of these gave zeros in Edge alone, on `"js"` as on `"wasm"`: `Float64Array.prototype.fill` does nothing for 2^28 elements or more there (V8 15.9), so the `Constant` initializer's weights of 2 GiB and more were zeros; `Ones` and `Constant` fill a part at a time now. (Edge's 33 s for `value` on one thread, four times the others', was not looked into: the kernel is `js.dense.rows` on an array of 4.4 GiB, and the test suites ran beside that run; with the weights still zeros it had taken 16.6 s.)

**Updates in place, and placement** (`large.mjs --networks gpt2 --backends wasm --threads 8 --runs 3`, GPT-2 small at a context of 1,024, a batch of 1; two rounds in turns):

| | Training step | Planned peak | Held after | Memories | Copied a step |
| --- | ---: | ---: | ---: | ---: | ---: |
| before | 15,656, 16,084 ms | 3,667 MB | 5,393 MB | 2 | 2,949 MB, 287 kernels |
| variables given their memory before the plan (tried, not kept) | | | 5,091 MB (while training) | 2 | 1,948 MB, 154 kernels |
| the optimizer's updates in place | 16,251, 16,023 ms | 2,574 MB | 4,300 MB | 1 | 0 |
| in place, a batch of 2 | 38 to 51 s (the machine was shared) | | 5,824 MB | 2 | 2,934 MB, 375 kernels (2,873 MB, 176 kernels with the variables first) |

The step's time did not change: the copies were about a quarter of a second of 16. What changed is the memory, 1.1 GB less, which is one memory instead of two. Below 4 GiB the updates in place are a copy of every weight and moment less at every step (`large.mjs --networks resnet50`, a batch of 2, medians of 5 to 7; `wasm-memory.mjs --only cost`, the language model of 4 blocks at a batch of 4, medians of 5; milliseconds, each number a run, in turns):

| | before | after |
| --- | ---: | ---: |
| ResNet-50, training step, 8 threads | 819, 807, 802, 824 | 788, 781, 777, 790 |
| ResNet-50, planned peak; held after | 552 MB; 835 MB | 418 MB; 702 MB |
| ResNet-50, prediction alone (`--predict`), 8 threads | 230, 229, 250 | 229, 227, 229 |
| ResNet-50, prediction after the training steps, 8 threads | 223, 236, 223, 223, 222, 225, 222 | 262, 261, 223, 266, 249, 223, 224 |
| ResNet-50, prediction after the training steps, 1 thread | 1,368, 1,379 | 1,391, 1,342 |
| language model, training step in one memory, 8 threads | 805, 807, 820, 815, 811, 794 | 681, 678, 679, 692, 681, 684 |
| language model, training step in 3 memories of 128 MB, 8 threads | 944, 967, 953, 843, 839, 842 | 723, 719, 726, 720, 735, 772 |
| language model, copied a step in 3 memories | 406 MB, 189 kernels | 362 MB, 174 kernels |
| language model, training step in one memory, 1 thread | 3,927, 3,951, 3,900 | 3,491, 3,507, 4,838 |
| language model, training step in 3 memories, 1 thread | 3,973, 3,968, 3,979 | 3,624, 3,643, 3,616 |

A prediction on 8 threads after training steps in the same process took 250 to 266 ms in four of seven runs after the change and in none of seven before; alone it takes what it took, and on one thread too. Nothing a prediction runs was changed (it assigns nothing), and one run's median falls on either side: it was not explained, and is noted here as seen. (On this processor, of fast and slow cores, a training step on one thread is itself 4.3 or 5.1 to 5.7 s from run to run, in both trees.)

**A token of GPT-2 small's decoding pass** on `"wasm"` (the example's network with random weights, the decoding pass of `generation: true`; the median of 30 tokens after a prompt of 8; the same scores to the last bit before and after), since the products of attention's decomposition read their transposes in place (`wasm.matmulTransposed.simd` for a batch of products, where `js.matmulTransposed.rows` made both transposes first):

| Context | Threads | before | after |
| ---: | ---: | ---: | ---: |
| 1,024 | 8 | 174.2 ms | 80.0 ms |
| 1,024 | 1 | 233.5 ms | 126.9 ms |
| 256 | 8 | 75.5 ms | 45.2 ms |
| 256 | 1 | 123.6 ms | 90.1 ms |

`generation.mjs` (shakespeare's network, whose heads of 16 numbers run the attention kernel, not the decomposition) did not change: at a context of 1,024 on one thread a step of the decoding pass took 0.99 and 0.93 ms before and 0.94 and 0.94 ms after, `predict()` 134 and 136 ms before and 152 and 134 after.

### `"vulkan"` on the GPU, 2026-12-15

`2026-12-15-vulkan-gpu.json` (`compare.mjs --devices gpu --runs 5`) and `2026-12-15-vulkan-inference-gpu.json` (`inference.mjs --devices gpu`), at the end of step 4 of [the Vulkan plan](../../docs/plans/2026-12-15-vulkan-backend.md), on the machine above (NVIDIA's driver 621.01, Node 26.13), whose findings say how each number came about. Milliseconds per training step and per prediction (batch 1, then the benchmark's):

| Benchmark | Step: `"vulkan"` | `"webgpu"` | PyTorch (CUDA) | Prediction: `"vulkan"` | `"webgpu"` | PyTorch (CUDA) | ONNX Runtime (CUDA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 0.55 | 0.78 | 1.14 | 0.106, 0.138 | 0.157, 0.203 | 0.100, 0.145 | 0.069, 0.100 |
| `mnist-cnn` | 0.82 | 0.87 | 1.59 | 0.151, 0.306 | 0.204, 0.415 | 0.248, 0.368 | 0.124, 0.272 |
| `fashion-mnist` | 0.55 | 0.69 | 1.29 | 0.112, 0.145 | 0.145, 0.219 | 0.102, 0.170 | 0.056, 0.167 |
| `cifar10` | 1.02 | 1.21 | 1.56 | 0.129, 0.297 | 0.212, 0.385 | 0.169, 0.296 | 0.068, 0.205 |
| `cifar10-cnn` | 1.31 | 1.31 | 1.84 | 0.158, 0.534 | 0.227, 0.640 | 0.461, 0.619 | 0.161, 0.431 |
| `cifar100` | 0.94 | 1.14 | 1.54 | 0.130, 0.324 | 0.202, 0.439 | 0.175, 0.275 | 0.064, 0.223 |
| `california-housing` | 0.29 | 0.47 | 1.22 | 0.110, 0.100 | 0.158, 0.162 | 0.156, 0.175 | 0.068, 0.078 |
| `shakespeare` | 2.22 | 2.25 | 4.37 | 0.364, 1.018 | 0.414, 1.417 | 0.692, 1.067 | 0.368, 0.589 |

The large networks (`large.mjs --networks resnet50,gpt2 --backends webgpu,vulkan --runs 5`, `large_reference.py --devices cuda`), in milliseconds:

| | Training step | Prediction | First step | Planned peak |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16, `"vulkan"` | 89.2 | 16.3 | 2.7 s | 3,062 MB |
| ResNet-50, `"webgpu"` | 92.4 | 16.8 | 4.4 s | 3,507 MB |
| ResNet-50, PyTorch (CUDA; in float32, TF32 off) | 36.4 (43.5) | 11.4 (13.6) | | |
| GPT-2 small, batch 4, `"vulkan"` | 326.7 | 246.7 | 6.0 s | 8,140 MB |
| GPT-2 small, `"webgpu"` | 333.9 | 280.3 | 6.7 s | 8,091 MB |
| GPT-2 small, PyTorch (CUDA) | 197.4 | 60.8 | | |

Our predictions bring the scores into host memory, which for GPT-2 is 823 MB and most of the time (the GPU's work is 78 ms on `"vulkan"`); PyTorch's leave them on the GPU.

### `"cuda"` on the GPU, 2026-12-16

`2026-12-16-cuda-gpu.json` (`compare.mjs --devices gpu --runs 5 --frameworks gradweaver,pytorch`) and `2026-12-16-cuda-inference-gpu.json` (`inference.mjs --devices gpu --frameworks gradweaver,pytorch,onnxruntime`), at the end of step 4 of [the CUDA plan](../../docs/plans/2026-12-15-cuda-backend.md), on the machine above (NVIDIA's driver 621.01, CUDA 13.5, Node 26.13), whose findings say how each number came about. Milliseconds per training step and per prediction (batch 1, then the benchmark's):

| Benchmark | Step: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch (CUDA) | Prediction: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch (CUDA) | ONNX Runtime (CUDA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 0.54 | 0.59 | 0.70 | 1.30 | 0.062, 0.117 | 0.115, 0.148 | 0.165, 0.200 | 0.121, 0.156 | 0.069, 0.100 |
| `mnist-cnn` | 0.81 | 0.80 | 0.89 | 1.63 | 0.060, 0.225 | 0.150, 0.301 | 0.218, 0.405 | 0.323, 0.412 | 0.124, 0.271 |
| `fashion-mnist` | 0.46 | 0.50 | 0.64 | 1.17 | 0.076, 0.115 | 0.111, 0.144 | 0.155, 0.209 | 0.102, 0.169 | 0.058, 0.096 |
| `cifar10` | 0.81 | 0.98 | 1.09 | 1.45 | 0.084, 0.245 | 0.133, 0.290 | 0.211, 0.382 | 0.192, 0.298 | 0.068, 0.202 |
| `cifar10-cnn` | 1.33 | 1.30 | 1.29 | 1.90 | 0.068, 0.434 | 0.168, 0.523 | 0.212, 0.635 | 0.324, 0.598 | 0.168, 0.425 |
| `cifar100` | 1.00 | 0.92 | 1.09 | 1.31 | 0.097, 0.276 | 0.136, 0.333 | 0.221, 0.439 | 0.189, 0.292 | 0.085, 0.210 |
| `california-housing` | 0.22 | 0.29 | 0.43 | 1.29 | 0.054, 0.054 | 0.116, 0.106 | 0.162, 0.168 | 0.176, 0.131 | 0.068, 0.071 |
| `shakespeare` | 2.08 | 2.20 | 2.25 | 4.26 | 0.185, 0.986 | 0.371, 1.024 | 0.399, 1.446 | 1.087, 1.327 | 0.360, 0.608 |

The large networks (`large.mjs --backends cuda,vulkan,webgpu --runs 5`; PyTorch's from the section above, of the day before), in milliseconds:

| | Training step | Prediction | First step | Planned peak |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16, `"cuda"` | 80.7 | 15.1 | 7.3 s | 3,062 MB |
| ResNet-50, `"vulkan"` | 84.2 | 16.1 | 4.6 s | 3,062 MB |
| ResNet-50, `"webgpu"` | 85.7 | 16.6 | 5.5 s | 3,507 MB |
| ResNet-50, PyTorch (CUDA; in float32, TF32 off) | 36.4 (43.5) | 11.4 (13.6) | | |
| GPT-2 small, batch 4, `"cuda"` | 335.0 | 237.9 | 6.9 s | 8,140 MB |
| GPT-2 small, `"vulkan"` | 312.5 | 236.2 | 6.3 s | 8,140 MB |
| GPT-2 small, `"webgpu"` | 325.8 | 283.0 | 6.8 s | 8,091 MB |
| GPT-2 small, PyTorch (CUDA) | 197.4 | 60.8 | | |

### The first release, 2026-12-16

`2026-12-16-release-gpu.json` (`compare.mjs --devices gpu --runs 5`), `2026-12-16-release-cpu.json` (`compare.mjs --devices cpu --steps 30 --runs 3 --threads 8`) and `2026-12-16-release-inference.json` (`inference.mjs --threads 8`): every framework on the machine above (NVIDIA's driver 621.01, Node 26.13; PyTorch 2.14.1, TensorFlow 2.22.0 with Keras 3.16, TensorFlow.js 4.22.0, ONNX Runtime 1.32.0), at the commit of the CUDA plan's step 8 with the release's changes (no change to `src/` beyond it), the machine otherwise idle. The website's speed comparison (`docs/website/pages/docs/comparison.html`) showed them, generated from these files, until [the goal measured](#the-goal-measured-2026-12-22) replaced them. TensorFlow has no GPU on native Windows; TensorFlow.js's CPU backend does not run the convolutional networks, and its layers not the Transformer.

### Large networks beside PyTorch's precisions, 2026-12-16

`large.mjs --networks resnet50,gpt2 --backends cuda,vulkan,webgpu --runs 5`, and `large_reference.py --devices cuda --runs 10` with each `--precision`, one after another on the machine above, otherwise idle (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1 with CUDA 13.0; at the commit of the CUDA plan's step 8). Milliseconds per training step and per prediction of the batch; PyTorch's eager, without `torch.compile` (no Triton on this Windows). `float32` is TF32 off, the arithmetic of GradWeaver's backends; `default` PyTorch's own (TF32 in cuDNN's convolutions); `tf32` TF32 everywhere; `bf16` mixed precision (autocast to bfloat16, on tensor cores), as large trainings run; the last two with `cudnn.benchmark`.

| | `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch `float32` | `default` | `tf32` | `bf16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16, a training step | 82.2 | 85.1 | 86.7 | 42.0 | 34.5 | 33.6 | 23.7 |
| ResNet-50, a prediction | 15.4 | 16.2 | 17.1 | 13.3 | 11.2 | 10.8 | 7.2 |
| GPT-2 small, batch 4 of 1,024 tokens, a training step | 338.8 | 317.2 | 325.5 | 195.5 | 196.5 | 161.1 | 89.6 |
| GPT-2 small, a prediction | 240.8 | 238.8 | 283.0 | 59.7 | 59.8 | 44.1 | 23.0 |

Against the same arithmetic (`float32`), GradWeaver's fastest backend takes 1.96 times PyTorch's training step on ResNet-50 and 1.62 times on GPT-2 small; against mixed precision, as such networks are trained, 3.5 times on both. The first part is the float32 kernels' speed (cuBLAS and cuDNN beside ours); the second is the tensor cores, which no GradWeaver backend uses yet. A GPT-2 prediction of GradWeaver's brings the 823 MB of scores to the host, which PyTorch's leaves on the GPU (the GPU's work of it was 78 ms on `"vulkan"`, `webgpu-profile.mjs`).

### The large networks beside PyTorch, step by step, 2026-12-16

Step 1 of [the plan to be faster than PyTorch](../../docs/plans/done/2026-12-16-faster-than-pytorch.md), which has the findings. On the machine above, every measurement after two seconds of the same work, so that the GPU has its clocks (from cold, a median of ten steps was up to 1.7 times too long; `large_reference.py` warms up so since). Some seconds after a process has compiled its steps on `"vulkan"` (six, where it compiled one), NVIDIA's driver on Windows stalls the GPU once: for half a second its work runs up to 9 times as slow, then 5 and 2 times, and `nvidia-smi` hangs meanwhile; `"cuda"` has no such stall, and in 40 seconds of the same work it did not come again. It made a prediction measured then take 23 to 79 ms where it takes 13, so `large-profile.mjs` now runs each kind once, then the first for eight seconds, before it measures. It is the driver recompiling the shaders it sees most: a second or two after it, the driver appends a few kilobytes of compiled code to its shader cache (`%LOCALAPPDATA%/NVIDIA/GLCache`) though the process compiles nothing new, and ResNet-50's evaluation takes 12.40 ms of GPU where it took 12.55; `__GL_SHADER_DISK_CACHE=0` does not stop it on Windows. GPU time a step, milliseconds (`large-profile.mjs`; PyTorch's `large_reference.py`, which syncs, so its numbers are its steps by the clock):

| | `"vulkan"` | `"cuda"` | PyTorch float32 | TF32 | bfloat16 | bfloat16, `--guide` | bfloat16, `torch.compile` (WSL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50, a training step | 72.6 | 80.4 | 42.1 | 34.2 | 25.2 | 19.9 | 17.7 |
| ResNet-50, an evaluation | 14.9 | 15.1 | 13.8 | 11.3 | 7.6 | 6.4 | 4.5 |
| GPT-2 small, a training step | 321.5 | 340.3 | 197.3 | 162.4 | 88.9 | 81.5 | 81.9 |
| GPT-2 small, an evaluation | 86.8 | 89.0 | 63.5 | 48.1 | 26.5 | 26.6 | 23.7 |

The products and convolutions of a training step one at a time (`large-products.mjs`, `2026-12-16-large-products.json`), milliseconds for all of them together (TFLOPS):

| | `"vulkan"` | `"cuda"` | PyTorch float32 | TF32 | bfloat16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 small's 219 products | 199.3 (15.2) | 206.7 (14.7) | 137.9 (22.0) | 96.1 (31.6) | 50.5 (60.1) |
| ResNet-50's 161 convolutions | 35.7 (10.9) | 40.7 (9.5) | 25.5 (15.3) | 18.3 (21.2) | 9.9 (39.1) |

Square products on the matrix units (`matrix-products.mjs`, 2026-12-16; step 4 of [the plan](../../docs/plans/done/2026-12-16-faster-than-pytorch.md)), on the machine above: milliseconds a product (TFLOPS), and the kernel. bfloat16 and float16 run `matmul`'s kernel of cooperative matrices (`src/backend/vulkan/kernels/matrix-product.js`), written as `mma.sync` on `"cuda"`; float32 the tiled kernel.

| n | 1,024 | 2,048 | 4,096 | 8,192 |
| --- | ---: | ---: | ---: | ---: |
| `"vulkan"` bfloat16 | 0.061 (35.4) | 0.301 (57.1) | 1.995 (68.9) | 19.302 (57.0) |
| `"vulkan"` float16 | 0.054 (39.8) | 0.293 (58.7) | 2.006 (68.5) | 19.507 (56.4) |
| `"vulkan"` float32 | 0.171 (12.6) | 1.141 (15.1) | 7.648 (18.0) | 59.298 (18.5) |
| `"cuda"` bfloat16 | 0.083 (25.8) | 0.415 (41.4) | 2.270 (60.6) | 19.581 (56.2) |
| `"cuda"` float16 | 0.092 (23.4) | 0.396 (43.4) | 2.251 (61.1) | 20.382 (53.9) |
| PyTorch float32 | 0.109 (19.6) | 0.735 (23.4) | 5.262 (26.1) | 40.238 (27.3) |
| PyTorch TF32 | 0.080 (26.8) | 0.572 (30.0) | 3.908 (35.2) | 27.564 (39.9) |
| PyTorch bfloat16 | 0.039 (54.9) | 0.254 (67.6) | 1.959 (70.2) | 14.075 (78.1) |

### Split sums in one pass, 2026-12-17

`kernels/split-sums.mjs` on the RTX 3090 (µs a kernel, its passes dispatched back to back, by the clock; [the plan's record](../../docs/plans/done/2026-12-17-rest-of-the-gap.md#step-1-split-sums-in-one-pass-what-was-found-2026-12-17)): the statistics of ResNet-50's batch normalizations at batch 16, x of bfloat16, in two passes (the variance three) and in one, the last workgroup adding up in one level or two.

| x | variance, `"vulkan"` | variance, `"cuda"` | mean, `"vulkan"` | mean, `"cuda"` |
| --- | ---: | ---: | ---: | ---: |
| 16 × 112 × 112 × 64 | 43.0, 39.4 | 46.7, 47.5 | 39.2, 36.3 | 35.4, 35.9 |
| 16 × 56 × 56 × 64 | 19.3, 15.5 | 17.6, 18.6 | 14.6, 11.7 | 10.2, 9.4 |
| 16 × 56 × 56 × 256 | 42.8, 38.3 | 43.5, 42.6 | 38.0, 35.9 | 33.7, 35.6 |
| 16 × 28 × 28 × 128 | 15.1, 11.5 | 10.8, 11.0 | 10.3, 8.5 | 5.4, 5.6 |
| 16 × 28 × 28 × 512 | 29.5, 23.7 | 28.4, 24.6 | 23.2, 21.7 | 19.2, 19.1 |
| 16 × 14 × 14 × 256 | 13.8, 9.5 | 9.4, 8.2 | 9.3, 7.8 | 4.2, 4.9 |
| 16 × 14 × 14 × 1024 | 21.8, 13.2 | 24.0, 14.5 | 12.4, 10.1 | 7.3, 7.2 |
| 16 × 7 × 7 × 512 | 14.3, 8.7 | 10.4, 6.6 | 8.4, 7.2 | 3.4, 4.5 |
| 16 × 7 × 7 × 2048 | 20.3, 8.8 | 26.5, 8.5 | 9.2, 7.0 | 3.9, 4.9 |
| every shape | 219.9, 168.5 | 217.4, 182.2 | 164.6, 146.3 | 122.8, 127.0 |

On `"cuda"`, whose launches in a CUDA graph cost about 1 µs, the sums of one pass do not pay, and its target takes one pass for the variance alone (`onePassSaves`). The steps by the clock (`large/large-clock.mjs`), two passes against one, three rounds alternated: ResNet-50 21.67 ms to 21.14 on `"vulkan"`, 21.36 to 21.15 on `"cuda"`; GPT-2 88.18 to 87.95 on `"vulkan"`, 85.62 to 85.87 on `"cuda"` with its sums in one pass too.

### The backends hardened, 2026-12-20

`2026-12-20-hardened-gpu.json` (`compare.mjs --devices gpu --runs 5 --frameworks gradweaver,pytorch`, against `2026-12-16-release-gpu.json`), at the end of [hardening the backends](../../docs/plans/done/2026-12-18-hardening-the-backends.md), on the machine above (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1). Milliseconds per training step:

| Benchmark | `"webgpu"` | `"vulkan"` | `"cuda"` | PyTorch (CUDA) |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 0.71 | 0.56 | 0.51 | 1.00 |
| `mnist-cnn` | 0.87 | 0.85 | 1.01 | 1.49 |
| `fashion-mnist` | 0.60 | 0.47 | 0.47 | 1.21 |
| `cifar10` | 1.28 | 0.98 | 0.91 | 1.45 |
| `cifar10-cnn` | 1.38 | 1.37 | 1.47 | 1.75 |
| `cifar100` | 1.17 | 0.89 | 0.97 | 1.43 |
| `california-housing` | 0.43 | 0.28 | 0.25 | 1.15 |
| `shakespeare` | 2.20 | 2.13 | 1.99 | 3.79 |

Every GPU backend trains every benchmark faster than PyTorch. Since the release the convolutional networks are slower on `"cuda"` (`mnist-cnn` 0.81 to 1.01 ms, `cifar10-cnn` 1.33 to 1.47), and so they were before the plan: the commit before it, run back to back with this one, takes the same time (the plan's step 8).

The large networks by the clock (`large/large-clock.mjs`, and `--precision none`), in milliseconds:

| | bfloat16, `"cuda"` | bfloat16, `"vulkan"` | float32, `"cuda"` | float32, `"vulkan"` |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16, a training step | 22.1 | 21.9 | 61.3 | 49.4 |
| ResNet-50, a prediction | 5.6 | 6.0 | 17.9 | 15.1 |
| GPT-2 small, batch 4, a training step | 91.2 | 94.9 | 354 | 335 |
| GPT-2 small, a prediction | 26.5 | 27.9 | 97.4 | 563 (a slow phase) |

6 to 12% above those of the evening of 2026-12-17 ([the rest of the gap](../../docs/plans/done/2026-12-17-rest-of-the-gap.md), step 6), and the same as the commit before the plan the same hour: the GPU measures slower that day. On `"vulkan"`, GPT-2 small slows down for seconds at a time from about 15 to 40 s into a run (the plan's step 6, its open question 7): the float32 prediction of 563 ms fell in such a phase.

### The model zoo, 2026-12-20

`2026-12-20-zoo.json` (`zoo/zoo.mjs`) and `2026-12-20-zoo-browser.json` (`zoo/zoo-browser.mjs --backends webgpu,wasm`), [the model zoo's](../../docs/plans/done/2026-12-20-model-zoo.md) step 2, on the machine above (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1, Chromium 159), at commit `f7b69a0e`. ResNet-18 as torchvision builds it, on images of 32 × 32 in batches of 128, milliseconds:

| | float32, a step | float32, a prediction | bfloat16, a step | bfloat16, a prediction |
| --- | ---: | ---: | ---: | ---: |
| `"cuda"` | 5.65 | 1.56 | 3.11 | 0.88 |
| `"vulkan"` | 5.69 | 1.76 | 3.54 | 1.33 |
| `"webgpu"` in Node (Dawn) | 5.57 | 2.02 | 5.91 | 2.40 |
| `"webgpu"` in Chromium | 5.57 | 1.93 | | |
| PyTorch (CUDA) | 7.02 | 2.78 | 7.24 | 2.75 |

- Every GPU backend trains ResNet-18 1.23 to 1.26 times as fast as PyTorch in float32, and predicts 1.4 to 1.8 times as fast.
- In bfloat16 `"cuda"` takes 2.3 times less time a step and `"vulkan"` 2.0, on the matrix units. PyTorch's bfloat16 step is no faster than its float32 step at this size: autocast casts every weight in every step, and its step waits on launching kernels from Python. It varies from run to run (9.5 ms in a run before this one, 22 in a short one).
- `"webgpu"` has no matrix units, so its bfloat16 is no faster than its float32. In Chromium it takes the time it takes in Node.
- On the CPU, 8 threads, a batch of 32: `"wasm"` takes 119.7 ms a step and 30.2 a prediction, PyTorch 114.4 and 10.9. It trains as fast as PyTorch but predicts 2.8 times as slowly; in Chromium, 121.4 and 31.6.

### The zoo's mobile networks, 2026-12-20

`2026-12-20-zoo-mobile.json` (`zoo/zoo.mjs mobilenet-v3-small efficientnet-b0`) and `2026-12-20-zoo-mobile-browser.json` (`zoo-browser.mjs`), the zoo's step 3, on the machine above. Images of ImageNet's 224 × 224, a training step in milliseconds (a prediction after the slash):

| | MobileNetV3-Small, batch 128 | EfficientNet-B0, batch 64 |
| --- | ---: | ---: |
| `"cuda"`, float32 | 121.2 / 11.0 | 309.0 / 26.1 |
| `"vulkan"`, float32 | 120.6 / 10.1 | 316.3 / 22.5 |
| `"webgpu"` in Node, float32 | 109.5 / 10.9 | 278.6 / 24.1 |
| `"webgpu"` in Chromium, float32 | 109.8 / 10.8 | 288.8 / 23.8 |
| PyTorch (CUDA), float32 | 36.6 / 8.5 | 87.4 / 21.4 |
| `"cuda"`, bfloat16 | 70.7 / 8.9 | 191.1 / 18.7 |
| `"vulkan"`, bfloat16 | 70.8 / 8.4 | 205.0 / 17.1 |
| PyTorch (CUDA), bfloat16 | 30.7 / 6.7 | 61.2 / 14.1 |

- PyTorch trains both 3.0 to 3.6 times as fast in float32, and 2.3 to 3.3 times in bfloat16 on `"cuda"` and `"vulkan"`. Its predictions are 1.1 to 1.3 times as fast.
- Most of the gap is the depthwise convolutions' kernel gradient, which runs directly (`conv2dKernelGradient.direct`): an invocation per weight, each summing over the whole batch and image. That is 76 of 119 ms of GPU in MobileNetV3's step on `"cuda"`, and 216 of 315 in EfficientNet's.
- On the CPU (8 threads, batches of 8 and 4), `"wasm"` takes 148 and 405 ms a step against PyTorch's 58 and 174.

### The zoo's BERT, 2026-12-20

`2026-12-20-zoo-bert.json` (`zoo/zoo.mjs bert-base`) and `2026-12-20-zoo-bert-browser.json`, the zoo's step 4: BERT-base classifying texts of 128 tokens (16 of them padding), batch 32, beside transformers' with PyTorch's scaled dot-product attention. Milliseconds a training step / a prediction:

| | float32 | bfloat16 |
| --- | ---: | ---: |
| `"cuda"` | 201.2 / 63.4 | 67.4 / 19.4 |
| `"vulkan"` | 190.8 / 61.0 | 68.6 / 19.7 |
| `"webgpu"` in Node (Dawn) | 190.7 / 62.6 | 198.6 / 67.6 |
| `"webgpu"` in Chromium | 194.0 / 62.7 | |
| PyTorch (CUDA) | 143.9 / 46.5 | 67.0 / 19.9 |

- In bfloat16, `"cuda"` and `"vulkan"` train and predict at PyTorch's pace.
- In float32 they take 1.33 to 1.40 times as long, the float32 products that the faster-than-PyTorch plan tracks.
- On the CPU (8 threads, batch 2), `"wasm"` takes 2.1 s a step against PyTorch's 0.52.

### The zoo's language models, 2026-12-20

`2026-12-20-zoo-language.json` (`zoo/zoo.mjs gpt2 smollm-135m`) and `2026-12-20-zoo-language-browser.json` (`zoo-browser.mjs gpt2 smollm-135m`), the zoo's step 5: GPT-2 small and SmolLM-135M learning texts of 256 tokens in batches of 8 with AdamW, beside transformers' 5.27.1 with PyTorch's scaled dot-product attention. Milliseconds a training step / a prediction:

| | GPT-2 small | SmolLM-135M |
| --- | ---: | ---: |
| `"cuda"`, float32 | 140.1 / 44.1 | 191.7 / 62.9 |
| `"vulkan"`, float32 | 136.2 / 49.0 | 182.8 / 70.4 |
| `"webgpu"` in Node, float32 | 140.9 / 44.9 | 185.5 / 64.2 |
| `"webgpu"` in Chromium, float32 | 148.1 / 47.5 | 201.3 / 66.4 |
| PyTorch (CUDA), float32 | 115.4 / 35.5 | 156.6 / 44.6 |
| `"cuda"`, bfloat16 | 47.7 / 13.6 | 67.2 / 20.0 |
| `"vulkan"`, bfloat16 | 49.8 / 14.7 | 71.9 / 23.6 |
| `"webgpu"` in Node, bfloat16 | 144.7 / 47.4 | 192.1 / 68.4 |
| PyTorch (CUDA), bfloat16 | 74.5 / 20.9 | 97.6 / 27.3 |

- In bfloat16, `"cuda"` and `"vulkan"` train GPT-2 1.50 to 1.56 times as fast as transformers' and SmolLM 1.36 to 1.45 times, and predict 1.16 to 1.54 times as fast.
- In float32 they take 1.17 to 1.22 times as long, the float32 products as in BERT's.
- On the CPU (8 threads, batch 1), `"wasm"` takes 3.8 and 3.9 s a step against PyTorch's 0.57 and 0.69.

### The zoo's ConvNeXt and DeiT, 2026-12-20

`2026-12-20-zoo-vision.json` (`zoo/zoo.mjs convnext-tiny deit-tiny`) and `2026-12-20-zoo-vision-browser.json` (`zoo-browser.mjs convnext-tiny deit-tiny`), the zoo's step 6: ConvNeXt-Tiny and DeiT-tiny on ImageNet's 224 × 224 with AdamW, beside torchvision's and transformers' (with PyTorch's scaled dot-product attention). Milliseconds a training step / a prediction:

| | ConvNeXt-Tiny, batch 64 | DeiT-tiny, batch 128 |
| --- | ---: | ---: |
| `"cuda"`, float32 | 987.1 / 63.0 | 153.0 / 51.8 |
| `"vulkan"`, float32 | 1098.7 / 60.0 | 151.2 / 623.1 |
| `"webgpu"` in Node, float32 | 942.5 / 63.0 | 138.8 / 51.3 |
| `"webgpu"` in Chromium, float32 | 839.0 / 66.0 | 146.5 / 53.9 |
| PyTorch (CUDA), float32 | 225.7 / 56.7 | 114.1 / 41.8 |
| `"cuda"`, bfloat16 | 580.1 / 40.0 | 72.9 / 18.0 |
| `"vulkan"`, bfloat16 | 640.7 / 36.2 | 70.1 / 17.1 |
| PyTorch (CUDA), bfloat16 | 80.1 / 25.6 | 53.1 / 15.8 |

- ConvNeXt-Tiny trains 4.4 to 4.9 times as long as PyTorch in float32, 7.2 to 8.0 times in bfloat16. The depthwise convolutions' kernel gradient (`conv2dKernelGradient.direct`) is 820 of the 1,052 ms of GPU of a float32 step on `"cuda"` (`large-profile.mjs`'s count, on the zoo's network); without it, the step would take about PyTorch's time.
- DeiT-tiny takes 1.22 to 1.37 times as long as PyTorch to train. `"vulkan"`'s float32 prediction of it took 623 ms in this run and 91 ms timed alone: NVIDIA's Vulkan driver's slow phases.
- On the CPU (8 threads, batches of 2 and 4), `"wasm"` takes 917 and 555 ms a step against PyTorch's 174 and 88.

### The zoo's U-Net, 2026-12-20

`2026-12-20-zoo-unet.json` (`zoo/zoo.mjs unet`) and `2026-12-20-zoo-unet-browser.json`, the zoo's step 7: the U-Net of `tests/zoo/python/segmentation.py` (widths 32 to 512) segmenting made-up images of 128 × 128 into 3 classes, batch 16, with cross-entropy and the Dice loss and AdamW. Milliseconds a training step / a prediction:

| | float32 | bfloat16 |
| --- | ---: | ---: |
| `"cuda"` | 43.5 / 13.8 | 14.5 / 4.3 |
| `"vulkan"` | 39.7 / 13.3 | 13.9 / 4.3 |
| `"webgpu"` in Node | 40.4 / 13.1 | 41.2 / 13.7 |
| `"webgpu"` in Chromium | 40.9 / 13.3 | |
| PyTorch (CUDA) | 22.7 / 6.7 | 16.6 / 4.5 |

- In bfloat16, `"cuda"` and `"vulkan"` train 1.14 to 1.20 times as fast as PyTorch, and predict as fast.
- In float32 they take 1.75 to 1.92 times as long: the convolutions are 82% of the step on `"cuda"`, at 8 TFLOPS (22% of float32's peak), few channels of large images.
- On the CPU (8 threads, batch 2), `"wasm"` takes 409 ms a step against PyTorch's 123.

### The zoo's sequences, 2026-12-20

`2026-12-20-zoo-sequences.json` (`zoo/zoo.mjs lstm gru tcn`), the zoo's step 8: an LSTM and a GRU of 64 units and a temporal convolutional network (6 levels of 32) forecasting from made-up series of 200 steps of 5 values, batch 32, with the mean squared error and AdamW, beside torch.nn's (cuDNN's LSTM and GRU). Milliseconds a training step / a prediction:

| | LSTM | GRU | TCN |
| --- | ---: | ---: | ---: |
| `"cuda"`, float32 | 6.75 / 2.84 | 7.14 / 3.06 | 1.58 / 0.30 |
| `"vulkan"`, float32 | 11.18 / 4.78 | 11.19 / 4.10 | 1.28 / 0.51 |
| `"webgpu"`, float32 | 15.68 / 9.10 | 16.31 / 9.66 | 1.72 / 0.58 |
| PyTorch (CUDA), float32 | 1.15 / 0.28 | 1.38 / 0.24 | 4.61 / 1.50 |
| `"cuda"`, bfloat16 | 8.17 / 3.05 | 9.29 / 3.83 | 0.69 / 0.23 |
| PyTorch (CUDA), bfloat16 | 2.02 / 0.62 | 2.01 / 0.59 | 6.95 / 1.41 |
| `"wasm"` (8 threads) | 76.6 / 35.2 | 62.0 / 26.0 | 18.6 / 5.2 |
| PyTorch (CPU, 8 threads) | 53.8 / 2.2 | 75.9 / 6.0 | 13.2 / 4.0 |

- The LSTM and the GRU, unrolled (each step ops of the model), train 5 to 14 times slower than cuDNN on the GPUs: 200 steps of small dispatches, where cuDNN runs a recurrent layer as one kernel.
- The TCN trains 2.7 to 10 times as fast as PyTorch on the GPUs, whose small convolutions wait on their launches.

### The zoo's graph networks, 2026-12-20

`2026-12-20-zoo-graphs.json` (`zoo/zoo.mjs gcn gat`), the zoo's step 9: a graph convolutional network (16 hidden) and a graph attention network (8 heads of 8) on a made-up graph of Cora's size (2,708 nodes of 1,433 features, each linked three ways and to itself), the graph one sample, with AdamW, beside the same written in torch (`tests/zoo/python/graphs.py`). Milliseconds a training step / a prediction:

| | GCN | GAT |
| --- | ---: | ---: |
| `"cuda"`, float32 | 10.11 / 3.56 | 21.62 / 6.26 |
| `"vulkan"`, float32 | 8.02 / 3.49 | 19.57 / 6.11 |
| `"webgpu"`, float32 | 8.17 / 3.22 | 17.40 / 5.53 |
| PyTorch (CUDA), float32 | 1.33 / 0.29 | 3.15 / 0.83 |
| `"wasm"` (8 threads) | 11.55 / 4.37 | 35.31 / 13.91 |
| PyTorch (CPU, 8 threads) | 6.54 / 2.87 | 36.83 / 9.10 |

- On the GPUs GradWeaver takes 5 to 8 times PyTorch's time: the sums by index (`indexAdd.listed`) are 89% of the GCN's step on `"cuda"`, 3.4 ms of its 3.5 ms prediction (two sums of 19,000 rows).

### The zoo's small networks, 2026-12-20

`2026-12-20-zoo-tables.json` (`zoo/zoo.mjs adult-mlp two-tower`), the zoo's step 10: a small step's fixed cost. An MLP of Adult's table (6 numbers, 8 embedded categories, two layers of 64; batch 256) and a two-tower recommender of MovieLens 100K's users and films (embeddings of 32, towers of 64 and 32; batch 512), made-up rows, with AdamW. Milliseconds a training step / a prediction:

| | MLP of a table | two towers |
| --- | ---: | ---: |
| `"cuda"`, float32 | 1.85 / 0.11 | 1.28 / 0.05 |
| `"vulkan"`, float32 | 2.10 / 0.22 | 1.38 / 0.13 |
| `"webgpu"`, float32 | 2.28 / 0.40 | 1.63 / 0.25 |
| PyTorch (CUDA), float32 | 2.06 / 0.30 | 1.13 / 0.20 |
| `"wasm"` (8 threads) | 2.37 / 0.15 | 2.19 / 0.23 |
| PyTorch (CPU, 8 threads) | 1.16 / 0.14 | 1.03 / 0.15 |

- On the GPUs a small step costs about what PyTorch's does; predictions are faster. On the CPU, `"wasm"`'s step costs about twice PyTorch's.

### The zoo's translator, 2026-12-20

`2026-12-20-zoo-translator.json` (`zoo/zoo.mjs translator`), the zoo's step 11: torch.nn.Transformer of width 256, 8 heads and 3 layers each side, vocabularies of 8,000, made-up pairs of 32 tokens, batch 64, with cross-entropy and label smoothing and AdamW. Milliseconds a training step / a prediction:

| | float32 | bfloat16 |
| --- | ---: | ---: |
| `"cuda"` | 16.49 / 4.09 | 9.14 / 2.26 |
| `"vulkan"` | 16.36 / 4.75 | 10.04 / 3.20 |
| `"webgpu"` | 18.73 / 5.69 | 20.40 / 7.29 |
| PyTorch (CUDA) | 13.84 / 4.98 | 15.49 / 5.60 |

- In bfloat16 `"cuda"` and `"vulkan"` train 1.54 to 1.69 times as fast as PyTorch; in float32 they take 1.18 times as long.
- On the CPU (8 threads, batch 4), `"wasm"` takes 107 ms a step against PyTorch's 39.

### The zoo's DQN, 2026-12-21

`2026-12-21-zoo-dqn.json` (`zoo/zoo.mjs dqn q-act`), the zoo's step 12: DQN's learning step (its temporal-difference error on 64 made-up transitions of a cart-pole, Huber's loss, AdamW) and the Q-network alone on one state, as an agent's loop asks it a step (its prediction; its step a step of one). Milliseconds a training step / a prediction:

| | DQN, batch 64 | Q-network, one state |
| --- | ---: | ---: |
| `"cuda"`, float32 | 0.27 / 0.06 | 0.07 / 0.04 |
| `"vulkan"`, float32 | 0.40 / 0.16 | 0.15 / 0.11 |
| `"webgpu"`, float32 | 0.52 / 0.30 | 0.25 / 0.31 |
| PyTorch (CUDA), float32 | 1.52 / 0.33 | 0.97 / 0.10 |
| `"wasm"` (8 threads) | 0.46 / 0.20 | 0.15 / 0.01 |
| PyTorch (CPU, 8 threads) | 0.67 / 0.13 | 0.46 / 0.03 |

- GradWeaver's step is 1.5 to 5.6 times as fast as PyTorch's; an agent's loop gets a state's values in 0.01 ms on `"wasm"` and 0.04 on `"cuda"`.

### The zoo's DDPM U-Net, 2026-12-21

`2026-12-21-zoo-ddpm.json` (`zoo/zoo.mjs ddpm`), the zoo's step 13: DDPM's U-Net at its paper's size for CIFAR-10 (128 channels, levels of 1, 2, 2 and 2 times them, two ResNet blocks each, attention at 16 × 16, groups of 32: 35.7 million weights), telling the noise of made-up images of 32 × 32, batch 64, with the mean squared error and AdamW. Milliseconds a training step / a prediction:

| | float32 | bfloat16 |
| --- | ---: | ---: |
| `"cuda"` | 267.1 / 89.0 | 90.0 / 29.9 |
| `"vulkan"` | 242.5 / 282.1 | 89.6 / 29.7 |
| `"webgpu"` | 236.7 / 75.8 | 238.8 / 80.0 |
| PyTorch (CUDA) | 121.2 / 45.1 | 89.6 / 33.0 |

- In bfloat16 `"cuda"` and `"vulkan"` train at PyTorch's pace and predict 1.1 times as fast; in float32 they take 2.0 to 2.2 times as long, the float32 convolutions. `"vulkan"`'s float32 prediction met NVIDIA's Vulkan driver's slow phases.
- On the CPU (8 threads, batch 2), `"wasm"` takes 1,159 ms a step against PyTorch's 213.

### Depthwise convolutions, 2026-12-21

`2026-12-21-zoo-depthwise.json` (`zoo/zoo.mjs convnext-tiny efficientnet-b0 mobilenet-v3-small --backends cuda,vulkan,webgpu`), [the zoo's gaps and float32](../../docs/plans/done/2026-12-21-zoo-gaps-and-float32.md), step 3: a depthwise convolution's kernel gradient as partial sums (`shaders/depthwise.js`), on the machine above. A training step in milliseconds (a prediction after the slash):

| | ConvNeXt-Tiny, batch 64 | EfficientNet-B0, batch 64 | MobileNetV3-Small, batch 128 |
| --- | ---: | ---: | ---: |
| `"cuda"`, float32 | 233.0 / 61.8 | 88.6 / 22.2 | 40.4 / 9.6 |
| `"vulkan"`, float32 | 202.5 / 60.3 | 82.1 / 21.4 | 38.2 / 9.5 |
| `"webgpu"` in Node, float32 | 210.8 / 63.2 | 87.9 / 23.0 | 41.6 / 10.4 |
| PyTorch (CUDA), float32 | 225.6 / 56.6 | 82.5 / 20.0 | 34.7 / 8.0 |
| `"cuda"`, bfloat16 | 160.4 / 40.3 | 71.9 / 18.0 | 33.5 / 8.6 |
| `"vulkan"`, bfloat16 | 124.2 / 36.1 | 64.4 / 16.2 | 29.9 / 7.9 |
| `"webgpu"` in Node, bfloat16 | 220.8 / 68.1 | 98.2 / 26.0 | 46.2 / 12.4 |
| PyTorch (CUDA), bfloat16 | 79.9 / 25.6 | 58.3 / 13.4 | 29.2 / 6.1 |

- In float32 the three train at PyTorch's pace: `"vulkan"` 0.91 to 1.11 times its speed, `"cuda"` 0.86 to 0.97, `"webgpu"` 0.83 to 1.07; on 2026-12-20 they took 3.3 to 4.4 times as long. In bfloat16 `"vulkan"` reaches 0.91 and 0.97 of PyTorch's speed with EfficientNet and MobileNet (from 0.30 and 0.43), ConvNeXt 0.64 (from 0.14).
- What waits now: ConvNeXt's layer normalizations' gradient (`normalizeGrad.groups`, 29 ms of its bfloat16 step's 163 of GPU on `"cuda"`) and its MLP's products; EfficientNet's and MobileNet's many small element-wise kernels (36 to 46% of their GPU time, `tests/bench/zoo/zoo-kernels.mjs`).

### Recurrent layers, 2026-12-21

`2026-12-21-zoo-recurrent.json` (`zoo/zoo.mjs lstm gru --backends cuda,vulkan,webgpu`), [the zoo's gaps and float32](../../docs/plans/done/2026-12-21-zoo-gaps-and-float32.md), step 5: a concat of many inputs joins 7 a dispatch, where it took one each. Windows of 200 hours of Beijing's PM2.5, batch 32, a training step in milliseconds (a prediction after the slash):

| | LSTM | GRU |
| --- | ---: | ---: |
| `"cuda"`, float32 | 5.70 / 2.64 | 5.80 / 2.95 |
| `"vulkan"`, float32 | 8.14 / 4.14 | 8.22 / 4.27 |
| `"webgpu"` in Node, float32 | 12.52 / 8.56 | 12.81 / 9.94 |
| PyTorch (CUDA, cuDNN), float32 | 1.46 / 0.27 | 1.44 / 0.23 |
| `"cuda"`, bfloat16 | 7.08 / 2.93 | 7.99 / 3.66 |
| `"vulkan"`, bfloat16 | 7.94 / 3.45 | 7.97 / 4.04 |
| `"webgpu"` in Node, bfloat16 | 13.49 / 8.92 | 15.48 / 11.09 |
| PyTorch (CUDA, cuDNN), bfloat16 | 2.06 / 0.76 | 2.00 / 0.67 |

- 15 to 30% faster than on 2026-12-20 (the LSTM's float32 step 6.75 ms on `"cuda"`, 11.18 on `"vulkan"`, 15.68 on `"webgpu"`), still 4 to 6 times cuDNN's on the desktop backends: a step is 2,653 dispatches (the GRU's 3,068), nearly all under 5 µs, a dozen a time step, where cuDNN's are few.

`2026-12-21-zoo-convolutions.json` (`zoo/zoo.mjs resnet18 unet ddpm tcn --backends cuda,vulkan,webgpu --precisions float32`), [the zoo's gaps and float32](../../docs/plans/done/2026-12-21-zoo-gaps-and-float32.md), step 7: the tiled convolutions' loads, a 1 × 1 kernel of stride 1 read as a matrix, the others unfolded with one division a level, and no bounds checked where the tiles end where the sizes do. A training step in milliseconds (a prediction after the slash), float32:

| | ResNet-18 | U-Net | DDPM's U-Net | TCN |
| --- | ---: | ---: | ---: | ---: |
| `"cuda"` | 4.58 / 1.26 | 36.01 / 11.54 | 205.39 / 63.73 | 1.23 / 0.27 |
| `"vulkan"` | 5.01 / 1.56 | 35.09 / 11.32 | 207.84 / 441.60 | 1.23 / 0.46 |
| `"webgpu"` in Node | 4.92 / 1.68 | 35.85 / 11.50 | 211.85 / 67.78 | 1.40 / 0.55 |
| PyTorch (CUDA) | 6.80 / 2.71 | 21.88 / 6.48 | 120.53 / 45.35 | 4.25 / 1.07 |

- Since the zoo's baselines (`2026-12-20-zoo.json`, `-unet.json`, `2026-12-21-zoo-ddpm.json`; step 2's fix of `"cuda"` is among the changes): ResNet-18's step 12 to 19% faster, the U-Net's 11 to 17%, DDPM's U-Net's 10 to 23%. The U-Nets still take 1.6 to 1.7 times PyTorch's time, three quarters of their GPU time in the tiled 3 × 3 convolutions (`zoo/zoo-kernels.mjs unet ddpm --backends vulkan`), where cuDNN runs Winograd's. `"vulkan"`'s prediction of DDPM's U-Net caught a slow phase of NVIDIA's driver (64 to 68 ms on the others).
- ResNet-50, batch 16 (`large/large-clock.mjs resnet50 --precision none` beside `large/large_reference.py --precision float32`, the same hour): a float32 training step 43.4 ms on `"cuda"` and 42.8 on `"vulkan"` (49.0 and 47.5 before the step), PyTorch's 44.3; a prediction 12.6 ms on both, PyTorch's 14.7.

`2026-12-21-zoo-graphs.json` (`zoo/zoo.mjs gcn gat --backends cuda,vulkan,webgpu`), [the zoo's gaps and float32](../../docs/plans/done/2026-12-21-zoo-gaps-and-float32.md), steps 4 and 9: the sums by index on a radix sort's lists, a batch of one sample on the host not copied, and a fed input's `reshape` run on the GPU where all that reads it is. The graph networks of `2026-12-20-zoo-graphs.json`, milliseconds a training step / a prediction:

| | GCN | GAT |
| --- | ---: | ---: |
| `"cuda"`, float32 | 1.35 / 0.27 | 2.04 / 0.47 |
| `"vulkan"`, float32 | 1.50 / 0.46 | 2.44 / 0.81 |
| `"webgpu"` in Node, float32 | 2.35 / 0.51 | 2.67 / 0.91 |
| PyTorch (CUDA), float32 | 1.50 / 0.27 | 3.92 / 0.81 |
| `"cuda"`, bfloat16 | 1.23 / 0.32 | 1.99 / 0.50 |
| `"vulkan"`, bfloat16 | 1.42 / 0.48 | 2.35 / 0.85 |
| `"webgpu"` in Node, bfloat16 | 2.25 / 0.58 | 2.78 / 1.00 |
| PyTorch (CUDA), bfloat16 | 1.64 / 0.36 | 3.03 / 0.88 |

- From 5 to 8 times PyTorch's time (2026-12-20) to as fast or faster on the desktop backends: the sums by index took 89% of the GCN's step, then the step was its one sample's, all of Cora's 15.5 MB of features, copied to stack a batch of it, and read back and sent again where it was kept on the GPU. On `"vulkan"` a step takes 2 to 3 times its kernels' GPU time (0.54 and 1.28 ms, `zoo/zoo-kernels.mjs`): most of its 73 and 195 dispatches run under 5 µs, and the barriers between them are the rest.

### The zoo's gaps measured again, 2026-12-21

`2026-12-21-zoo-gaps.json` (`zoo/zoo.mjs --backends cuda,vulkan,webgpu`), [the zoo's gaps and float32](../../docs/plans/done/2026-12-21-zoo-gaps-and-float32.md), step 10: every network of the zoo on the GPU backends in both precisions, beside PyTorch on CUDA the same hour (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1), at commit `feeaa4ac`. Milliseconds a training step (the predictions are in the file):

| | float32: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch | bfloat16: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 4.58 | 4.91 | 4.83 | 6.77 | 3.01 | 3.33 | 5.22 | 9.49 |
| MobileNetV3-Small | 39.6 | 37.8 | 41.0 | 34.7 | 33.9 | 29.8 | 45.5 | 29.2 |
| EfficientNet-B0 | 85.9 | 80.9 | 85.6 | 82.4 | 71.5 | 64.3 | 95.9 | 58.3 |
| BERT-base | 183.2 | 179.4 | 170.5 | 137.4 | 63.6 | 65.2 | 178.7 | 63.5 |
| ConvNeXt-Tiny | 228.6 | 199.0 | 198.9 | 226.0 | 160.7 | 122.6 | 212.2 | 79.9 |
| DeiT-tiny | 144.1 | 149.7 | 132.5 | 114.4 | 73.4 | 70.2 | 149.6 | 53.1 |
| the U-Net | 35.6 | 34.9 | 35.4 | 21.7 | 13.3 | 13.1 | 36.2 | 15.6 |
| the LSTM | 5.48 | 7.93 | 12.8 | 1.10 | 6.92 | 7.80 | 13.2 | 1.57 |
| the GRU | 5.58 | 8.50 | 12.5 | 1.11 | 7.83 | 7.77 | 14.6 | 1.46 |
| the TCN | 1.21 | 1.16 | 1.36 | 4.72 | 0.67 | 0.66 | 1.48 | 4.63 |
| the GCN | 1.32 | 1.52 | 2.20 | 1.47 | 1.24 | 1.44 | 2.15 | 1.59 |
| the GAT | 2.04 | 2.41 | 2.66 | 2.70 | 1.98 | 2.33 | 2.80 | 2.91 |
| the MLP of a table | 1.91 | 1.95 | 2.24 | 2.03 | 1.88 | 2.05 | 2.27 | 2.39 |
| the two towers | 1.32 | 1.38 | 1.55 | 1.54 | 1.29 | 1.52 | 1.61 | 2.12 |
| the translator | 15.4 | 16.1 | 17.6 | 16.7 | 8.65 | 9.59 | 19.6 | 20.4 |
| DQN's learning step | 0.27 | 0.35 | 0.49 | 1.42 | 0.29 | 0.38 | 0.55 | 1.90 |
| DQN's Q-network acting | 0.09 | 0.17 | 0.25 | 1.05 | 0.10 | 0.16 | 0.29 | 1.36 |
| DDPM's U-Net | 200.8 | 204.6 | 210.1 | 126.3 | 88.2 | 88.3 | 212.1 | 87.6 |
| GPT-2 small | 135.9 | 134.9 | 133.4 | 115.5 | 46.7 | 49.0 | 138.8 | 74.6 |
| SmolLM-135M | 183.3 | 179.1 | 173.6 | 157.0 | 66.9 | 70.8 | 182.2 | 104.7 |

- Beside the zoo's first measurement (2026-12-20, the plan's [where it stood](../../docs/plans/done/2026-12-21-zoo-gaps-and-float32.md#where-it-stands)), as a multiple of PyTorch's time on the faster of `"cuda"` and `"vulkan"`: the graph networks from about 6 to 0.68 to 0.89, the depthwise ones from 3.3 to 4.4 to 0.88 to 1.10 (ConvNeXt in bfloat16 7.3 to 1.53), the U-Nets in float32 from 1.8 and 2.0 to 1.6; the transformers and the recurrent layers about as they were. The large networks are in the goal table of [faster than PyTorch](../../docs/plans/done/2026-12-16-faster-than-pytorch.md#goal): ResNet-50 faster than PyTorch in both precisions on both backends, GPT-2 small in bfloat16 within 1% on `"cuda"`.

### Float32 products and attention, 2026-12-21

`2026-12-21-zoo-float32.json` (`zoo/zoo.mjs bert-base deit-tiny gpt2 smollm-135m translator --backends cuda,vulkan --precisions float32`), [float32 products and attention](../../docs/plans/done/2026-12-21-float32-products-and-attention.md), step 6: the zoo's transformers in float32 on `"cuda"` and `"vulkan"`, beside PyTorch on CUDA the same hour (TF32 off; NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1), at commit `559ab4f7`: after the products' blocks of 8 × 8 and 8 × 4 (steps 2 and 3) and float32 attention and its gradient by tiles (steps 4 and 5). `"webgpu"` and bfloat16 are as in `2026-12-21-zoo-gaps.json`: those steps changed neither. Milliseconds a training step (the predictions are in the file), and the change since that file:

| | `"cuda"` | `"vulkan"` | PyTorch | `"cuda"` since | `"vulkan"` since |
| --- | ---: | ---: | ---: | ---: | ---: |
| BERT-base | 160.6 | 164.6 | 137.0 | -12% | -8% |
| DeiT-tiny | 147.6 | 150.8 | 113.7 | +2% | +1% |
| GPT-2 small (256 tokens) | 128.9 | 132.1 | 115.9 | -5% | -2% |
| SmolLM-135M | 177.1 | 171.5 | 157.5 | -3% | -4% |
| the translator | 14.3 | 14.4 | 16.4 | -7% | -10% |

- The translator, whose heads of 32 numbers take attention by tiles, trains faster than PyTorch. The other four have heads of 64 at 128 to 256 tokens, where attention is its decomposition (`fusesWell()`), and gain only what the products' blocks give. Kept whole there (an experiment, not committed: the plan's open question 5), their steps took 2 to 9% less on `"cuda"` and `"vulkan"`, and 2 to 7% more on `"webgpu"`.
- BERT-base's prediction on `"vulkan"` in the file (217.2 ms) caught NVIDIA's driver's slow phase: 56.8 ms timed alone right after.
- GPT-2 small at 1,024 tokens, batch 4 (`large/large-clock.mjs gpt2 --backends cuda --precision none` beside `large/large_reference.py --networks gpt2 --devices cuda --precision float32`, with and without `--guide`): a training step 246.1 ms on `"cuda"` (327.6 at the plan's start), PyTorch's 204.1 with its guide's fused AdamW and 212.5 without; a prediction 75.0 ms (89.5), PyTorch's 66.1. `large/large.mjs`: a step 248.5 ms on `"vulkan"` (312.2) and 248.8 on `"cuda"`. `large/large-profile.mjs gpt2 --backend cuda`: of the step's 249.8 ms of GPU, the products 171.8 (17.7 TFLOPS), attention 45.4 (its gradient 38.1, its forward 7.4; 107 at the plan's start).

### Attention kept whole per backend, 2026-12-21

`2026-12-21-zoo-attention.json` (`zoo/zoo.mjs bert-base deit-tiny gpt2 smollm-135m translator --backends cuda,vulkan,webgpu --precisions float32`), [attention kept whole per backend](../../docs/plans/done/2026-12-21-attention-per-backend.md), step 3: float32 attention with heads of up to 64 numbers one op at every length where a kernel of the device pays for it (the tiled ones of `"vulkan"` and `"cuda"`, the CPUs'), its decomposition elsewhere (`"webgpu"`), the gradient's form chosen as a step is compiled; beside PyTorch on CUDA the same hour (TF32 off; NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1), at commit `c18e1dad`. Milliseconds a training step (the predictions are in the file), and the change since `2026-12-21-zoo-float32.json` (`"webgpu"`: since `2026-12-21-zoo-gaps.json`):

| | `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch | `"cuda"` since | `"vulkan"` since | `"webgpu"` since |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BERT-base | 156.5 | 159.3 | 168.7 | 137.1 | -3% | -3% | -1% |
| DeiT-tiny | 139.9 | 136.8 | 128.3 | 114.1 | -5% | -9% | -3% |
| GPT-2 small (256 tokens) | 120.9 | 124.1 | 132.0 | 116.0 | -6% | -6% | -1% |
| SmolLM-135M | 161.4 | 155.5 | 168.9 | 157.6 | -9% | -9% | -3% |
| the translator | 14.3 | 14.7 | 17.7 | 15.9 | 0% | +2% | +1% |

- The four with heads of 64 at 128 to 256 tokens now run attention and its gradient as one op each on `"cuda"` and `"vulkan"` (the tiled kernels), where they were its decomposition: their steps 3 to 9% shorter, their predictions 7 to 34% (DeiT-tiny's now faster than PyTorch's on both). SmolLM-135M trains at PyTorch's pace on `"vulkan"` (0.99 times its time), GPT-2 at 1.04 times on `"cuda"`; BERT-base and DeiT-tiny take 1.14 and 1.20 times (DeiT-tiny 1.12 on `"webgpu"`, whose step is the shortest of the three). The translator's heads of 32 took the tiles already.
- `"webgpu"` lowers both ops there, as before for the forward pass (its predictions unchanged), and the gradient is `attentionGrad`'s decomposition rather than the decomposition's derivatives: its steps 1 to 3% shorter.
- The CPUs take attention whole at every length too (their kernels, a head at a time): a small GPT-2's training steps (the zoo's port: width 128, two heads of 64, two layers, batch 4) are 30 to 33% shorter on `"js"` and 24 to 40% on `"wasm"` (8 threads) at 128 to 512 tokens. GPT-2 small at 1,024 tokens (`large/large-clock.mjs gpt2 --backends cuda --precision none`) is as it was: 247.0 ms a step, 75.0 a prediction.

### The goal measured, 2026-12-22

Step 9 of [the plan to be faster than PyTorch](../../docs/plans/done/2026-12-16-faster-than-pytorch.md): every framework one after another on the machine above, otherwise idle (NVIDIA's driver 621.01, Node 26.13; PyTorch 2.14.1, TensorFlow 2.22.0 with Keras 3.16, TensorFlow.js 4.22.0, ONNX Runtime 1.32.0), at commit `b1a8cb26`. `2026-12-22-goal-gpu.json` (`compare.mjs --devices gpu --runs 5`), `2026-12-22-goal-cpu.json` (`compare.mjs --devices cpu --steps 30 --runs 3 --threads 8`), `2026-12-22-goal-inference-gpu.json` (`inference.mjs --devices gpu`) and `2026-12-22-goal-inference-cpu.json` (`inference.mjs --devices cpu --threads 8`); the website's speed comparison (`docs/website/pages/docs/comparison.html`) shows them, generated from these files as the release's were. In that run `mnist-cnn` took 1.36 to 2.86 ms a training step on `"vulkan"`, `"webgpu"` and PyTorch, which took 0.85 to 1.49 on 2026-12-20; alone right after, they took that again, and `2026-12-22-goal-gpu-mnist-cnn.json` (`compare.mjs mnist-cnn --devices gpu --runs 5 --frameworks gradweaver,pytorch`) is the row the page shows. Milliseconds a training step on the GPU:

| Benchmark | `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch (CUDA) | TensorFlow.js (WebGPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 0.553 | 0.586 | 0.703 | 1.205 | 11.74 |
| `mnist-cnn` (alone) | 0.833 | 0.793 | 0.855 | 1.428 | 39.81 (in the run) |
| `fashion-mnist` | 0.505 | 0.503 | 0.631 | 1.165 | 4.83 |
| `cifar10` | 1.018 | 0.914 | 1.160 | 1.238 | 6.58 |
| `cifar10-cnn` | 1.306 | 1.276 | 1.288 | 1.678 | 54.05 |
| `cifar100` | 0.964 | 0.934 | 1.213 | 1.284 | 6.48 |
| `california-housing` | 0.341 | 0.294 | 0.445 | 1.230 | 5.89 |
| `shakespeare` | 1.554 | 1.812 | 1.838 | 3.902 | — |

Every GPU backend trains every benchmark faster than PyTorch: `"cuda"` in 0.28 to 0.82 times its time, `"vulkan"` 0.24 to 0.76, `"webgpu"` 0.36 to 0.94; `"webgpu"` is 5.3 to 47 times as fast as TensorFlow.js on the same WebGPU. The convolutional networks on `"cuda"` are back at the release's times (`mnist-cnn` 0.81, `cifar10-cnn` 1.33 then). On the CPU, `"wasm"` on 8 threads takes 2.2 to 3.5 times PyTorch's time on 12 threads, but for `california-housing` (0.87 times, the fastest of all), and 0.61 to 1.57 times its time on one; TensorFlow.js's CPU backend takes 7.8 to 80 times `"wasm"`'s. ONNX Runtime predicts fastest on the CPU everywhere, and on the GPU on 7 of the 16 (`"cuda"` on the other 9).

The large networks (`large/large-clock.mjs`, `--precision none` for float32; PyTorch's `large/large_reference.py --devices cuda --runs 10`, with `--precision bf16 --guide` and `--precision float32` with and without `--guide`, the faster shown; `torch.compile` in WSL, PyTorch 2.15, `--precision bf16 --guide --compile default`), milliseconds a training step and a prediction of the batch:

| | `"cuda"` | `"vulkan"` | PyTorch | PyTorch, `torch.compile` |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16, float32, a training step | 42.69 | 42.16 | 43.8 (with `--guide` 215.2) | |
| a prediction | 12.11 | 12.30 | 14.5 | |
| ResNet-50, bfloat16, a training step | 20.90 | 20.73 | 22.5 | 18.7 |
| a prediction | 5.35 | 6.03 | 6.5 | 4.5 |
| GPT-2 small, batch 4 of 1,024 tokens, float32, a training step | 249.47 | not run | 207.8 (without `--guide` 214.9) | |
| a prediction | 75.16 | | 67.1 | |
| GPT-2 small, bfloat16, a training step | 85.44 | 89.45 | 84.7 | 76.0 |
| a prediction | 24.87 | 26.98 | 24.2 | 21.0 |

ResNet-50 trains and predicts faster than PyTorch in both precisions on both backends. GPT-2 small in bfloat16 trains in 1.01 times PyTorch's time on `"cuda"` and 1.06 on `"vulkan"` (predicts in 1.03 and 1.11); in float32 in 1.20 times its time (predicts in 1.12) on `"cuda"`. `"vulkan"` did not run GPT-2 small in float32, where NVIDIA's driver on this machine has lost the device (2026-12-21). `torch.compile` takes 0.90 and 0.89 times our fastest steps, and 0.84 times our predictions.

The speed of each backend in the README's and the website's tables (how many times as fast as `"js"` on one thread, the geometric mean of the eight benchmarks): `2026-12-22-cpu-1-thread.json` and `2026-12-22-cpu-8-threads.json` (`compare.mjs --devices cpu --steps 30 --runs 1 --frameworks gradweaver --threads 1`, and `--threads 8`, the same morning), beside the GPU's run above (`mnist-cnn` alone): `"wasm"` 2.55 on one thread and 10.0 on eight, `"js"` 3.59 on eight, `"webgpu"` 92, `"vulkan"` 110, `"cuda"` 108 (each GPU backend from about 2 times on `california-housing` to about 1,000 on `cifar10-cnn`); `"webgl2"` and `"webgl"` from `2026-12-15-browser-gpu.json` (Edge on the same GPU: 1.99 and 3.96 times `"webgpu"`'s time), about 45 and 22. The run of the afternoon ([below](#the-goal-measured-again-on-vulkan-and-cuda-2026-12-22)) gives `"vulkan"` 121, `"cuda"` 119 and `"webgpu"` 96, and the tables keep their numbers: `"cuda"`'s and `"webgpu"`'s code did not change between the two runs, so the GPU's runs differ by about 10% between themselves. Refreshed for the release (2026-12-23): `"vulkan"`'s code did change between the morning and the afternoon (the time between kernels, [below](#time-between-kernels-on-vulkan-2026-12-22)), and both runs with it give it more than 120 (121.0 in the afternoon's, 124.7 in `2026-12-23-webgpu-goal-gpu.json`), so the tables give it 120 since; `"cuda"` (108.1, 118.7, 112.4 in the three runs) and `"webgpu"` (92.3, 95.9, 96.0) keep 110 and 90.

### Time between kernels on `"vulkan"`, 2026-12-22

Steps 1 and 2 of [time between kernels on `"vulkan"`](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md) ([where the time goes](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md#where-the-time-goes-measured-2026-12-22), [what step 2 found](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md#step-2-barriers-what-was-found-2026-12-22)), on the RTX 3090 (NVIDIA's driver 621.01, Windows 11, Node 26.13). `kernels/vulkan-spans.mjs --backends vulkan,cuda` (300 predictions and 60 training steps of each benchmark, after a warm-up), before and after `hazards.js` recorded its barriers with the compute and transfer stages and the shaders' and copies' accesses (before: `ALL_COMMANDS` to `ALL_COMMANDS`, `MEMORY_WRITE` to `MEMORY_READ | MEMORY_WRITE`), the same hour: milliseconds a call or a step by the clock, which includes the tool's wrapper on each call into Vulkan or CUDA (so it is above `compare.mjs`'s and `inference.mjs`'s), the GPU's busy time in brackets (the union of the spans from a timestamp at the start to one at the end of each command buffer), and `"cuda"`'s in each of the two runs (its predictions of one sample differ by up to two times between them):

| Benchmark | | `"vulkan"` before | `"vulkan"` after | `"cuda"` (the two runs) |
| --- | --- | ---: | ---: | ---: |
| `mnist` | a prediction of 1 | 0.122 (0.017) | 0.130 (0.012) | 0.059, 0.110 |
|  | a prediction of 128 | 0.175 (0.050) | 0.164 (0.042) | 0.125, 0.138 |
|  | a training step | 0.847 (0.106) | 0.695 (0.084) | 0.577, 0.550 |
| `mnist-cnn` | a prediction of 1 | 0.164 (0.045) | 0.150 (0.032) | 0.091, 0.106 |
|  | a prediction of 128 | 0.309 (0.183) | 0.303 (0.166) | 0.236, 0.230 |
|  | a training step | 0.844 (0.807) | 0.780 (0.724) | 0.845, 0.830 |
| `fashion-mnist` | a prediction of 1 | 0.093 (0.016) | 0.104 (0.011) | 0.066, 0.131 |
|  | a prediction of 128 | 0.150 (0.050) | 0.145 (0.042) | 0.103, 0.127 |
|  | a training step | 0.596 (0.103) | 0.600 (0.081) | 0.543, 0.577 |
| `cifar10` | a prediction of 1 | 0.116 (0.035) | 0.121 (0.027) | 0.056, 0.058 |
|  | a prediction of 128 | 0.308 (0.156) | 0.288 (0.143) | 0.233, 0.237 |
|  | a training step | 1.041 (0.330) | 1.043 (0.289) | 0.814, 0.923 |
| `cifar10-cnn` | a prediction of 1 | 0.164 (0.058) | 0.146 (0.039) | 0.070, 0.073 |
|  | a prediction of 128 | 0.547 (0.365) | 0.528 (0.341) | 0.430, 0.419 |
|  | a training step | 1.291 (1.252) | 1.215 (1.181) | 1.396, 1.319 |
| `cifar100` | a prediction of 1 | 0.127 (0.033) | 0.109 (0.026) | 0.072, 0.102 |
|  | a prediction of 128 | 0.339 (0.154) | 0.322 (0.140) | 0.277, 0.290 |
|  | a training step | 1.074 (0.344) | 1.042 (0.309) | 0.949, 0.991 |
| `california-housing` | a prediction of 1 | 0.110 (0.019) | 0.107 (0.012) | 0.097, 0.045 |
|  | a prediction of 64 | 0.099 (0.022) | 0.100 (0.015) | 0.093, 0.048 |
|  | a training step | 0.321 (0.074) | 0.303 (0.046) | 0.313, 0.316 |
| `shakespeare` | a prediction of 1 | 0.354 (0.167) | 0.294 (0.115) | 0.167, 0.160 |
|  | a prediction of 64 | 1.133 (0.408) | 1.076 (0.351) | 0.941, 0.951 |
|  | a training step | 1.914 (1.873) | 1.610 (1.569) | 1.514, 1.514 |

- The training steps that keep the GPU busy (`shakespeare`, `cifar10-cnn`, `mnist-cnn`: 93% to 97% of a step, after) lose what their barriers cost it, about 1.9 µs a barrier: `shakespeare`'s 158, its GPU's time 1.873 ms to 1.569. Those of Dense layers keep it busy 12% to 30%: their steps are the host's, which differ as much between runs as they changed.
- A prediction of one sample keeps the GPU busy 9% to 39% of its time, after. The device's `submit()` resolves 64 to 170 µs after its call: `vkQueueSubmit` (11 to 14 µs), the GPU's work, the semaphore's lateness, and 12 to 96 polls of it (`vkGetSemaphoreCounterValue`, one on each turn of the event loop); `"cuda"`'s resolves 6 to 106 µs after its call, waiting inside the driver's copy to the host.
- Recording: a prediction of one sample makes 28 to 220 calls into Vulkan (`shakespeare`'s 220 take 0.148 ms, 96 of them polls), a training step 99 to 1,194 (`shakespeare`'s 0.756 ms, while the GPU works).

`kernels/vulkan-latency.mjs` (a device of its own; 2,000 submits each way after 50; µs after `vkQueueSubmit` returned, the median and the 10th to the 90th percentile; the host spins, without the event loop):

| A submit | `vkQueueSubmit` | the word | the semaphore | a fence | `vkWaitSemaphores` |
| --- | ---: | ---: | ---: | ---: | ---: |
| a fill of a word, recorded each time | 10.7 (9.9 to 13.6) | 4.1 (3.6 to 4.6) | 25.8 (23.0 to 26.9) | | |
| the same, recorded once | 9.8 (9.4 to 11.0) | 4.1 (3.7 to 4.5) | 23.6 (22.8 to 26.2) | | |
| recorded each time, a fence | 10.8 (10.3 to 15.6) | 3.2 (0.8 to 3.6) | | 24.9 (21.5 to 26.1) | |
| recorded each time, a blocking wait | 11.1 (10.7 to 12.7) | | | | 28.3 (27.7 to 29.0) |
| no command buffer | 3.5 (3.3 to 3.9) | | 0.4 (0.3 to 0.5) | | 2.0 (1.9 to 2.1) |

NVIDIA's driver tells a command buffer's end about 20 µs after the GPU has written its last word, whichever way it is asked; a submit without one it tells at once. On lavapipe in WSL (100 submits) the word arrives after 4.2 to 4.6 µs, and the semaphore and a fence tell 11 µs after the submit.

The large networks by the clock (`large/large-clock.mjs --backends vulkan`, the barriers before and after alternated, two rounds; ms a training step / a prediction of the batch): ResNet-50 in bfloat16 from 20.86 and 20.80 / 6.76 and 5.80 to 19.61 and 19.62 / 5.22 and 5.24; in float32 from 42.01 and 42.20 / 13.90 and 14.04 to 40.55 and 41.04 / 12.01 and 11.93; GPT-2 small in bfloat16 from 88.72 and 88.97 / 26.77 and 26.67 to 87.27 and 88.39 / 26.29 and 26.69. The zoo's graph networks (`zoo/zoo.mjs gcn gat --backends vulkan --precisions float32`, alternated likewise; ms a training step / a prediction of the graph): the GCN from 1.40 and 1.37 / 0.47 and 0.46 to 1.29 and 1.28 / 0.41 and 0.42, the GAT from 2.42 and 2.41 / 0.79 and 0.82 to 2.05 and 2.09 / 0.68 and 0.68 (`"cuda"`'s in `2026-12-21-zoo-graphs.json`: 1.35 / 0.27 and 2.04 / 0.47).

### Recorded work replayed on `"vulkan"`, 2026-12-22

Step 4 of [time between kernels on `"vulkan"`](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md) ([what was found](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md#step-4-recorded-work-replayed-what-was-found-2026-12-22)), on the RTX 3090 as above: runs of dispatches seen before executed from command buffers recorded once (`src/backend/vulkan/device/replays.js`). `kernels/vulkan-spans.mjs --backends vulkan,cuda` after step 2 (the table above) and after step 4, not alternated (the GPU's busy time of the same work stays within 1%): milliseconds a call or a step by the clock, the GPU's busy time in brackets, and `"cuda"`'s of the second run:

| Benchmark | | after step 2 | after step 4 | `"cuda"` |
| --- | --- | ---: | ---: | ---: |
| `mnist` | a prediction of 1 | 0.130 (0.012) | 0.131 (0.013) | 0.054 |
|  | a prediction of 128 | 0.164 (0.042) | 0.159 (0.043) | 0.102 |
|  | a training step | 0.695 (0.084) | 0.620 (0.085) | 0.717 |
| `mnist-cnn` | a prediction of 1 | 0.150 (0.032) | 0.134 (0.033) | 0.102 |
|  | a prediction of 128 | 0.303 (0.166) | 0.279 (0.167) | 0.256 |
|  | a training step | 0.780 (0.724) | 0.791 (0.730) | 0.821 |
| `fashion-mnist` | a prediction of 1 | 0.104 (0.011) | 0.085 (0.012) | 0.062 |
|  | a prediction of 128 | 0.145 (0.042) | 0.157 (0.044) | 0.104 |
|  | a training step | 0.600 (0.081) | 0.603 (0.082) | 0.525 |
| `cifar10` | a prediction of 1 | 0.121 (0.027) | 0.116 (0.028) | 0.087 |
|  | a prediction of 128 | 0.288 (0.143) | 0.285 (0.147) | 0.244 |
|  | a training step | 1.043 (0.289) | 1.003 (0.292) | 0.797 |
| `cifar10-cnn` | a prediction of 1 | 0.146 (0.039) | 0.121 (0.039) | 0.071 |
|  | a prediction of 128 | 0.528 (0.341) | 0.512 (0.343) | 0.429 |
|  | a training step | 1.215 (1.181) | 1.218 (1.190) | 1.337 |
| `cifar100` | a prediction of 1 | 0.109 (0.026) | 0.103 (0.027) | 0.059 |
|  | a prediction of 128 | 0.322 (0.140) | 0.344 (0.144) | 0.269 |
|  | a training step | 1.042 (0.309) | 0.974 (0.311) | 0.966 |
| `california-housing` | a prediction of 1 | 0.107 (0.012) | 0.086 (0.013) | 0.043 |
|  | a prediction of 64 | 0.100 (0.015) | 0.086 (0.016) | 0.048 |
|  | a training step | 0.303 (0.046) | 0.224 (0.046) | 0.224 |
| `shakespeare` | a prediction of 1 | 0.294 (0.115) | 0.210 (0.115) | 0.156 |
|  | a prediction of 64 | 1.076 (0.351) | 1.002 (0.351) | 0.913 |
|  | a training step | 1.610 (1.569) | 1.604 (1.568) | 1.517 |

- What a call or a step seen before records: its copies, the barriers at its runs' edges and one `vkCmdExecuteCommands` a run. Calls into Vulkan other than the polls of the semaphore, after step 2 and after step 4: a prediction of `shakespeare` 124 and 10 (30 dispatches with their binds and pushes, 31 barriers, before), a training step of it 731 and 38, a training step of each of the others about 100 to 215 and 15; lavapipe in WSL records the same.
- What they gain is the host's recording: up to 84 µs a prediction of one sample (`shakespeare`'s 30 dispatches), and a training step of the Dense networks up to 79 µs (`california-housing`'s, now `"cuda"`'s time). Those that keep the GPU busy (`shakespeare`, `cifar10-cnn`, `mnist-cnn`) recorded behind its work already and are as they were, and so are rows that differ less than the runs do (`"cuda"`'s own rows differ by up to two times between runs, above).
- A prediction's `submit()` resolves 56 to 165 µs after its call, for 12 to 115 µs of the GPU's work: `vkQueueSubmit` (10 to 13 µs), the semaphore's 20 µs, and its polls.

The large networks by the clock (`large/large-clock.mjs --backends vulkan`) and the zoo's graph networks (`zoo/zoo.mjs gcn gat --backends vulkan --precisions float32`), replay off (`FEWEST` past any run) and on alternated, two rounds; ms a training step / a prediction:

| | replay off | replay on |
| --- | ---: | ---: |
| ResNet-50, bfloat16 | 19.63, 19.54 / 5.20, 5.17 | 19.53, 19.54 / 5.07, 5.07 |
| ResNet-50, float32 | 40.75, 41.51 / 11.86, 11.88 | 40.61, 40.67 / 11.79, 11.75 |
| GPT-2 small, bfloat16 | 293.50, 286.88 / 25.96, 26.02 | 87.42, 87.32 / 26.00, 26.07 |
| GCN | 1.27, 1.26 / 0.43, 0.42 | 1.27, 1.25 / 0.35, 0.34 |
| GAT | 2.08, 2.08 / 0.67, 0.68 | 2.07, 2.08 / 0.55, 0.55 |

GPT-2 small's training step without replay fell into NVIDIA's slow phases (step 6 of [the hardening plan](../../docs/plans/done/2026-12-18-hardening-the-backends.md)), which take its long kernels 8 to 25 times their time for seconds at a time. Run again (`large-clock.mjs gpt2 --backends vulkan`, the lesser of two fits of 40 steps), the commit before (no replay), replay off and replay on alternated, in either order: without replay 142.97, 168.66, 273.50, 275.70, 286.88, 293.50 and 386.45 ms, and 87.54, 88.39, 88.60, 88.86, 88.88 and 90.05; with it 87.32, 87.32, 87.42, 87.47, 87.55, 87.60, 87.71, 87.72, 87.74, 88.01 and 88.04. Its prediction is 25.5 to 27.3 ms either way. Of its 4,706 submits in one run, 4,178 executed a secondary command buffer, and it recorded 2,689 dispatches in all; ResNet-50's in bfloat16, 9,728 of 11,834.

### An evaluation's step on `"vulkan"`, 2026-12-22

Step 5 of [time between kernels on `"vulkan"`](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md) ([what was found](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md#step-5-evaluation-what-was-found-2026-12-22)), on the RTX 3090 as above. `kernels/vulkan-evaluation.mjs` (60 steps; training for an epoch and evaluating the same batches alternated, twice): ms a step by the clock in each run, and the GPU's busy time of an evaluation's step on `"vulkan"` in brackets:

| Benchmark | `"vulkan"`, a training step | `"vulkan"`, an evaluation's step | `"cuda"`, a training step | `"cuda"`, an evaluation's step |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 0.581, 0.558 | 0.534, 0.468 (0.057) | 0.573, 0.558 | 0.488, 0.496 |
| `mnist-cnn` | 0.811, 0.755 | 0.520, 0.488 (0.170) | 0.835, 0.843 | 0.588, 0.511 |
| `fashion-mnist` | 0.505, 0.698 | 0.490, 0.420 (0.056) | 0.517, 0.799 | 0.435, 0.509 |
| `cifar10` | 0.961, 0.979 | 0.899, 0.887 (0.157) | 0.967, 0.947 | 0.890, 0.869 |
| `cifar10-cnn` | 1.232, 1.210 | 0.906, 0.942 (0.343) | 1.299, 1.317 | 0.843, 0.748 |
| `cifar100` | 0.997, 0.990 | 0.906, 0.933 (0.173) | 0.902, 0.836 | 0.758, 0.878 |
| `california-housing` | 0.254, 0.253 | 0.221, 0.197 (0.023) | 0.236, 0.225 | 0.193, 0.186 |
| `shakespeare` | 1.531, 1.518 | 0.336, 0.345 (0.320) | 1.551, 1.545 | 0.317, 0.327 |

- An evaluation's step on `"vulkan"` is one submit: the batch's two copies to the device, its dispatches (replayed), the copy of its sums to the host and four barriers; its calls into Vulkan take 29 to 49 µs (`vkQueueSubmit` 15 to 27 of them; `shakespeare`'s 85, most of them polls while its GPU works), those of `"cuda"`'s into CUDA 32 to 59 µs (`shakespeare`'s 67 to 70).
- The GPU is busy 10% to 38% of an evaluation's step but `shakespeare`'s (93% to 95%): the rest is the host's, on both backends, and the sums of a step are read while the next one is made.

### The goal measured again on `"vulkan"` and `"cuda"`, 2026-12-22

Step 6 of [time between kernels on `"vulkan"`](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md) ([what was found](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md#step-6-measured-what-was-found-2026-12-22)), at commit `0829a0df`, on the machine above otherwise idle (NVIDIA's driver 621.01, Node 26.13; PyTorch 2.14.1, TensorFlow.js 4.22.0, ONNX Runtime 1.32.0), everything one after another within ten minutes: `2026-12-22-between-kernels-gpu.json` (`compare.mjs --devices gpu --runs 5`), `2026-12-22-between-kernels-inference-gpu.json` (`inference.mjs --devices gpu`) and `2026-12-22-between-kernels-zoo-graphs.json` (`zoo/zoo.mjs gcn gat --backends cuda,vulkan --precisions float32`). The website's speed comparison and training page show the first two now, generated from these files as before; their CPU tables stay the morning's. Milliseconds a training step on the GPU, `"vulkan"`'s in the goal's run of the morning in brackets:

| Benchmark | `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch (CUDA) | TensorFlow.js (WebGPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 0.488 | 0.506 (0.586) | 0.702 | 1.085 | 4.77 |
| `mnist-cnn` | 0.829 | 0.743 (0.793) | 0.824 | 1.482 | 39.70 |
| `fashion-mnist` | 0.488 | 0.470 (0.503) | 0.656 | 1.096 | 4.50 |
| `cifar10` | 0.926 | 0.920 (0.914) | 1.121 | 1.294 | 6.07 |
| `cifar10-cnn` | 1.296 | 1.203 (1.276) | 1.244 | 1.793 | 54.14 |
| `cifar100` | 0.987 | 1.009 (0.934) | 1.013 | 1.278 | 6.40 |
| `california-housing` | 0.210 | 0.215 (0.294) | 0.416 | 1.149 | 5.99 |
| `shakespeare` | 1.526 | 1.513 (1.812) | 1.844 | 4.093 | — |

Milliseconds a prediction, of one sample and of the benchmark's batch, `"vulkan"`'s of the morning in brackets:

| Benchmark | `"cuda"`, one | `"vulkan"`, one | Batch | `"cuda"`, the batch | `"vulkan"`, the batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 0.053 | 0.098 (0.105) | 128 | 0.124 | 0.133 (0.141) |
| `mnist-cnn` | 0.093 | 0.126 (0.149) | 128 | 0.223 | 0.259 (0.273) |
| `fashion-mnist` | 0.048 | 0.086 (0.111) | 128 | 0.098 | 0.123 (0.145) |
| `cifar10` | 0.063 | 0.092 (0.110) | 128 | 0.228 | 0.261 (0.288) |
| `cifar10-cnn` | 0.065 | 0.132 (0.157) | 128 | 0.433 | 0.470 (0.522) |
| `cifar100` | 0.068 | 0.115 (0.127) | 128 | 0.277 | 0.302 (0.322) |
| `california-housing` | 0.093 | 0.086 (0.117) | 64 | 0.088 | 0.079 (0.100) |
| `shakespeare` | 0.209 | 0.236 (0.356) | 64 | 0.967 | 0.890 (1.006) |

The graph networks (ms a training step / a prediction): the GCN 1.37 / 0.34 on `"vulkan"`, 1.36 / 0.29 on `"cuda"`, 1.07 / 0.28 in PyTorch; the GAT 2.07 / 0.55, 2.11 / 0.47 and 2.67 / 0.76. The large networks (`large/large-clock.mjs --backends cuda,vulkan`, `--precision none` for float32; PyTorch's `large/large_reference.py --devices cuda --runs 10` as in the morning: `--precision bf16 --guide`, and `--precision float32` with and without `--guide`, the faster shown), ms a training step / a prediction of the batch: ResNet-50 in float32 42.66 / 12.17 on `"cuda"`, 40.57 / 11.70 on `"vulkan"` (42.16 / 12.30 in the morning), 43.8 / 14.5 in PyTorch (with `--guide` 214.7); in bfloat16 20.94 / 5.36, 19.49 / 5.04 (20.73 / 6.03) and 22.4 / 6.5; GPT-2 small in bfloat16 85.55 / 24.81, 87.45 / 25.95 (89.45 / 26.98) and 84.5 / 24.2.

- `"vulkan"` trains the eight benchmarks in 0.90 to 1.04 times `"cuda"`'s time and the graph networks in 1.00 and 0.98, and every large network faster than in the morning; `"cuda"`'s own steps differ between the two runs as much (its `mnist` 0.553 and 0.488, its `california-housing` 0.341 and 0.210).
- It predicts one sample in 1.13 to 2.04 times `"cuda"`'s time (`california-housing`'s in 0.93) and a batch in 1.07 to 1.26 times (`california-housing`'s and `shakespeare`'s in 0.90 and 0.92), the graph networks in 1.19 times: a call's submit and its wait, which the plan names.

### A submit's end from the GPU's word on `"vulkan"`, 2026-12-22

Step 3 of [time between kernels on `"vulkan"`](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md) ([what was found](../../docs/plans/done/2026-12-22-vulkan-time-between-kernels.md#step-3-a-submits-end-from-the-gpus-word-what-was-found-2026-12-22)), on the machine above: a read's wait ends once the GPU has written its submit's number into a word of host memory (`src/backend/vulkan/device/waits.js`), not once Vulkan's semaphore says so. Before (the sources and bundles of `c608d4bf`) and after, alternated, two rounds each. `kernels/vulkan-spans.mjs --backends vulkan,cuda`: µs from `submit()`'s call to its resolve, ms a call by the clock with the GPU's busy time in brackets, and the calls into Vulkan a call makes, the lesser of the two rounds; `"cuda"`'s clock the least of its four runs:

| Benchmark | | Resolved before (µs) | After | Clock before (ms) | After | Calls before | After | `"cuda"` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | a prediction of 1 | 74 | 52 | 0.128 (0.012) | 0.114 (0.014) | 19 | 14 | 0.068 |
|  | a prediction of 128 | 105 | 82 | 0.165 (0.042) | 0.152 (0.043) | 42 | 16 | 0.108 |
| `mnist-cnn` | a prediction of 1 | 81 | 63 | 0.121 (0.030) | 0.120 (0.032) | 34 | 15 | 0.067 |
|  | a prediction of 128 | 211 | 194 | 0.268 (0.156) | 0.259 (0.160) | 130 | 26 | 0.232 |
| `fashion-mnist` | a prediction of 1 | 57 | 41 | 0.087 (0.012) | 0.073 (0.014) | 28 | 14 | 0.059 |
|  | a prediction of 128 | 95 | 78 | 0.142 (0.043) | 0.151 (0.044) | 47 | 16 | 0.117 |
| `cifar10` | a prediction of 1 | 73 | 55 | 0.104 (0.027) | 0.089 (0.029) | 35 | 15 | 0.058 |
|  | a prediction of 128 | 198 | 178 | 0.275 (0.145) | 0.265 (0.145) | 126 | 25 | 0.233 |
| `cifar10-cnn` | a prediction of 1 | 91 | 68 | 0.133 (0.040) | 0.107 (0.041) | 41 | 16 | 0.072 |
|  | a prediction of 128 | 412 | 376 | 0.502 (0.341) | 0.473 (0.343) | 280 | 43 | 0.422 |
| `cifar100` | a prediction of 1 | 73 | 55 | 0.104 (0.027) | 0.087 (0.028) | 36 | 15 | 0.061 |
|  | a prediction of 128 | 221 | 198 | 0.311 (0.141) | 0.297 (0.143) | 115 | 24 | 0.264 |
| `california-housing` | a prediction of 1 | 64 | 42 | 0.097 (0.013) | 0.071 (0.015) | 23 | 14 | 0.047 |
|  | a prediction of 64 | 61 | 46 | 0.089 (0.016) | 0.088 (0.018) | 26 | 14 | 0.049 |
| `shakespeare` | a prediction of 1 | 168 | 150 | 0.216 (0.115) | 0.213 (0.117) | 105 | 23 | 0.156 |
|  | a prediction of 64 | 687 | 671 | 0.982 (0.351) | 0.986 (0.351) | 214 | 34 | 0.916 |

`inference/inference.mjs --devices gpu --frameworks gradweaver`: ms a call of `"vulkan"`, the two runs before and the two after, the lesser after as a multiple of the lesser before; `"cuda"`'s four runs, and the lesser after as a multiple of their least:

| Benchmark | Batch | Before | After | After / before | `"cuda"` | After / `"cuda"` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 1 | 0.091, 0.098 | 0.079, 0.096 | 0.87 | 0.050, 0.105, 0.101, 0.071 | 1.58 |
|  | 128 | 0.129, 0.130 | 0.114, 0.131 | 0.88 | 0.101, 0.116, 0.113, 0.123 | 1.13 |
| `mnist-cnn` | 1 | 0.114, 0.116 | 0.116, 0.109 | 0.95 | 0.065, 0.094, 0.078, 0.084 | 1.67 |
|  | 128 | 0.256, 0.250 | 0.249, 0.232 | 0.93 | 0.221, 0.228, 0.234, 0.220 | 1.05 |
| `fashion-mnist` | 1 | 0.087, 0.089 | 0.083, 0.084 | 0.96 | 0.041, 0.087, 0.041, 0.068 | 2.04 |
|  | 128 | 0.123, 0.124 | 0.113, 0.114 | 0.92 | 0.095, 0.118, 0.118, 0.123 | 1.18 |
| `cifar10` | 1 | 0.110, 0.115 | 0.114, 0.091 | 0.83 | 0.063, 0.082, 0.083, 0.067 | 1.44 |
|  | 128 | 0.270, 0.273 | 0.261, 0.241 | 0.89 | 0.227, 0.245, 0.230, 0.234 | 1.06 |
| `cifar10-cnn` | 1 | 0.110, 0.134 | 0.108, 0.127 | 0.98 | 0.078, 0.084, 0.104, 0.095 | 1.37 |
|  | 128 | 0.467, 0.468 | 0.444, 0.447 | 0.95 | 0.422, 0.418, 0.418, 0.424 | 1.06 |
| `cifar100` | 1 | 0.103, 0.106 | 0.094, 0.106 | 0.91 | 0.060, 0.096, 0.075, 0.085 | 1.56 |
|  | 128 | 0.302, 0.297 | 0.298, 0.285 | 0.96 | 0.266, 0.265, 0.275, 0.282 | 1.08 |
| `california-housing` | 1 | 0.086, 0.079 | 0.073, 0.082 | 0.92 | 0.051, 0.095, 0.097, 0.092 | 1.43 |
|  | 64 | 0.089, 0.086 | 0.061, 0.072 | 0.71 | 0.094, 0.045, 0.050, 0.064 | 1.34 |
| `shakespeare` | 1 | 0.232, 0.234 | 0.233, 0.218 | 0.94 | 0.212, 0.187, 0.183, 0.198 | 1.19 |
|  | 64 | 0.997, 0.886 | 1.012, 0.974 | 1.10 | 0.937, 0.944, 0.919, 0.909 | 1.07 |

`training/compare.mjs --devices gpu --frameworks gradweaver --runs 5`, ms a training step of `"vulkan"` before and after, and `"cuda"`'s four runs:

| Benchmark | Before | After | `"cuda"` |
| --- | ---: | ---: | ---: |
| `mnist` | 0.514, 0.485 | 0.526, 0.489 | 0.542, 0.514, 0.558, 0.493 |
| `mnist-cnn` | 0.743, 0.744 | 0.745, 0.745 | 0.821, 0.825, 0.826, 0.834 |
| `fashion-mnist` | 0.419, 0.472 | 0.443, 0.424 | 0.467, 0.450, 0.432, 0.491 |
| `cifar10` | 0.900, 0.917 | 0.787, 0.902 | 0.907, 0.912, 0.894, 0.937 |
| `cifar10-cnn` | 1.203, 1.204 | 1.207, 1.209 | 1.300, 1.309, 1.299, 1.315 |
| `cifar100` | 0.903, 0.763 | 0.938, 0.906 | 0.974, 0.904, 0.969, 0.786 |
| `california-housing` | 0.206, 0.176 | 0.237, 0.182 | 0.202, 0.193, 0.332, 0.200 |
| `shakespeare` | 1.512, 1.516 | 1.517, 1.522 | 1.552, 1.525, 1.560, 1.537 |

Then, after step 3, one after another within five minutes: `2026-12-22-ends-by-word-inference-gpu.json` (`inference.mjs --devices gpu`, every framework; the website's speed comparison shows it now, its training tables stay step 6's) and `2026-12-22-ends-by-word-zoo-graphs.json` (`zoo/zoo.mjs gcn gat --backends cuda,vulkan --precisions float32`), and `large/large-clock.mjs --backends cuda,vulkan`. Milliseconds a prediction, `"vulkan"`'s of step 6 (the section above) in brackets:

| Benchmark | `"cuda"`, one | `"vulkan"`, one | Batch | `"cuda"`, the batch | `"vulkan"`, the batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 0.038 | 0.092 (0.098) | 128 | 0.098 | 0.129 (0.133) |
| `mnist-cnn` | 0.066 | 0.101 (0.126) | 128 | 0.220 | 0.226 (0.259) |
| `fashion-mnist` | 0.041 | 0.060 (0.086) | 128 | 0.096 | 0.111 (0.123) |
| `cifar10` | 0.056 | 0.080 (0.092) | 128 | 0.228 | 0.246 (0.261) |
| `cifar10-cnn` | 0.095 | 0.105 (0.132) | 128 | 0.423 | 0.448 (0.470) |
| `cifar100` | 0.096 | 0.097 (0.115) | 128 | 0.276 | 0.285 (0.302) |
| `california-housing` | 0.076 | 0.083 (0.086) | 64 | 0.053 | 0.066 (0.079) |
| `shakespeare` | 0.180 | 0.203 (0.236) | 64 | 0.897 | 0.956 (0.890) |

The graph networks (ms a training step / a prediction): the GCN 1.38 / 0.31 on `"vulkan"` (1.37 / 0.34 in step 6), 1.34 / 0.29 on `"cuda"`, 1.04 / 0.27 in PyTorch; the GAT 2.08 / 0.52 (2.07 / 0.55), 2.11 / 0.47 and 2.69 / 0.78. The large networks (ms a training step / a prediction of the batch): ResNet-50 in float32 40.54 / 11.67 on `"vulkan"` (40.57 / 11.70), 42.77 / 12.09 on `"cuda"`; in bfloat16 19.51 / 5.04 (19.49 / 5.04), 20.94 / 5.37; GPT-2 small in bfloat16 86.99 / 25.76 (87.45 / 25.95), 85.07 / 25.02.

- `submit()` resolves 15 to 36 µs sooner on every prediction; for one sample, 15 to 25 µs beyond `vkQueueSubmit`'s time and the GPU's work together, from 34 to 49. A prediction's calls into Vulkan fall to 14 to 43 (the semaphore read every 16th poll), the GPU's busy time grows by 0 to 4 µs (the barrier and the fill before the word), and `vkQueueSubmit` takes 10 to 14 µs, as before.
- A prediction takes 0.83 to 0.98 times its time before for one sample and 0.71 to 0.96 for a batch (`shakespeare`'s 1.10, whose two runs before differ by 12%); training is the same (the steps the GPU decides within 0.5%), and so are the large networks (within 1% of step 6's).
- `vulkan-spans.mjs`'s own training steps moved by up to 7% either way (`shakespeare`'s 1.61 to 1.51 ms, `cifar10-cnn`'s 1.20 to 1.26): the tool wraps every call into Vulkan, and the semaphore is called far less often now. `compare.mjs`, which wraps nothing, finds them the same.
- A submit made at once after the word of the one before, before NVIDIA's driver has told that one's end, takes 35 µs in `vkQueueSubmit` (a scratch test of 1,000 such submits; 10 after the semaphore). A prediction's next submit comes after tens of µs of the host's own work, when the driver has told it: in the runs above `vkQueueSubmit` keeps to 10 to 14 µs.
- `"vulkan"` predicts one sample in 1.01 to 1.54 times `"cuda"`'s time in the closing run (`mnist`'s in 2.43: `"cuda"`'s 0.038 ms is the least it has taken, 0.050 to 0.105 in its four runs above), a batch in 1.03 to 1.32 times, 1 to 59 µs more a call: the host's side of a submit, which the plan names.

### WebGPU beside `"vulkan"`, 2026-12-22

[WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md), step 1, on the machine above at commit `7cb05a5b`: `2026-12-22-webgpu-zoo.json` (`zoo/zoo.mjs gpt2 bert-base deit-tiny convnext-tiny unet resnet18 lstm gcn translator --backends webgpu,vulkan --precisions float32`; `"webgpu"` through Dawn, the `webgpu` package 0.6.2, on Direct3D 12) and `2026-12-22-webgpu-zoo-browser.json` (`zoo/zoo-browser.mjs` of the same networks, `--batches 10 --runs 2 --warm-up 4`, Chromium 159). Milliseconds a float32 training step / a prediction of the zoo's batch:

| Network | Chromium, `"webgpu"` | Node, `"webgpu"` | Node, `"vulkan"` |
| --- | ---: | ---: | ---: |
| `resnet18` | 4.95 / 1.67 | 4.93 / 1.65 | 4.40 / 1.27 |
| `convnext-tiny` | 203.36 / 58.38 | 200.06 / 58.50 | 192.03 / 57.29 |
| `deit-tiny` | 128.34 / 48.23 | 128.31 / 48.88 | 133.72 / 36.12 |
| `bert-base` | 169.66 / 55.43 | 169.34 / 55.92 | 159.61 / 49.05 |
| `gpt2` | 131.09 / 42.63 | 131.55 / 41.90 | 122.33 / 40.82 |
| `unet` | 36.19 / 11.43 | 35.47 / 11.47 | 34.06 / 10.77 |
| `translator` | 17.64 / 5.13 | 17.58 / 5.26 | 13.66 / 3.76 |
| `lstm` | 8.30 / 6.18 | 12.42 / 8.40 | 7.05 / 1.93 |
| `gcn` | 3.36 / 0.61 | 2.11 / 0.49 | 1.27 / 0.32 |

- In 16 bits `"webgpu"` is no faster (`zoo.mjs bert-base resnet18 deit-tiny unet --backends webgpu --precisions float32,bfloat16,float16`): `bert-base` 166.64 / 55.19 in float32, 175.08 / 59.84 in bfloat16, 167.26 / 57.39 in float16; `resnet18` 4.84 / 1.73, 5.19 / 2.06, 5.17 / 2.05; `deit-tiny` 127.50 / 48.32, 144.78 / 54.55, 135.80 / 51.86; `unet` 35.34 / 11.39, 36.11 / 11.98, 35.53 / 11.66. WebGPU has no matrix units, the RTX 3090 calculates f16 no faster than f32 without them, and bfloat16 is held in f32 there.
- Kernel by kernel (`zoo/zoo-beside.mjs`, GPU ms / dispatches of `"webgpu"` against `"vulkan"`): `deit-tiny`'s prediction spends 16.06 ms in `softmax.rows`, 5.4 in `matmulTransposed.tiled` of the scores and 0.5 in transposes on `"webgpu"`, 4.62 in `attention.tiles` on `"vulkan"`; `bert-base`'s 4.9 + 1.7 + 0.4 against 1.6. The `lstm`'s prediction makes 1,599 dispatches on both, 999 of them `slice.copy` (2.86 ms against 0.51); its training step 2,858 against 2,653. `dense.tiled` is faster on `"webgpu"`: `deit-tiny`'s step 14.0 ms against 21.9, `gpt2`'s 19.8 against 24.5. `reduceSum.split`: `convnext-tiny`'s step 240 dispatches on `"webgpu"` against 55 and 65 of `reduceSum.ofFused` on `"vulkan"`.
- The host's side (`node:inspector` at 50 µs, the LSTM's predictions in Node): of 9.78 ms a prediction, Dawn's native calls take 2.5 ms recording its 1,599 dispatches and 2.0 ms in `queue.submit()`; the GCN's step spends 1.39 ms in `queue.writeBuffer()` of its 15.5 MB of features (`"vulkan"`: 0.66 ms copying them into mapped memory).
- The adapters: Chromium 159 and Dawn in Node offer `subgroups` (32 to 32), `subgroup-size-control`, `shader-f16`, `timestamp-query` and 32 KB of workgroup memory; Firefox 162 headless no adapter.

### Attention by tiles on WebGPU, 2026-12-22

[WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md), step 2: float32 attention and its gradient by tiles on `"webgpu"` where the adapter has `subgroups` (here: Chromium 159 and Dawn in Node, subgroups of 32, 32 KB of workgroup memory, so heads of 64 in tiles of 16 rows). `2026-12-22-webgpu-tiles.json` (`zoo/zoo.mjs gpt2 bert-base deit-tiny translator smollm-135m --backends webgpu,vulkan --precisions float32 --frameworks gradweaver`) and `2026-12-22-webgpu-tiles-browser.json` (`zoo/zoo-browser.mjs` of the same networks, `--batches 10 --runs 2 --warm-up 4`, Chromium 159 headless). Milliseconds of a training step / a prediction; before: step 1's baselines above.

| Network | Chromium, before | Chromium | Node, `"webgpu"`, before | Node, `"webgpu"` | Node, `"vulkan"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deit-tiny` | 128.34 / 48.23 | 124.61 / 31.08 | 128.31 / 48.88 | 123.84 / 31.11 | 133.07 / 35.75 |
| `bert-base` | 169.66 / 55.43 | 170.84 / 50.47 | 169.34 / 55.92 | 168.68 / 50.49 | 158.66 / 48.57 |
| `gpt2` | 131.09 / 42.63 | 127.25 / 39.92 | 131.55 / 41.90 | 126.54 / 38.73 | 121.18 / 40.50 |
| `translator` | 17.64 / 5.13 | 16.78 / 4.99 | 17.58 / 5.26 | 16.77 / 5.13 | 13.66 / 3.90 |
| `smollm-135m` | | 168.47 / 52.60 | | 163.67 / 53.22 | 151.26 / 49.31 |

- Predictions gain most: `deit-tiny`'s 36%, now faster than `"vulkan"`'s; `bert-base`'s 10%, `gpt2`'s 6 to 8%. Training steps 0 to 5%.
- Kernel by kernel (`zoo/zoo-beside.mjs bert-base translator`, a training step; its timed device asks for `subgroups` and the workgroup memory since this step, and ran the row kernels before): on the GPU the kernels by tiles take 1.4 to 1.5 times `"vulkan"`'s. `bert-base`: `attentionGrad.tiles` 12.70 ms (36 dispatches) against 8.85, `attention.tiles` 2.44 against 1.59; without tiles it spent 4.69 ms in `softmax.rows`, 1.56 in transposes and 6.2 and 2.4 more in products and generated kernels, about what the kernels by tiles in tiles of 16 take: its step did not change. The `translator`'s heads of 32, in tiles of 32 on both backends: `attentionGrad.tiles` 0.68 ms against 0.48, `attention.tiles` 0.20 against 0.13.
- Not the cause: Dawn's robustness and its zeroing of workgroup memory, each turned off for `zoo-beside.mjs`'s device (`enable-dawn-features=disable_robustness`, `disable_workgroup_init`): `bert-base`'s `attentionGrad.tiles` 12.66 and 12.50 ms, `attention.tiles` 2.52 and 2.41. The WGSL is the same on both backends; Dawn writes HLSL for Direct3D 12, which compiles it.

### Slices read where they are used, 2026-12-23

[WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md), step 3: a slice whose part only plain fused groups read is read by them through a view of its source (`src/core/compiler/views.js`), on `"webgpu"`, `"vulkan"` and `"cuda"`. `2026-12-23-webgpu-views.json` (`zoo/zoo.mjs lstm gru translator smollm-135m resnet18 --backends webgpu,vulkan --precisions float32 --frameworks gradweaver`, the second of two rounds) and `2026-12-23-webgpu-views-browser.json` (`zoo/zoo-browser.mjs` of the same networks, `--batches 10 --runs 2 --warm-up 4`, Chromium 159 headless). Before: the same from a worktree of the commit before (step 2's), alternated with after, the same hour; in Node the better of two rounds of each.

| Network | Chromium, before | Chromium | Node, `"webgpu"`, before | Node, `"webgpu"` | Node, `"vulkan"`, before | Node, `"vulkan"` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | 8.82 / 6.22 | 6.97 / 2.76 | 12.02 / 8.44 | 8.74 / 3.50 | 6.65 / 1.92 | 4.13 / 1.33 |
| GRU | 9.06 / 6.67 | 6.12 / 1.98 | 12.08 / 9.41 | 7.77 / 2.59 | 7.23 / 1.92 | 3.89 / 1.06 |
| Translator | 16.83 / 5.01 | 16.67 / 4.89 | 16.63 / 4.98 | 16.60 / 5.06 | 13.56 / 3.90 | 13.60 / 3.78 |
| SmolLM-135M | 168.91 / 52.53 | 168.50 / 52.50 | 162.40 / 52.57 | 162.23 / 52.55 | 150.83 / 48.99 | 150.78 / 49.01 |
| ResNet-18 | 5.10 / 1.68 | 5.09 / 1.68 | 4.86 / 1.68 | 4.79 / 1.64 | 4.36 / 1.23 | 4.32 / 1.23 |

- The slices of a training step (`plan()` on `"webgpu"`): `lstm` 999 to none (3,240 steps to 2,041), `gru` 1,402 to 5 (3,669 to 2,072), `smollm-135m` 330 to 300, `gpt2` 36 to 24, `translator` 27 to 18, `resnet18` 8 to none.
- The GRU's prediction on `"webgpu"` in Node took 3.45 ms in the first round and 2.59 in the second (the LSTM's 3.63 and 3.50): a prediction of many small dispatches varies with the host.
- Kernel by kernel (`zoo/zoo-beside.mjs lstm --predict`, and a training step): a prediction is 600 dispatches on both backends, 1.52 ms of GPU time on `"webgpu"` against 1.23 on `"vulkan"`, 3.52 ms by the clock against 1.33: the rest is the host's cost of a dispatch through Dawn. A training step: 1,859 dispatches against 1,654 (1,021 generated kernels against 816, and 229 of `concat.copy` on both), 5.72 ms of GPU time against 4.11, 9.39 by the clock against 4.14.

### The products' blocks on WebGPU, 2026-12-23

[WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md), step 4: on `"webgpu"`, blocks of 8 × 8 and 8 × 4 results an invocation where the adapter's workgroup memory holds tiles of 128 (Direct3D 12's 32 KB), a split product's passes in 4 × 4, and blocks of 4 × 4 down to 64 workgroups (`src/backend/webgpu/device/target.js`, `shaders/blocks.js`). `2026-12-23-webgpu-blocks.json` (`zoo/zoo.mjs resnet18 convnext-tiny deit-tiny bert-base gpt2 unet translator lstm gcn --backends webgpu --precisions float32 --frameworks gradweaver`) and `2026-12-23-webgpu-blocks-browser.json` (`zoo/zoo-browser.mjs` of the same, `--batches 10 --runs 2 --warm-up 4`, Chromium 159 headless), the rule as taken, once. Three runs before them, each of variants from worktrees alternated with step 3's commit (A), the same hour, in Node two rounds (the better of the two below) and then each in Chromium; ms of a step / a prediction:

| Network | A | B: blocks of 8 rows | C: B with 64 workgroups | E: B, split passes in 4 × 4 | I: E, blocks of 4 × 4 down to 64 workgroups |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 4.78 / 1.65 | 4.78 / 1.64 | 5.21 / 1.92 | 4.76 / 1.64 | 4.75 / 1.63 |
| ConvNeXt-Tiny | 197.19 / 57.85 | 195.39 / 56.83 | 203.25 / 59.25 | 194.93 / 56.75 | 195.48 / 56.81 |
| DeiT-tiny | 122.85 / 30.77 | 127.93 / 30.62 | 147.18 / 38.30 | 122.72 / 30.65 | 122.94 / 30.61 |
| BERT-base | 169.24 / 50.48 | 163.22 / 48.49 | 159.49 / 48.04 | 163.28 / 48.46 | 163.78 / 48.44 |
| GPT-2 small | 127.71 / 38.86 | 122.79 / 37.17 | 122.75 / 37.78 | 123.27 / 37.08 | 123.32 / 37.08 |
| U-Net | 35.09 / 11.40 | 35.36 / 11.47 | 36.82 / 11.50 | 35.25 / 11.48 | 35.08 / 11.31 |
| Translator | 16.70 / 5.07 | 17.24 / 5.02 | 15.00 / 4.01 | 16.67 / 5.09 | 14.01 / 3.77 |
| LSTM | | | | 8.37 / 3.45 | 8.62 / 3.41 |
| GRU | | | | 7.64 / 2.43 | 7.81 / 2.46 |
| GCN | | | | 2.13 / 0.52 | 2.21 / 0.50 |

- A, B and C: the first run (Node, 2 rounds). E and I: ConvNeXt-Tiny, DeiT-tiny, BERT-base and GPT-2 from the second run, whose I let blocks smaller than 4 × 4 make 64 workgroups too (the same blocks for these networks' products); the others from the third, of the rule as taken. A in the second and third runs: within 1% of the first (ResNet-18 4.76 / 1.65 and 4.77 / 1.64, the translator 16.73 / 5.09 and 16.70 / 5.02); A of the LSTM, GRU and GCN in the third run: 8.44 / 3.54, 7.70 / 2.45, 2.13 / 0.50.
- In Chromium the same order: A against I, BERT-base 172.11 / 50.94 to 165.83 / 48.71, GPT-2 128.55 / 39.98 to 123.67 / 38.15, the translator 16.89 / 5.00 to 14.10 / 3.66; C's DeiT-tiny 148.38 / 38.53 against A's 125.14 / 31.34.
- Kernel by kernel (`zoo/zoo-beside.mjs deit-tiny`, a training step, A and B): `matmulTransposed.split` 19.45 ms to 24.61 (146 dispatches each), the rest within 0.4 ms. The translator's prediction (`--predict`, A and C): `dense.tiled` 2.98 ms in 43 dispatches to 2.48 in 49, and `dense.split`'s 0.52 ms in 12 gone (with 64 workgroups for the splits too, those products no longer split).
- Products one shape at a time (a scratch tool, several products of a shape a step read through a slice of one element, a step's own cost taken off, the better of two rounds; ms a product, A's target against E's): GPT-2's head (2,048 × 768 × 50,257) 9.71 to 8.25, BERT-base's 4,096 × 768 × 3,072 0.977 to 0.941 and 4,096 × 3,072 × 768 1.045 to 0.983; DeiT-tiny's weights' gradients (192 × 25,216 × 768 and 192 × 25,216 × 576, split) 0.466 and 0.383, which took 0.699 and 0.541 with split passes in 8 × 4; the translator's 2,048 × 256 × 256 0.066 in blocks of 2 × 4 for 256 workgroups and 0.023 in 4 × 4 for 128. A shape measured alone varied by up to 30% from one round to the next.

### A value's statistics as one unit on WebGPU, 2026-12-23

[WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md), step 5: on `"webgpu"`, a batch normalization's mean and variance from one read of x (`src/core/compiler/statistics.js`; `src/backend/webgpu/kernels/statistics.js`, `shaders/statistics.js`: the moments in passes of their own, their chunks merged, then the mean and the variance), taken; and `"vulkan"`'s sums that work out the element-wise work before them (`src/core/compiler/prologues.js`), built for `"webgpu"` in two passes and not taken. `2026-12-23-webgpu-statistics.json` (`zoo/zoo.mjs resnet18 mobilenet-v3-small efficientnet-b0 unet deit-tiny --backends webgpu --precisions float32 --frameworks gradweaver`, C's first round) and `2026-12-23-webgpu-statistics-browser.json` (`zoo/zoo-browser.mjs` of the same, `--batches 10 --runs 2 --warm-up 4`, Chromium 159.0.4402.78 headless, C's first run). Two runs, each of a variant alternated with step 4's commit from a worktree (A), the same hour, two rounds in Node (the better of the two below); ms of a step / a prediction:

| Network | A | B: the sums of work and the statistics | A | C: the statistics alone, as taken |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 4.72 / 1.63 | 4.76 / 1.64 | 4.75 / 1.63 | 4.69 / 1.65 |
| MobileNet-V3-small | 39.26 / 10.07 | 40.21 / 10.26 | 39.31 / 10.04 | 37.97 / 10.10 |
| EfficientNet-B0 | 83.14 / 22.33 | 85.16 / 22.75 | 83.26 / 22.22 | 80.32 / 22.19 |
| ConvNeXt-Tiny | 195.70 / 56.88 | 200.77 / 57.01 | | |
| DeiT-tiny | 123.07 / 30.68 | 128.09 / 30.71 | 122.68 / 30.56 | 123.10 / 30.69 |
| BERT-base | 163.56 / 48.39 | 167.49 / 48.63 | | |
| GPT-2 small | 123.78 / 37.08 | 125.29 / 37.11 | | |
| U-Net | 35.26 / 11.32 | 35.04 / 11.41 | 35.11 / 11.37 | 34.71 / 11.42 |
| Translator | 14.12 / 3.79 | 14.47 / 3.65 | | |
| LSTM | 8.65 / 3.52 | 8.57 / 3.43 | | |

- Kernel by kernel (`zoo/zoo-beside.mjs deit-tiny`, a training step, A and B): the split sums (`reduceSum.split`) 5.434 ms in 246 dispatches to 2.280 in 126, beside `reduceSum.ofFused` 6.061 in 120 (each sum of work two passes); the generated kernels 15.086 ms in 350 dispatches to 16.728 in 377, and the slice copies 1.170 in 27 to 1.735 in 39 (a unit that works out the work before a sum reads no views: `canView()` of `src/backend/gpu/elementwise.js`). The GPU's time 116.231 ms in 1,126 dispatches to 121.650 in 1,165, by the clock 122.24 to 128.62. `"vulkan"`'s sums of work, in one pass each, the same in both: `reduceSum.ofFused` 5.76 and 5.52 ms in 60 dispatches.
- In Chromium (159.0.4402.78), a run of A and B, then A, C, A and C alternated; ms of a step: MobileNet-V3-small A 72.78, 73.81 and 74.27, B 76.49, C 70.72 and 71.90; DeiT-tiny A 218.64, 218.24 and 223.33, B 239.36, C 216.67 and 210.73; ResNet-18 A 10.41 to 10.51, C 10.40 and 10.27; U-Net A 66.29 to 67.37, B 64.25, C 64.64 and 66.13. EfficientNet-B0's step varied with the same code (A 96.38, then 124.98 and 127.72; B 162.77; C 94.41 and 93.43): not counted.
- Chromium, with step 4's code (A), took 1.6 to 2 times as long on the networks of many small dispatches as in `2026-12-23-webgpu-blocks-browser.json` (02:48 that night, Edge 159.0.4402.72; Edge had updated itself to 159.0.4402.78 between, which this section first took for the cause: the next one found 159.0.4402.72 and Chrome as slow): ResNet-18 5.14 ms a step and 10.41 to 10.51, DeiT-tiny 124.03 and 218.24 to 223.33, U-Net 36.16 and 66.29 to 67.37, the translator 14.18 and 26.70, the LSTM 7.15 and 11.40; the large networks 1 to 9% longer (BERT-base 165.86 and 168.34, GPT-2 small 123.69 and 132.51, ConvNeXt-Tiny 201.29 and 218.92). Neither the device's optional features (none asked for: ResNet-18 10.62 ms) nor Edge's efficiency mode (`--disable-features=UseEcoQoSForBackgroundProcess,msEfficiencyMode,msSleepingTabs,IntensiveWakeUpThrottling,CalculateNativeWinOcclusion`: 10.43, and 10.27 without) is the cause. `edge://gpu`: WebGPU on Direct3D 12, the RTX 3090.

### The goal measured again on WebGPU, 2026-12-23

[WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md), step 6: the zoo's sixteen networks of the GPU on `"webgpu"` and `"vulkan"` in Node, then on `"webgpu"` in Chromium, now and at the plan's start (step 1's commit, from a worktree), two rounds alternated (Node now, Node at the start, Chromium now, Chromium at the start). `2026-12-23-webgpu-goal.json` (`zoo/zoo.mjs gpt2 bert-base deit-tiny smollm-135m translator resnet18 mobilenet-v3-small efficientnet-b0 convnext-tiny unet ddpm tcn lstm gru gcn gat --backends webgpu,vulkan --precisions float32 --frameworks gradweaver`, the first round), `2026-12-23-webgpu-goal-browser.json` (`zoo/zoo-browser.mjs` of the same, `--batches 10 --runs 2 --warm-up 4`, Edge 159.0.4402.78 headless, the first round) and `2026-12-23-webgpu-goal-gpu.json` (`training/compare.mjs --devices gpu --frameworks gradweaver`: the eight benchmarks). The better of the two rounds, ms of a step / a prediction:

| Network | Chromium, start | Chromium | Node, start | Node | Node, `"vulkan"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 10.6 / 3.27 | 10.2 / 3.25 | 4.85 / 1.65 | 4.70 / 1.64 | 4.34 / 1.24 |
| MobileNet-V3-small | 75.5 / 17.3 | 70.6 / 17.2 | 41.0 / 10.1 | 38.0 / 10.1 | 36.9 / 8.84 |
| EfficientNet-B0 | 110.9 / 36.8 | 93.1 / 36.6 | 85.7 / 22.2 | 80.4 / 22.3 | 79.4 / 20.1 |
| ConvNeXt-Tiny | 213.6 / 58.2 | 213.1 / 57.0 | 199.0 / 58.4 | 196.2 / 57.1 | 192.2 / 57.3 |
| U-Net | 65.5 / 19.8 | 65.8 / 18.9 | 35.4 / 11.5 | 34.9 / 11.4 | 33.8 / 10.8 |
| DDPM's U-Net | 212.9 / 66.6 | 210.5 / 64.2 | 209.0 / 66.8 | 206.9 / 64.5 | 202.8 / 65.5 |
| DeiT-tiny | 217.7 / 49.5 | 211.0 / 36.4 | 127.8 / 48.4 | 122.7 / 30.6 | 133.4 / 35.8 |
| BERT-base | 170.9 / 55.4 | 166.4 / 48.6 | 167.9 / 55.5 | 163.0 / 48.2 | 158.8 / 48.6 |
| GPT-2 small | 137.7 / 47.3 | 135.3 / 43.3 | 131.1 / 42.0 | 121.8 / 37.0 | 121.7 / 40.4 |
| SmolLM-135M | 202.3 / 113.3 | 199.1 / 104.3 | 168.8 / 58.7 | 161.3 / 51.7 | 150.8 / 49.1 |
| Translator | 28.8 / 11.2 | 24.8 / 7.28 | 17.6 / 5.28 | 14.1 / 3.68 | 13.7 / 3.91 |
| TCN | 3.23 / 0.79 | 3.25 / 0.79 | 1.38 / 0.40 | 1.37 / 0.40 | 1.02 / 0.24 |
| LSTM | 14.2 / 9.43 | 11.4 / 4.60 | 12.0 / 8.34 | 8.58 / 3.43 | 4.17 / 1.34 |
| GRU | 14.5 / 10.3 | 10.2 / 3.23 | 12.2 / 8.99 | 7.77 / 2.43 | 3.89 / 1.06 |
| GCN | 3.54 / 1.01 | 3.51 / 0.99 | 2.11 / 0.52 | 2.14 / 0.49 | 1.32 / 0.31 |
| GAT | 4.97 / 1.61 | 5.09 / 1.63 | 2.61 / 0.87 | 2.62 / 0.86 | 2.04 / 0.52 |

- The two rounds: in Node within 0.2% of each other at the median (the worst 1.5% for a step, 6.1% for the GCN's prediction), in Chromium 1.3% (the worst 8.0% for EfficientNet-B0's step, 10.8% for the GRU's prediction).
- Kernel by kernel (`zoo/zoo-beside.mjs`), the networks still above 1.1 times `"vulkan"`'s time in Node: the predictions of ResNet-18 (by the clock 1.661 ms against 1.226; the GPU 1.198 ms in 93 dispatches against 1.122 in 94), MobileNet-V3-small (10.123 against 8.794; 8.791 in 174 against 8.295 in 175) and EfficientNet-B0 (22.099 against 19.958; 19.855 in 274 against 19.202 in 275); the LSTM's prediction (3.430 against 1.342; 1.505 in 600 against 1.242 in 600) and step (1,859 dispatches against 1,654), the GRU's step (1,685 against 1,671), the TCN's (140 against 115), the GAT's (183 against 195) and the GCN's prediction (0.497 against 0.317; 27 dispatches each). ResNet-18's training step: 399 dispatches against 346 (`statistics.moments` 45 against 15, `reduceSum.split` 38 against 14, `"vulkan"`'s 5 `reduceSum.ofFused`). On `"webgpu"` the tool's GPU sum varies from run to run (ResNet-18's step 16.9 ms and 8.4, by the clock 4.8): a pass a dispatch, as it times them, lengthens the small kernels on Direct3D 12, so its counts and clock are what it gives there. Its clock of the GCN's and the GAT's steps (10.1 and 6.8 ms) is not `zoo.mjs`'s (2.14 and 2.62).
- In the same predictions, on both backends: 10 `concat.copy` dispatches (the pads of the ports' `ZeroPadding2D` before their strided convolutions, two per pad) take 2.007 ms of MobileNet-V3-small's 8.791 (`"vulkan"` 1.921 of 8.295) and 2.751 of EfficientNet-B0's 19.855 (2.715 of 19.202).
- The eight benchmarks, `"webgpu"` against `2026-12-22-goal-gpu.json` (ms a step): MNIST 0.703 to 0.698, MNIST's convolutional network 0.855 to 0.841, Fashion-MNIST 0.631 to 0.627, CIFAR-10 1.160 to 1.033, its convolutional network 1.288 to 1.299, CIFAR-100 1.213 to 1.124, California housing 0.445 to 0.423, Shakespeare 1.838 to 1.745; `"cuda"`, whose code did not change, -25 to +6.5%. As times `"js"` on one thread (`2026-12-22-cpu-1-thread.json`): `"webgpu"` 96 (92 then), `"cuda"` 112 (108), `"vulkan"` 125 (110, its replays since).
- Chromium on this machine, every build alike since that morning (ResNet-18's step, `zoo-browser.mjs` through each browser's own executable): Edge 159.0.4402.72 10.29 ms, 159.0.4402.78 10.2, Chrome 159.0.8154.113 10.38, against 5.14 at 02:48; with Windows' timer resolution held at 1 ms (a process of `timeBeginPeriod(1)` beside it) 10.33; with the browser on the CPU's performance cores alone (affinity 0xFFFF, which its processes inherit) 10.23. Node's Dawn: 4.70.

### The zoo for the release, 2026-12-23

`2026-12-23-release-zoo.json` (`zoo/zoo.mjs --backends cuda,vulkan,webgpu`), [the first release](../../docs/plans/2026-12-14-first-release.md), step 11 refreshed: every network of the zoo on the GPU backends in both precisions, beside PyTorch on CUDA the same hour (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1), at commit `b9abfb4f`, in 38 minutes. Milliseconds a training step (the predictions are in the file, and on the website's Speed comparison, [Real networks](../../docs/website/pages/docs/comparison.html#real-networks)):

| | float32: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch | bfloat16: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 4.92 | 5.07 | 4.65 | 6.68 | 5.67 | 3.60 | 5.03 | 9.53 |
| MobileNetV3-Small | 39.7 | 36.8 | 38.1 | 34.6 | 33.1 | 28.0 | 42.8 | 29.1 |
| EfficientNet-B0 | 86.5 | 79.6 | 80.5 | 82.3 | 69.3 | 60.4 | 91.1 | 58.3 |
| BERT-base | 159.1 | 159.6 | 164.1 | 137.3 | 63.8 | 63.1 | 171.5 | 63.3 |
| ConvNeXt-Tiny | 221.3 | 191.4 | 196.6 | 226.7 | 160.9 | 124.9 | 208.8 | 79.9 |
| DeiT-tiny | 140.6 | 134.0 | 123.7 | 114.9 | 73.4 | 68.7 | 143.9 | 53.2 |
| the U-Net | 34.7 | 33.9 | 35.0 | 21.6 | 13.2 | 12.4 | 35.7 | 15.6 |
| the LSTM | 4.42 | 4.17 | 8.67 | 1.11 | 6.06 | 5.79 | 9.74 | 1.57 |
| the GRU | 4.02 | 3.87 | 7.83 | 1.08 | 6.49 | 4.96 | 10.2 | 1.48 |
| the TCN | 1.20 | 1.01 | 1.37 | 3.27 | 0.67 | 0.45 | 1.48 | 4.61 |
| the GCN | 1.35 | 1.41 | 2.18 | 1.55 | 1.27 | 1.31 | 2.20 | 1.55 |
| the GAT | 2.06 | 2.09 | 2.66 | 4.23 | 1.96 | 2.01 | 2.64 | 2.92 |
| the MLP of a table | 1.84 | 1.85 | 2.18 | 2.05 | 1.87 | 1.92 | 2.31 | 2.36 |
| the two towers | 1.24 | 1.28 | 1.58 | 1.56 | 1.30 | 1.30 | 1.62 | 2.16 |
| the translator | 14.2 | 13.6 | 14.0 | 16.2 | 8.67 | 8.52 | 16.5 | 21.5 |
| DQN's learning step | 0.28 | 0.27 | 0.48 | 1.43 | 0.29 | 0.27 | 0.58 | 1.96 |
| DQN's Q-network acting | 0.08 | 0.11 | 0.25 | 1.02 | 0.10 | 0.08 | 0.33 | 1.43 |
| DDPM's U-Net | 196.7 | 201.2 | 206.7 | 121.2 | 87.9 | 85.0 | 212.7 | 87.6 |
| GPT-2 small | 120.6 | 122.6 | 123.7 | 115.7 | 46.7 | 47.2 | 133.6 | 74.6 |
| SmolLM-135M | 161.3 | — | 160.8 | 157.6 | 66.2 | — | 178.1 | 110.8 |

- Beside `2026-12-21-zoo-gaps.json`, as the median change of the networks' steps: `"vulkan"` 9% faster in float32 and 6% in bfloat16, most where a step is many small kernels (the GRU in 0.46 of its time and the LSTM in 0.53 in float32, DQN's acting in 0.61 and 0.49, the TCN in 0.68 in bfloat16), the time between its kernels ([above](#time-between-kernels-on-vulkan-2026-12-22)); `"webgpu"` 3% and 2% (the GRU 0.63, the LSTM 0.68, the translator 0.80 in float32); `"cuda"` 3% and 0% (the GRU 0.72 and the LSTM 0.81 in float32); PyTorch the same at the median (its TCN 0.69, its GAT 1.57).
- SmolLM-135M on `"vulkan"`: `VK_ERROR_DEVICE_LOST` in its float32 step, the last network of the run's GradWeaver part, and its bfloat16 run then on the lost device. It trained there in each of the five runs before (`2026-12-20-zoo-language.json` 182.8 ms a step, `2026-12-21-zoo-gaps.json` 179.1, `2026-12-21-zoo-float32.json` 171.5, `2026-12-21-zoo-attention.json` 155.5, `2026-12-23-webgpu-goal.json` 151.0), the last with recorded work replayed and reads ended by the GPU's word. Not run again on the RTX 3090, where a lost device resets the display: like GPT-2 small's float32 `large-clock.mjs` ([the zoo's gaps, step 10](../../docs/plans/done/2026-12-21-zoo-gaps-and-float32.md)), a fault in long runs of the large transformers on NVIDIA's Vulkan driver, to reproduce on lavapipe.
- ResNet-18's bfloat16 step on `"cuda"` (5.67 ms; 3.01 in `2026-12-21-zoo-gaps.json`) is bimodal on this machine: twelve runs at six commits of [WebGPU's speed](../../docs/plans/done/2026-12-22-webgpu-speed.md), two at each, gave 3.63 to 3.98 ms or 4.72 to 5.07, both at one commit (`beddbbcc` 3.71 and 4.75, `703a9909` 4.72 and 3.63, `b9abfb4f` 3.98 and 5.07), and `feeaa4ac`, the commit of `2026-12-21-zoo-gaps.json`, gave 3.85: no commit made it slower. Two runs at `b9abfb4f` in the main checkout gave 5.67 and 5.73. The fast runs take 1.2 to 1.3 times that file's 3.01 at its own commit, as the browsers on this machine have been slower since the night of 2026-12-22 ([above](#the-goal-measured-again-on-webgpu-2026-12-23)). Its float32 step, and `"vulkan"`'s in both precisions, are within 8% of 2026-12-21.

### Recurrent layers as one op: the prototype, 2026-12-23

`kernels/recurrent-sequence.mjs`, [recurrent layers as one op](../../docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md), step 1: an LSTM's forward pass over a whole sequence in one dispatch (an op of the script's own, a workgroup a sample, each invocation a column of the gates with its column of the recurrent kernel in registers) beside the LSTM layer as built today, from the same weights, at the zoo's LSTM's shape (64 units, 200 steps of 5 values, batch 32), at commit `b9abfb4f`; each backend in a process of its own (`--backends cuda`, `--backends vulkan --seconds 8`, past NVIDIA's Vulkan driver's stall, `--backends webgpu`). Milliseconds a prediction, its input on the device, its outputs read:

| | the layer as built today | one dispatch | with its sums split | PyTorch (cuDNN) |
| --- | ---: | ---: | ---: | ---: |
| `"cuda"` | 1.30 to 1.33 | 0.212 to 0.215 | 0.191 | 0.272 |
| `"vulkan"` | 2.06 to 2.13 | 0.520 | 0.352 | |
| `"webgpu"` | 3.49 to 3.74 | 0.30 to 0.31 | 0.245 | |

- On lavapipe in WSL: 209 to 217 ms against 15.9 to 16.1. The predictions part from today's by at most 3.7e-8 on the GPUs and 4.5e-8 on lavapipe, of values up to 0.094.
- `--profile 1`, one prediction's dispatches timed by the device: 600 today (199 `matmul.tiled`, 399 `generated`, 2 `dense.tiled`), 5 with the op (the sequence's kernel, 2 `dense.tiled`, 2 `slice.copy`); the sequence's kernel 162 µs on `"cuda"` and 387 µs on `"vulkan"`, 139 and 225 with its sums split (four sums by `fma()`, the next time step's input loaded during the step; tried in a copy, the plan's step 3 takes it).
- `--ptx`, then `ptxas -arch=sm_86 -v` (Triton's, in WSL): 128 registers, no spills, one sum or four.
- cuDNN (`torch.profiler`, PyTorch 2.14.1): the LSTM's prediction 7 kernels and 143 µs of the GPU, its sequence one persistent kernel of 122 µs (`RNN_blockPersist_fp_LSTM`); a training step 40 kernels and 471 µs (forward 122, backward 117, an element-wise kernel 60); the GRU's 7 and 122 µs (forward 91), 39 and 478 µs (backward 143, element-wise 89).
- In one process, `"cuda"` after a long run of `"vulkan"` was slower: the layer as built today 1.88 ms against 1.30 alone, its sequence's op 0.450 against 0.213; `zoo/zoo.mjs lstm --backends vulkan,cuda --frameworks gradweaver` gave the LSTM's prediction 1.75 ms on `"vulkan"` (1.34 in `2026-12-23-release-zoo.json`, where `"cuda"` runs first) and 2.18 on `"cuda"` (1.29).

### Recurrent layers as one op, measured, 2026-12-24

`2026-12-24-recurrent-zoo.json` (`zoo/zoo.mjs lstm` and `gru`, each with `--backends` one GPU backend and `--precisions float32,bfloat16 --frameworks gradweaver` in a process of its own, then `lstm gru --backends cuda --frameworks pytorch`), [recurrent layers as one op](../../docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md), step 7: the zoo's LSTM and GRU with their sequences as one op, its kernels on the GPUs in float32 and bfloat16, beside PyTorch the same hour (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1), at commit `0319e1b5`. Milliseconds a training step / a prediction, and `2026-12-23-release-zoo.json`'s before them:

| | `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch |
| --- | ---: | ---: | ---: | ---: |
| the LSTM, float32 | 0.94 / 0.37 (4.42 / 1.29) | 0.87 / 0.37 (4.17 / 1.34) | 0.68 / 0.36 (8.67 / 3.44) | 1.46 / 0.41 (1.11 / 0.272) |
| the GRU, float32 | 0.92 / 0.37 (4.02 / 1.08) | 0.90 / 0.37 (3.87 / 1.05) | 0.59 / 0.32 (7.83 / 2.59) | 1.35 / 0.38 (1.08 / 0.235) |
| the LSTM, bfloat16 | 1.33 / 0.40 (6.06 / 1.89) | 0.92 / 0.42 (5.79 / 1.74) | 0.72 / 0.38 (9.74 / 3.63) | 1.81 / 0.93 (1.57 / 0.575) |
| the GRU, bfloat16 | 1.27 / 0.38 (6.49 / 1.83) | 0.93 / 0.38 (4.96 / 1.34) | 0.61 / 0.32 (10.2 / 3.82) | 1.86 / 0.92 (1.48 / 0.543) |

- `"cuda"`'s bfloat16 steps vary from one run to the next, as ResNet-18's do ([above](#the-zoo-for-the-release-2026-12-23)): two more runs gave the LSTM 1.02 and 1.03 ms, the GRU 1.08 and 1.08; three runs of the hour before, 0.97 to 1.13 and 1.01 to 1.05.
- PyTorch's own times part from one run to the next more than ours: its float32 predictions took the LSTM 0.30 to 0.45 ms and the GRU 0.35 to 0.44 in five runs of 2026-12-23 and 24, where the release's run gave 0.272 and 0.235, and its bfloat16 predictions 0.91 to 0.94 where that run gave 0.575 and 0.543.
- `zoo/zoo-beside.mjs lstm --predict` and `gru --predict`, float32: a prediction 5 and 6 dispatches; on `"vulkan"` 0.117 and 0.103 ms of the GPU (the sequence's kernel 0.094 and 0.082), by the clock 0.176 and 0.158; on `"webgpu"` 0.212 and 0.172 (0.185 and 0.151), by the clock 0.360 and 0.288. cuDNN's prediction is 0.143 and 0.122 ms of the GPU ([the prototype](#recurrent-layers-as-one-op-the-prototype-2026-12-23)). `"webgpu"`'s kernel of float32 takes longer than its kernel of bfloat16 (0.145 ms for the LSTM's), which rounds its registers as it loads them: as though Dawn's compiler loaded the plain ones again at each step, as NVIDIA's of Vulkan did the rounded ones ([the plan, step 6](../../docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md#step-6-16-bit-what-was-found-2026-12-23)).

### The zoo measured again, 2026-12-28

`2026-12-28-desktop-gaps-zoo.json` (`zoo/zoo.mjs`, `--frameworks gradweaver` with one GPU backend a process, then `--frameworks pytorch`; GPT-2 small's and SmolLM-135M's float32 not run on `"vulkan"`, GPT-2's bfloat16 there in a process of its own), [the gaps to PyTorch left on the desktop](../../docs/plans/done/2026-12-26-desktop-gaps-left.md), step 7: every network of the zoo on the GPU backends in both precisions, beside PyTorch on CUDA the same hour (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1), at commit `c1e3a97c`, in 37 minutes. Milliseconds a training step (the predictions are in the file):

| | float32: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch | bfloat16: `"cuda"` | `"vulkan"` | `"webgpu"` | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 5.77 | 5.20 | 4.31 | 6.77 | 5.59 | 4.93 | 4.60 | 9.44 |
| MobileNetV3-Small | 50.4 | 39.3 | 34.3 | 34.0 | 44.2 | 38.2 | 36.4 | 32.8 |
| EfficientNet-B0 | 70.1 | 65.6 | 69.1 | 79.7 | 57.0 | 49.1 | 77.4 | 57.5 |
| BERT-base | 137.2 | 131.4 | 150.1 | 126.2 | 53.6 | 54.5 | 159.2 | 61.6 |
| ConvNeXt-Tiny | 151.3 | 141.8 | 157.7 | 210.9 | 80.9 | 76.5 | 172.4 | 76.9 |
| DeiT-tiny | 114.6 | 106.5 | 112.4 | 107.2 | 61.0 | 58.7 | 134.2 | 51.6 |
| the U-Net | 29.3 | 31.8 | 27.8 | 24.4 | 24.3 | 23.3 | 29.0 | 26.6 |
| the LSTM | 0.98 | 0.92 | 0.68 | 1.42 | 1.31 | 1.04 | 0.73 | 1.82 |
| the GRU | 0.92 | 0.90 | 0.58 | 1.42 | 1.25 | 0.97 | 0.61 | 1.90 |
| the TCN | 1.57 | 1.24 | 1.32 | 2.96 | 1.34 | 0.94 | 1.43 | 4.60 |
| the GCN | 2.16 | 2.11 | 2.42 | 1.00 | 1.95 | 1.87 | 2.31 | 1.12 |
| the GAT | 3.92 | 4.17 | 3.09 | 4.06 | 4.98 | 4.32 | 3.19 | 2.84 |
| the MLP of a table | 1.98 | 1.97 | 2.33 | 1.28 | 1.94 | 2.02 | 2.37 | 2.44 |
| the two towers | 1.33 | 1.47 | 1.68 | 1.52 | 1.35 | 1.42 | 1.70 | 2.15 |
| the translator | 11.9 | 11.6 | 12.4 | 17.2 | 7.97 | 7.76 | 15.0 | 20.7 |
| DQN's learning step | 0.29 | 0.29 | 0.49 | 1.06 | 0.33 | 0.29 | 0.54 | 1.96 |
| DQN's Q-network acting | 0.12 | 0.08 | 0.30 | 1.03 | 0.20 | 0.13 | 0.29 | 1.36 |
| DDPM's U-Net | 162.4 | 158.6 | 188.6 | 111.2 | 82.5 | 79.7 | 193.2 | 85.4 |
| GPT-2 small | 105.7 | — | 110.3 | 108.0 | 44.6 | 44.7 | 122.8 | 73.0 |
| SmolLM-135M | 147.3 | — | 149.4 | 147.2 | 63.2 | — | 169.0 | 110.3 |

- A network's step on the faster of `"cuda"` and `"vulkan"` as a multiple of PyTorch's the same hour, the release's run's (`2026-12-23-release-zoo.json`) in brackets: in float32 the U-Net 1.20 (1.57), DDPM's U-Net 1.43 (1.62), BERT-base 1.04 (1.16), DeiT-tiny 0.99 (1.17), GPT-2 small 0.98 (1.04), SmolLM-135M 1.00 (1.02), EfficientNet-B0 0.82 (0.97), ConvNeXt-Tiny 0.67 (0.84); in bfloat16 ConvNeXt-Tiny 0.99 (1.56), DeiT-tiny 1.14 (1.29), BERT-base 0.87 (1.00), EfficientNet-B0 0.85 (1.04), DDPM's U-Net 0.93 (0.97); the LSTM and the GRU 0.51 to 0.65 (3.35 to 3.75), since [the recurrent layers as one op](#recurrent-layers-as-one-op-measured-2026-12-24). PyTorch's own steps part from run to run: its U-Net's float32 step took 28.0 ms in a run within the hour (24.4 here), by which the U-Net's multiple is 1.05.
- DeiT-tiny's bfloat16 step, 1.14 times PyTorch's here where [the plan's Part 3](../../docs/plans/done/2026-12-26-desktop-gaps-left.md#part-3-deit-tinys-float32-products-2026-12-27) measured 1.09: the code of that measurement (`c6af7e73`), timed within the hour after this run in processes of its own alternating with `c1e3a97c` (two rounds), took 57.4 and 58.9 ms on `"vulkan"` against 60.1 and 58.2, and 57.9 and 57.1 on `"cuda"` against 57.3 and 56.8; PyTorch's took 51.1 and 51.4 ms. The same code, 1.12 to 1.17 times PyTorch's step. Its products one at a time took 1.04 times cuBLAS's (`large/large-products-clock.mjs deit-tiny --precision bfloat16`, `"vulkan"`, most of them at 1,830 to 2,025 MHz: 19.3 ms against 18.5), so the rest of its gap is in the work beside them; by share of the step's GPU time on `"vulkan"` (`zoo/zoo-kernels-clock.mjs deit-tiny --precisions bfloat16 --warm-up 20 --batches 48 --kept 32`, its clock 1,320 MHz on average: its first 20 seconds in P3), the products 51% (the work done as their results are stored among them), reductions 17% (the sums of 16-bit values in float32, `reduceWidened`, 8%), attention's gradient 11%, the generated element-wise kernels 11%, the layer normalizations and their gradient 6%.
- `"webgpu"`, whose kernels these are too, took 0.79 to 0.93 times the release's run's float32 steps on the networks the plan worked on (the U-Net 27.8 ms from 35.0, ConvNeXt-Tiny 157.7 from 196.6, EfficientNet-B0 69.1 from 80.5, GPT-2 small 110.3 from 123.7, DeiT-tiny 112.4 from 123.7, DDPM's U-Net 188.6 from 206.7, BERT-base 150.1 from 164.1, SmolLM-135M 149.4 from 160.8): times across the days, which the machine's change below may move as well.
- The machine is not as it was on 2026-12-23, for either library. Some of our steps take longer than in the release's run where their code did not change: the release's commit, `b9abfb4f`, timed again within the hour after this run, in processes of its own alternating with `c1e3a97c` (two rounds), took the GCN's float32 step on `"vulkan"` 2.09 and 2.08 ms against 2.07 and 2.06 (1.41 in the release's run), on `"cuda"` 1.87 and 1.96 against 1.93 and 1.92 (1.35); the TCN's 1.26 and 1.24 against 1.30 and 1.28 on `"vulkan"` (1.01), 1.54 and 1.51 against 1.56 and 1.58 on `"cuda"` (1.20); the U-Net's bfloat16 step on `"vulkan"` 23.3 and 23.5 against 23.2 and 23.4 (12.4); MobileNetV3-Small's bfloat16 step 42.5 and 43.4 against 37.2 and 37.8 (28.0). PyTorch's code is the release's, and its times moved both ways: its U-Net 26.6 ms in bfloat16 (15.6) and 24.4 and 28.0 in float32 (21.6); its GCN 1.00 (1.55), its MLP of a table 1.28 (2.05), DQN's learning step 1.06 (1.43); BERT-base's, ConvNeXt-Tiny's, DeiT-tiny's, DDPM's, GPT-2 small's and SmolLM-135M's float32 steps 7 to 8% less. NVIDIA's driver is the same, and the GPU reaches its clocks (the SM at 2,040 MHz, its memory at 9,701 MHz, 863 GB/s copied, in P2). What changed is how long it takes to reach them, and when it leaves them: `nvidia-smi` every 250 ms beside `zoo.mjs` after this run showed the GCN's float32 steps in P3 throughout, on `"cuda"` as on `"vulkan"` (780 to 885 MHz, the memory at 5,001 MHz, half its clock), 84 to 96% busy, the CUDA context's P2 left within two seconds of their start, where PyTorch's GCN held P2 (1,860 MHz) at 25 to 42% busy; and a `"vulkan"` process 8 to 20 seconds of full load in P3 before P0 (DeiT-tiny's timed steps at 1,365 to 1,995 MHz, as the clocks climbed), where it took three to five seconds on 2026-12-26 ([`large/large-products-clock.mjs`](large/large-products-clock.mjs)), and where Part 3 of the plan found MobileNetV3-Small's steps on `"cuda"` in P3 for 70 of 77 busy samples that day. A loop of PyTorch's own small kernels went the same way (a GCN's sizes, four products and element-wise work a step of 2.07 ms): with a wait of 1 ms on the host after each step, the GPU 67% busy, it left P2 for P3 after 7 seconds, where without the wait, 98% busy, it held P2 at 2,025 MHz. So the driver lowers its state where the GPU idles part of the time, as a short step's host work leaves it between steps, and our processes leave it idle for seconds while they compile, just before they time; PyTorch's GCN, timed as soon as its process had started, held P2 for its 6 seconds. That the driver now does this sooner than for the release's run is the change, and it is not known why. So this run compares multiples of the same hour, not times across the days, and the website's Speed comparison keeps the release's run, whose times are of one state of the machine.
- The GAT's step does more since [step 11 of porting PyTorch models](../../docs/plans/done/2026-12-25-porting-pytorch-models.md#step-11-a-largest-by-index-what-was-found-2026-12-26): it subtracts each node's largest score (`indexMax`) before the exponentials, as its PyTorch side does; its float32 step 4.17 ms on `"vulkan"` and 3.92 on `"cuda"` (2.09 and 2.06 in the release's run), 0.97 times PyTorch's (0.49).
- GPT-2 small's and SmolLM-135M's float32 steps were not run on `"vulkan"`, where long runs of them have lost the device on the RTX 3090 ([above](#the-zoo-for-the-release-2026-12-23)).

### Fine-tuning a network inside another, 2026-12-31

`2026-12-31-nested-fine-tuning.json` (`zoo/zoo-fine-tuning.mjs`, `--frameworks gradweaver` with one backend a process, then `--frameworks pytorch`), [nested models](../../docs/plans/done/2026-12-31-nested-models.md), step 4: MobileNetV3-Small's ImageNet network through PyTorch's ONNX export, nested (`gw.layers.Nested`) cut at its pooled features under a new Dense layer of 100 scores, on made-up 224 × 224 images, on the RTX 3090 (NVIDIA's driver 621.01, Node 26.13, PyTorch 2.14.1) and 8 threads of the CPU, within half an hour. Milliseconds, a step by `fit()` / the same step as a loop of one's own whose batch stays on the device, as PyTorch's does:

| | float32: frozen step | whole step | prediction | bfloat16: frozen step | whole step | prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `"cuda"`, batch 128 | 29.35 / 4.25 | 49.90 / 25.66 | 4.44 | 29.46 / 3.82 | 41.08 / 18.74 | 4.03 |
| `"vulkan"`, 128 | 23.00 / 4.08 | 43.62 / 24.41 | 4.34 | 24.04 / 3.49 | 37.61 / 16.63 | 3.74 |
| `"webgpu"`, 128 | 27.61 / 4.27 | 34.46 / 29.37 | 4.98 | 28.84 / 6.70 | 38.87 / 34.14 | 7.73 |
| PyTorch on CUDA, 128 | 7.69 | 32.33 | 7.68 | 7.50 | 27.33 | 6.33 |
| `"wasm"`, batch 8 | 28.52 / 27.03 | 119.80 / 114.76 | 26.88 | — | — | — |
| PyTorch on the CPU, 8 | 9.22 | 48.40 | 10.54 | — | — | — |

- With its batch on the device, a frozen step takes 0.53 to 0.56 times PyTorch's in float32 on the three GPU backends, 0.47 and 0.51 in bfloat16 on `"vulkan"` and `"cuda"`; a whole step 0.76 and 0.79 times in float32 there, 0.61 and 0.69 in bfloat16 (`"webgpu"` 0.91 and 1.25). Frozen, a step does about a prediction's work.
- By `fit()`, a frozen step waits for its batches, 23 to 29 ms on every GPU backend: `fit()` stacks each batch of 128 images on the host (77 MB in float32) and uploads it while the step before runs, about 28 ms a batch, as long as `evaluate()` of the same batches takes; a whole step overlaps it only in part ([open question 11 of the plan](../../docs/plans/done/2026-12-31-nested-models.md#open-questions)).
- A frozen `fit()`, which waits for the host, leaves the RTX 3090 in P3 (780 to 1,200 MHz): the loop is timed after 8 s of its own steps, in which the GPU reaches P0 (sampled by `nvidia-smi` beside the run); after five steps it measured 8.9 and 9.4 ms on `"vulkan"` and `"cuda"` for a frozen step of 4.1 and 4.3.
