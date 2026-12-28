# GradWeaver

Platform-independent neural network library for training and inference.

**Website: [gradweaver.org](https://gradweaver.org/)**, with the documentation, lessons in machine learning, demos and news.

> **Status:** version 0.1.0, the first release: young, and its API may still change before 1.0. Every milestone of the [core plan](docs/plans/2026-11-27-core-architecture.md) is in. Models train, evaluate and predict on the CPU (`"js"`, `"wasm"`) and on a GPU: through WebGPU, or in browsers without it WebGL 2 or WebGL 1, and in Node.js, Deno and Bun through Vulkan or, on NVIDIA's GPUs, CUDA; on one device or several, also another GradWeaver instance's. They save and load, import and export other tools' files, and take narrower dtypes for smaller files (`gw.precision`). Not tested yet: macOS, Safari, phones, a GPU on a native Linux, and distribution between two machines (see [Backends and platforms](#backends-and-platforms)). The built library is also committed (`dist/`), so `node examples/getting-started/01-first-model.mjs` runs right after cloning.

## Features
- 🚀 Hardware independent: the CPU (JavaScript and WebAssembly), WebGPU, WebGL 1 and 2, and in Node.js, Deno and Bun Vulkan and CUDA
- 🌐 Distributed computation: one model trained on several devices at once: a GPU and the CPU, say, or a device of another GradWeaver instance, in a worker, another process or another machine, reached through a connection of your own (a worker's messages, IPC, a WebSocket)
- 🎯 Keras-like API, with Keras's layers: dense, convolution in 1-D, 2-D and 3-D (dilated, grouped, causal, transposed, depthwise and separable too, padded as Keras or as PyTorch pads), pooling in 1-D, 2-D and 3-D (with strides and padding, PyTorch's ceil mode, and global), normalization (batch normalization's running variance as Keras or as PyTorch keeps it), dropout and noise, embeddings (and an output layer tied to one), recurrent (SimpleRNN, LSTM, GRU, Bidirectional; PyTorch's two biases too), attention (MultiHeadAttention, GroupQueryAttention, Attention, AdditiveAttention; rotary positions), merging, reshaping, resizing (TensorFlow's filters: nearest, bilinear, bicubic, Lanczos and area, antialiased), cropping and zero padding, TimeDistributed, and the layer scale, class token and stochastic depth of PyTorch's vision models
- 📉 Trained as in Keras: its optimizers (SGD with momentum, RMSprop, Adagrad, Adadelta, Adam, AdamW, Adamax, Nadam, Lion), or with torch.optim's rules and defaults (`form: "pytorch"`), with weight decay, gradient clipping, gradient accumulation and, where a model trains in float16, loss scaling as PyTorch's `GradScaler` on each; learning-rate schedules that a saved model keeps; early stopping that keeps the best weights, and a learning rate that falls when training stalls; losses for regression, classification and segmentation, with label smoothing, class weights and sample weights; metrics of classes (precision, recall, F1, AUC, mean IoU, top-k accuracy) ([example](examples/classification/rare-faults/main.mjs)); L1 and L2 regularizers; and its initializers, from a seed, the same on every device ([example](examples/getting-started/10-training-options.mjs))
- 🎨 Generative models: networks trained against each other as `phases` of one model, each with its objectives and its optimizer (GANs: [a GAN](examples/image/gan/main.mjs), [super-resolution after ESRGAN](examples/image/super-resolution/main.mjs)); running averages of the weights (`ema`) to predict and save with; layers that draw random numbers and add loss terms ([a VAE](examples/image/vae/main.mjs)); [a diffusion model](examples/image/diffusion/main.mjs); and Stable Diffusion 1.5 run from its ONNX files, a sentence to a picture on WebGPU ([example](examples/image/stable-diffusion/))
- 🧩 Custom layers, losses and metrics, and ops, kernels and compiler rules of your own (plugins)
- 🧮 Ops on tensors outside a model: each op of the builder on tensors where they are, on the host or in a GPU's memory (`gw.ops.eager`), and a function of many ops compiled once and run again and again on a GPU without reading anything back, as a sampler's step (`gw.ops.Computation`) ([example](examples/getting-started/14-ops-on-tensors.mjs))
- 🔄 Other tools' files both ways ([formats](docs/website/pages/docs/formats.html)): ONNX models imported (trainable) and exported, Keras models (`.keras`, legacy `.h5`) and TensorFlow.js models imported whole as GradWeaver's layers and exported, PyTorch models exported and their files (`.pt`, `.pth`, `.bin`) read without Python, safetensors and NumPy (`.npy`, `.npz`) read and written; PyTorch's layouts converted layer by layer ([example](examples/getting-started/12-from-pytorch/main.mjs), [formats example](examples/getting-started/13-formats/main.mjs)); weights read and set by hand (`getWeights()`, `setWeights()`), and a model's layers listed (`summary()`)
- ✍️ Text generation with a key-value cache: a model created with `generation: true` writes a token by one step through its layers, not its whole context (`model.generate()`, with temperature, top-k, top-p and a seed; `model.decoder()` for a choice of tokens of your own) ([example](examples/nlp/shakespeare/main.mjs)), and an encoder–decoder writes one of its inputs given the others, its encoder run once per sequence (`generation: { input }`); the tokenizers of published models in plain JavaScript (`gw.data.tokenizers`: GPT-2's and CLIP's byte-pair encoding, BERT's WordPiece, from their vocabulary files or a `tokenizer.json`), with a decoder that writes text token by token
- 🪶 Smaller models: weights in narrower float dtypes (float16, bfloat16, FP8, FP4), the narrowest that keep the accuracy you ask for found by measuring, and fine-tuned with them ([example](examples/getting-started/08-smaller-models.mjs)); matrices as int8 or int4 codes with a scale per channel, fine-tuned through their rounding ([example](examples/getting-started/09-integer-weights.mjs))
- 🧪 Tested beside PyTorch: 19 published and well-known networks (ResNet-18, MobileNetV3, EfficientNet, ConvNeXt, DeiT, BERT, GPT-2, SmolLM, two U-Nets, an LSTM, a GRU, graph networks, a translator, DQN and more), written with the public API as ports of PyTorch's own implementations and run from the same weights: their predictions, a training step's change of every weight and a short run's losses are held to PyTorch's own error, on the CPU, WebGPU, Vulkan and CUDA ([their speed beside PyTorch](docs/website/pages/docs/comparison.html#real-networks))

## Installation

```sh
npm install gradweaver
npm install webgpu      # optional: WebGPU in Node.js (browsers and Deno have it built in)
```

The package has no dependencies, and holds two builds of the same library:

- **The full build**, `dist/gradweaver.mjs` (and `dist/gradweaver.cjs` for CommonJS), has every backend. Node.js, Deno and Bun take it. `"vulkan"` and `"cuda"` need no package: Node.js 26.9 or later reaches the GPU's driver itself (`node:ffi`), as Deno (`--allow-ffi`) and Bun do.
- **The browser build**, `dist/gradweaver.browser.mjs`, is the same without `"vulkan"` and `"cuda"`, which no browser can run: 16% smaller (1.26 MB, 0.40 MB compressed). A bundler that builds for browsers (webpack, Vite, esbuild, Parcel) takes it by itself, and `"gradweaver/browser"` names it anywhere. In a browser without a bundler, import `dist/gradweaver.browser.mjs` from the package, or from a CDN that serves npm's packages.

```js
// Option A: ES module
import gw from "gradweaver";
// or only the namespaces you need
import { layers, model } from "gradweaver";

// Option B: CommonJS
const gw = require("gradweaver");

// Option C: the browser build by name (a bundler for browsers takes it from "gradweaver" by itself)
import gw from "gradweaver/browser";
```

## Getting started
```js
import gw from "gradweaver";

// Add backend (optional: without it, models run on the built-in "js" CPU backend)
await gw.backend.addResource({
    "id": "cpu",         // optional, generated if not provided
    "backend": "js"
    // "options": { "threads": 8 } would share the work with more CPU threads (default 1); an
    // application bundled with the library into one file adds "workerUrl", the URL of the
    // library's own file (dist/gradweaver.mjs), which the threads start on. "webgpu", or in
    // Node.js 26.9 or later "vulkan" and on NVIDIA's GPUs "cuda", runs on the GPU; "auto" picks
    // the fastest available
});

// Create Layers
const input = new gw.layers.Flatten({ "shape": [128] });

const dense = new gw.layers.Dense({
    "units": 128,
    "activation": "relu",
    "kernelInitializer": new gw.initializers.HeNormal()
});

const output = new gw.layers.Dense({ "units": 10 });

// Connect layers
dense.connect(input);
output.connect(dense);

// Create model
const myModel = await gw.model.create({
    "inputs": [input],

    "outputs": [output],
    "losses": [new gw.losses.MeanSquaredError()],
    "metrics": [new gw.metrics.PSNR()],
    "lossWeights": [1.0],

    "optimizer": new gw.optimizers.Adam({
        "learningRate": 0.001
    }),
    "resources": ["cpu"]
});


// Create datasets
const trainDataset = new gw.data.Dataset(async (data) => {
    // Handling async data natively
    const xBuffer = await fetch(data.lr).then(r => r.arrayBuffer());
    const yBuffer = await fetch(data.hr).then(r => r.arrayBuffer());

    // Returning one sample as structured Tensors (no batch dimension)
    return {
        "x": new gw.data.Tensor(new Float32Array(xBuffer), [128]),
        "y": new gw.data.Tensor(new Float32Array(yBuffer), [10])
    };
}, {
    "seed": 42,
    "cacheMemory": "64MB",        // or { "host": "64MB", "gpu": "512MB" }: kept on a model's GPU first
    "batch": 32,
    "shuffle": true
});

// Add data definitions: one per sample
trainDataset.add(
    { "lr": "lr/image00.png", "hr": "hr/image00.png" },
    { "lr": "lr/image01.png", "hr": "hr/image01.png" },
    { "lr": "lr/image02.png", "hr": "hr/image02.png" },
    { "lr": "lr/image03.png", "hr": "hr/image03.png" },
    { "lr": "lr/image04.png", "hr": "hr/image04.png" }
);

// Validation dataset
const valDataset = trainDataset.split(0.2); // e.g., take 20% for validation

// Training loop with Callbacks
await myModel.fit(trainDataset, {
    "epochs": 10,
    "validationData": valDataset,
    // Optional: stop after 3 epochs without a lower validation loss, and keep the best weights.
    "earlyStopping": { "patience": 3 },
    "callbacks": {
        onEpochEnd: (epoch, logs) => {
            console.log(`Epoch ${epoch} - Loss: ${logs.losses.train[0]}, Val Loss: ${logs.losses.val[0]}`);
            console.log(`Epoch ${epoch} - Metric: ${logs.metrics.train[0]}, Val Metric: ${logs.metrics.val[0]}`);
        }
    }
});

// Evaluation
const logs = await myModel.evaluate(valDataset);
console.log(`Final evaluation loss: ${logs.losses[0]}, PSNR: ${logs.metrics[0]}`);

// Inference (inputs include the batch dimension). The outputs are where the inputs are: here on
// the host; an input put on a GPU resource with `await tensor.to(resourceId)` gives them there.
// Images and video frames become tensors with `await gw.data.Tensor.fromPixels([image])`.
const prediction = await myModel.predict(new gw.data.Tensor(new Float32Array(128), [1, 128]));
console.log(await prediction.data());
prediction.dispose();

// Save the model: the chunks of the file "model.gw", in order.
// examples/getting-started/03-save-load-finetune.mjs writes them to disk and loads the model again.
await myModel.export((chunk, file) => {
    console.log(file, chunk);
});

// Trained weights for a model of the same layers: from a model.gw, a safetensors file, a PyTorch
// file (.pt), a Keras file or an .npz; torch.nn's layouts { "layout": "pytorch" } converts.
// await myModel.importWeights(bytes, { "layout": "pytorch", "names": { "conv_1": "features.0" } });
// A whole model of another tool: an ONNX file, a .keras, TensorFlow.js's model.json.
// const imported = await gw.model.import(bytes);

// Free the model's memory
await myModel.dispose();
```

A model that only predicts (a network built in code and filled with published weights, or a trained model's decoder alone) is `create()` without `losses` and `optimizer`: no training step is built, and `fit()` and `evaluate()` say so.

Networks that train against each other (a GAN's generator and discriminator) are one model with `phases` in place of `losses` and `optimizer`: several training steps, run in turn on every batch, each with its objectives (layers that calculate a loss), its optimizer, and the variables it trains.

```javascript
const gan = await gw.model.create({
    "inputs": [noise, real],
    "outputs": [made],
    "phases": [
        { "name": "discriminator", "objectives": [tellingApart], "trains": (name) => name.startsWith("d"), "optimizer": new gw.optimizers.Adam() },
        { "name": "generator", "objectives": [fooling], "trains": (name) => name.startsWith("g"), "optimizer": new gw.optimizers.Adam() }
    ]
});
```

Such a model runs on several resources like any other, and takes `metrics`: each measures one of its outputs against a target, which the samples then give as `y` for the measured outputs. `predict()` takes the inputs its outputs depend on, and `null` for the others: `gan.predict([numbers, null])`. A phase with `"every": 5` runs on five batches for each one of a phase without it (a critic's five updates, then the generator's); `await gan.setObjectiveWeights({ "generator": [0.5] })` changes a phase's `objectiveWeights` for the training that follows; and such a model takes `sampleWeights` and `generation` as any other.

Ops run on tensors outside a model too. Each op of the builder is an eager op of `gw.ops.eager`, which resolves to a tensor where its inputs are: on the host, or in the memory of the GPU that holds them. A chain of ops run again and again is one `gw.ops.Computation`, compiled once for each shape and dtype of its inputs and fused as a model's step is; the numbers it is given are fed, so that a number that changes from run to run compiles nothing again ([example](examples/getting-started/14-ops-on-tensors.mjs)).

```javascript
using a = new gw.data.Tensor([1, 2, 3, 4], [2, 2]);
using product = await gw.ops.eager.matmul(a, a);     // [7, 10, 15, 22]
const step = new gw.ops.Computation({ "call": (ops, x, rate) => ops.sub(x, ops.mul(ops.tanh(x), rate)) });
using next = await step.run([product, 0.5]);          // its numbers change without compiling again
console.log(await next.data());
step.dispose();
```

## Backends and platforms

A model trains and runs on a *resource*: a device of one backend, added by name with `gw.backend.addResource({ "backend": "webgpu" })`, or with `"backend": "auto"`, which picks the fastest one available (today `"cuda"` on NVIDIA's GPUs in Node.js 26.9 or later, Deno (with `--allow-ffi`) and Bun, on Windows and Linux, where it was measured faster than `"webgpu"`; `"vulkan"` on NVIDIA's GPUs where `"cuda"` cannot run (a driver older than CUDA 13's); `"webgpu"` where WebGPU is, `"webgl2"` or `"webgl"` where a browser has only WebGL on a GPU, `"wasm"` otherwise, and `"js"` where there is no WebAssembly SIMD either). Before a GPU resource is added, a probe shader checks that the device calculates as its backend needs (float32 arithmetic, whole numbers up to 2^24, NaN and the infinities where the backend promises them): one that falls short, as WebKit's WebGL 1 on Linux does (it reports float32 and calculates at half precision), is refused with a `gw.errors.DeviceRefusedError` that says what it got wrong, and `"auto"` passes over it. The model code is the same on every backend; the backend only decides where it runs, and how fast. On a machine with several GPUs, `gw.backend.listDevices("webgpu")` (or `"vulkan"`, `"cuda"`) lists them, and `"device"` chooses one by its index or name: `gw.backend.addResource({ "backend": "webgpu", "device": "amd" })`, `gw.backend.addResource({ "backend": "vulkan", "device": 1 })`. An application that already has a GPU device can hand it over, and the resource computes on it rather than opening one of its own: a `GPUDevice` (`"device": gpuDevice` with `"backend": "webgpu"`), or a WebGL context or its canvas (`gw.backend.addResource({ "backend": "webgl2", "device": gl })`). Removing the resource leaves the device open. GradWeaver sets the WebGL state it needs before its own draws and leaves it changed, so the application sets its state again before it draws (three.js: `renderer.resetState()`). A tensor can live on a GPU resource too: `await tensor.to(resource)` copies it there, `predict()` on inputs there gives its outputs there without a trip through the host, so models chain on the GPU, a dataset whose loader returns tensors there has its batches stacked there, and `data()` reads a tensor back. `gw.data.Tensor.fromPixels(video, { resource, "size": [224, 224], "fit": "cover" })` makes a tensor of a video frame, an image, a canvas or the application's texture (WebGL or a `GPUTexture`) on the GPU, resized to the size a model takes, without the host, and `tensor.toPixels(target)` draws one into the application's texture, a WebGPU canvas's current texture or a WebGL canvas (on the host, both work with an `ImageData`); `fromBuffer()` and `toBuffer()` copy values from and to the application's `GPUBuffer`, or on WebGL 2 its `WebGLBuffer`.

What each backend does with every dtype and op, and what each still lacks, is listed in [docs/architecture/backend-features.md](docs/architecture/backend-features.md); its tables are generated from the code.

| Backend | Speed | Hardware | Technology | Runs in | State |
| --- | --- | --- | --- | --- | --- |
| `"js"` | 1× (1 thread), 3.5× (8 threads) | CPU | JavaScript, on one thread or several (`"options": { "threads": n }`) | Everywhere (several threads: Node.js, Deno, Bun, and cross-origin isolated pages) | **Implemented.** The default, and the reference: its results are bit for bit those of the interpreter, for any number of threads |
| `"wasm"` | 2.5× (1 thread), 10× (8 threads) | CPU | WebAssembly SIMD, on one thread or several (`"options": { "threads": n }`) | Everywhere with WebAssembly SIMD | **Implemented** ([plan](docs/plans/done/2026-11-30-webassembly-backend.md)): the matrix products, convolutions, attention, normalization, pooling, the reductions and fused element-wise work in WebAssembly SIMD, so networks train 1.6 to 3.3 times as fast as on `"js"` on one thread, and 2 to 4.4 times as fast on eight; every other op on the `"js"` kernels. Its results are those of `"js"`, bit for bit. A model larger than the 4 GiB of one WebAssembly memory gets several memories (what is copied between them costs a few percent of a step), and a single value larger than one a buffer of its own, which JavaScript computes with (the same results, about half as fast for the kernels that touch it); GPT-2 small trains at its context of 1,024 tokens, holding 4.3 GB. `"auto"` picks it where there is no GPU |
| `"webgl"` | 20× | GPU | WebGL 1, GLSL ES 1.00 fragment shaders | Browsers without WebGPU or WebGL 2 (older devices) | **Implemented** ([plan](docs/plans/done/2026-12-01-webgl-backends.md), [review](docs/plans/done/2026-12-15-webgl-review.md)): as `"webgl2"`, in a dialect without integers, 1.6 to 3.3 times slower, on any WebGL 1 with float32 in shaders (where it cannot render to float textures, values are packed into bytes, slower again). On the host: random numbers, `isNaN`, `isFinite`, uint32, and int32 but as indices; attention runs as its parts. NaN and -0 are not promised, and no tensor holds more than 2^24 values: ResNet-50 trains at a batch of 8, GPT-2 small not; a larger one is refused by name. [What runs where, its limits and what to do](docs/website/pages/docs/backends.html) |
| `"webgl2"` | 45× | GPU | WebGL 2, GLSL ES 3.00 fragment shaders | Browsers without WebGPU | **Implemented** ([plan](docs/plans/done/2026-12-01-webgl-backends.md), [speed](docs/plans/done/2026-12-02-webgl-speed.md), [review](docs/plans/done/2026-12-15-webgl-review.md)): every dtype `"webgpu"` holds runs on the GPU (narrow ones widened to 32 bits); softmax, normalization, attention and a layer's product, bias and activation as kernels of their own, attention with dropout and quantized products as their parts. Training and inference 1.4 to 2.9 times slower than `"webgpu"` on the benchmarks' models and 4 to 120 times faster than `"wasm"` on one thread; ResNet-50 and GPT-2 small train (2.8 and 8.9 times `"webgpu"`'s step). Tested in Edge (an NVIDIA RTX 3090, an AMD GPU, SwiftShader), Firefox and WebKit; not on phones or macOS. `"auto"` passes over it on a software renderer. [What runs where, its limits and what to do](docs/website/pages/docs/backends.html) |
| `"webgpu"` | 90× | GPU | WebGPU, WGSL shaders | Browsers with WebGPU; Node.js with the `webgpu` package (Dawn, on Direct3D 12, Vulkan or Metal); Deno | **Implemented.** Training and inference. `"auto"` passes over it on an adapter that runs on the CPU (SwiftShader, lavapipe), where `"wasm"` is faster; named, it runs. A step compiles shaders for its first batch size; other batch sizes share shaders that read their sizes as parameters, so a new one (an epoch's last batch, `predict()` of another number of samples) compiles little. Tested in Node.js on Windows (Direct3D 12, NVIDIA and AMD GPUs) and on Linux (Vulkan, on Mesa's lavapipe: a driver that runs on the CPU), in Chromium-based browsers, and in Firefox on Linux (WebGPU turned on by its `dom.webgpu.enabled` preference; on lavapipe); a GPU on Linux, macOS, and Safari not yet |
| `"cuda"` | 110× | NVIDIA GPUs, Maxwell and newer | CUDA through NVIDIA's driver alone, PTX of our own | Node.js (26.9 or later), Deno (with `--allow-ffi`) and Bun; Windows and Linux | **Implemented** on Windows and Linux ([plan](docs/plans/2026-12-15-cuda-backend.md); on Linux tested in WSL, on Windows' driver; a native Linux not yet), in Node.js 26.9 or later through `node:ffi` and in Deno with `--allow-ffi` and in Bun through theirs, with NVIDIA's driver of CUDA 13 (R580 or later) and nothing of the CUDA toolkit (`addResource({ "backend": "cuda" })`): every op on the GPU, in every dtype, float64 too; its kernels are `"vulkan"`'s, their SPIR-V written as PTX, which the driver compiles, and a training step's launches go as one CUDA graph. On an RTX 3090 (2026-12-22) it trains the eight benchmarks 1.3 to 5.5 times as fast as PyTorch, about as fast as `"vulkan"`, and faster than `"webgpu"` on six of them (1.03 to 2.0 times; the two convolutional networks 1% and 4% slower), and predicts 1.4 to 3.7 times as fast as `"webgpu"`; of large networks, it trains ResNet-50 faster than PyTorch in float32 and in bfloat16 (on the tensor cores), GPT-2 small at its pace in bfloat16 and in 1.2 times its step in float32. `"auto"` takes it first; a driver of CUDA 12 and Kepler GPUs are refused by name. No `fromPixels()` on the GPU (images are read on the host), no application's own context |
| `"vulkan"` | 120× | GPUs of every vendor, their matrix units through cooperative matrices | Vulkan compute, SPIR-V of our own | Node.js (26.9 or later), Deno (with `--allow-ffi`) and Bun, on Windows and Linux | **Implemented** on Windows and Linux ([plan](docs/plans/2026-12-15-vulkan-backend.md); on Linux tested on Mesa's lavapipe, in software, on a GPU not yet), in Node.js 26.9 or later through `node:ffi`, for which Node prints an `ExperimentalWarning`, in Deno with `--allow-ffi` and in Bun, through theirs (`addResource({ "backend": "vulkan" })`): every op on the GPU, in every dtype, float64 and the 8- and 16-bit integers in their own widths; 1.0 to 1.9 times the speed of `"webgpu"` on the benchmarks, on an RTX 3090, and 1.3 to 5.4 times PyTorch's; at `"cuda"`'s pace in training (0.90 to 1.04 times its time), and a few tens of µs slower in a prediction (up to 1.5 times its time for one sample, 2.4 times for MNIST's in one run), whose submit costs more through Vulkan ([plan](docs/plans/done/2026-12-22-vulkan-time-between-kernels.md)); of large networks, ResNet-50 trains faster than with PyTorch's cuBLAS and cuDNN in float32 and in bfloat16, GPT-2 small in bfloat16 in 1.03 times its step (2026-12-22). `"auto"` takes it first on NVIDIA's GPUs; AMD's and Intel's are not tested yet, and `"auto"` passes over it there, and over lavapipe. No `fromPixels()` on the GPU (images are read on the host), no application's own device |

The browser build (`dist/gradweaver.browser.mjs`, see [Installation](#installation)) has every backend but `"vulkan"` and `"cuda"`. Their names are there, so that a plugin's kernels for them register as in the full build, but they are never available, and `addResource()` refuses them with a message that names the full build.

DirectX, Metal, ROCm and oneAPI backends are not planned: `"webgpu"` already runs on Direct3D 12 and Metal through Dawn, and `"vulkan"` reaches AMD and Intel GPUs and their matrix units ([why](docs/plans/2026-11-27-desktop-gpu-acceleration.md#decisions), decision 15).

Speed is a general average, for training on the same machine: how many times as fast as `"js"` on one thread a backend trains the eight networks of the benchmarks ([tests/bench/README.md](tests/bench/README.md)), the geometric mean of the eight, rounded. It was measured on a desktop with an Intel Core i7-12700KF and an NVIDIA RTX 3090 in December 2026, the WebGL backends in Edge beside `"webgpu"` there. It depends on the network and on the GPU: these networks are small, and a GPU's lead grows with a network's size (on them it goes from about 2 times on the smallest, California housing, to about 900 times on the convolutional ones); on a laptop's integrated AMD graphics, `"webgpu"` trained them about 6 times as fast as `"wasm"` on one thread, where on the RTX 3090 it trains them 35 times as fast. Beyond these numbers, `"cuda"` and `"vulkan"` calculate bfloat16 and float16 on the GPU's matrix units (tensor cores), which WebGPU does not expose: with `compile.precision: "bfloat16"`, ResNet-50 trains 2 times as fast again and GPT-2 small 2.9 times.

**Distributed computation** is not a backend of its own: a model trains on several resources at once, of any backends, and the batch is split among them. They may be this machine's (a GPU and the CPU, say), or another GradWeaver instance's, which offers them (`gw.backend.offerResources(channel, { resources })`) and which this one adds as a `"remote"` resource, used as a local one. The other instance compiles the model for its own device; each step sends it its share of the batch, and with other resources the gradients and weights travel too ([example](examples/getting-started/05-distributed/)). The instance that offers decides how much memory the other may use (`memory`, `cacheMemory`); a `"remote"` resource may have a `timeout`, and `listResources()` gives the measured `link` to it (bytes per second, latency). Samples can stay where they are trained (a dataset's `cacheMemory: { remote }`), or be loaded there by a loader the other instance offers (`remoteLoader`). Tested between instances on one machine (workers, a child process, TCP, a test link of a set bandwidth and latency); between two machines not yet.

The option `distribution` says how they share the work ([example](examples/getting-started/11-distribution.mjs)):

- **Without it:** equal shares of every batch, repeatable from the seed.
- **`"replicas"`:** every resource holds the model, and the library balances the load. It measures how fast each one is, gives a slower one less work, and leaves out one that would only hold the others up; batches of an evaluation and predictions go to whichever resource is free. By default each resource trains whole batches alone, a faster one more, and the weights are averaged after every round (`syncEvery: "auto"`, as long as the exchange allows; not exactly one resource's training, but as accurate on the benchmarks). `syncEvery: 1` divides every batch instead, a slower resource getting less of each, its weights updated on the fastest, which takes over from the first where it trains faster alone; so do `shares`, `gradientDType` (gradients travel in float16 or fp8) and an optimizer that accumulates gradients or scales its losses (float16). Also `onLost`.
- **`"sections"`:** each resource holds a part of the layers, so a model may be larger than the memory of any one of them. `addResource({ memory: "8GB" })` says how much each may use, and the library divides the model by that and by speed. One section computes at a time, unless a batch is cut into parts (`microbatches`, `"auto"`): then the sections work at once. A model in sections generates text too, each section keeping its layers' states.
- **`"auto"`:** the library measures the resources and takes the fastest of one resource, replicas and sections that fits.

`model.distribution()` tells what was decided.

What each platform has today, and what is planned for it, with each backend's speed from the table above (for `"js"` and `"wasm"`, the first number on one thread and the second on eight, where a platform allows threads). What is not tested yet is marked so:

| Platform | Today | Planned |
|---|---|---|
| Windows | `"js"` 1–3.5×; `"wasm"` 2.5–10×; `"webgpu"` 90× in Node.js (on Direct3D 12) and in browsers; `"vulkan"` 120× in Node.js 26.9 or later, Deno and Bun (tested on NVIDIA); `"cuda"` 110× in Node.js 26.9 or later, Deno and Bun on NVIDIA's GPUs | — |
| Linux | `"js"` 1–3.5×; `"wasm"` 2.5–10×; `"webgpu"` 90× in browsers that have WebGPU (Firefox's behind its `dom.webgpu.enabled` preference), and in Node.js on Vulkan (tested on Mesa's lavapipe, which runs on the CPU; on a GPU not yet); `"vulkan"` in Node.js 26.9 or later, Deno and Bun (tested on lavapipe; on a GPU not yet); `"cuda"` 110× in Node.js 26.9 or later on NVIDIA's GPUs (tested in WSL; a native Linux not yet) | — |
| macOS | `"js"` 1–3.5×; `"wasm"` 2.5–10×; `"webgpu"` 90× in Chrome and Edge, and in Safari 26 and Node.js on Metal (not tested yet) | — |
| Android | `"js"` 1–3.5×; `"wasm"` 2.5–10×; `"webgpu"` 90× in Chrome on Android 12 and later (not tested yet) | — |
| iOS, iPadOS | `"js"` 1–3.5×; `"wasm"` 2.5–10×; `"webgpu"` 90× in Safari 26 (not tested yet) | — |
| Browsers, on any system | `"js"` 1–3.5×; `"wasm"` 2.5–10×; `"webgpu"` 90× where the browser has WebGPU; `"webgl2"` 45× and `"webgl"` 20× where it has only WebGL (tested in Edge, Firefox and WebKit; WebKit's WebGL 1 on Linux is refused, see above) | — |

On phones and Macs, browsers already give GradWeaver a GPU: Chrome on Android and Safari 26 on iOS, iPadOS and macOS have WebGPU, which `"webgpu"` uses as it is. Apps that run JavaScript without a browser (React Native and the like) have no WebGPU of their own and no FFI to reach a native GPU API; for them there is `"wasm"` on the CPU (WebAssembly SIMD runs on ARM as on x86), and no GPU backend is planned.

## More examples

Tutorials in [examples/](examples/), grouped by category, one folder per task; [the list of all examples](examples/README.md) says what each one shows. Run one with `node examples/<category>/<task>/main.mjs`.

- [Getting started](examples/getting-started/): the general usage: a first model, custom layers and losses, saving and loading, backends, training with a device of another instance, the same model on every platform, ops and kernels of your own, smaller models in narrower dtypes and int8 or int4, the choices of training (optimizers, schedules, losses, initializers) compared, a network from PyTorch, other tools' files both ways, and ops on tensors outside a model
- [Image](examples/image/): handwritten digits (MNIST), photos (CIFAR-10, with a small network and a ResNet), drawn shapes, removing noise, and networks that make images: a variational autoencoder, a GAN, a diffusion model, super-resolution
- [Video](examples/video/): the direction of a movement, making up frames for slow motion, a colour filter run live on video frames
- [NLP](examples/nlp/): whether a review is positive, writing new text, a small Transformer and an LSTM that write like Shakespeare, GPT-2 with its published weights
- [Classification](examples/classification/): flowers (Iris), penguins (Palmer penguins), spirals, and the image, video and NLP tasks that pick a class
- [Regression](examples/regression/): house prices, and the image and video tasks that calculate pixels

A task can be in two categories: MNIST is under Image and under Classification.

## Datasets and benchmarks

In this repository, `npm run dependency` downloads twelve well-known datasets into [datasets/](datasets/): MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, Iris, the Palmer penguins and others, about 370 MB the first time. The tests, the benchmark and the examples use them; the npm package does not include them, and `npm install` does not download them. `npm run bench` measures how fast each backend of the machine trains a few fixed networks on them. Where there is a Python 3, it also makes Python environments with PyTorch and TensorFlow in `.venvs/` (their CUDA builds where there is an NVIDIA GPU), for the tests that run exported models in PyTorch and for `npm run bench:compare`, which trains the same networks in other frameworks. Both are optional: a test whose dataset or framework is missing is skipped. `npm run dependency -- --datasets` gets only the datasets, and `-- --python` only the Python environments (see [Building from source](#building-from-source) for its other options). `npm run uninstall` removes the datasets and `.venvs/` again, together with `node_modules/` and every other file that git does not track; it lists them and asks first.

## Building from source

The built library in `dist/` is committed, so a fresh clone works without a build; rebuild it after changing `src/`. Install by hand first what a script should not install for you: Node.js 24 or later and git, and optionally Python 3.10 or later (for the comparisons with PyTorch and Keras):

| Platform | By hand first |
|---|---|
| Windows | `winget install --exact --id OpenJS.NodeJS.LTS`, `winget install --exact --id Git.Git`; optionally `winget install --exact --id Python.Python.3.13`; then a new terminal |
| macOS | [Homebrew](https://brew.sh), then `brew install node git`; optionally `brew install python` (macOS's own `python3` is too old) |
| Linux | git, and optionally Python, from the distribution: `sudo apt-get install -y git python3 python3-venv` on Debian and Ubuntu (`dnf`, `pacman`, `zypper` or `apk` elsewhere; `npm run dependency -- --check` names the packages); Node 24 through [nvm](https://github.com/nvm-sh/nvm), since distributions mostly have an older one: `nvm install 24` |
| WSL | As on Linux, inside WSL, with WSL's own Node (not Windows'). WSL has no hardware Vulkan, so WebGPU in Node runs on Mesa's software driver, lavapipe, which `npm run dependency -- --gpu --system` installs |

Then, on every platform:

```sh
git clone https://github.com/henrikszucs/grad-weaver.git
cd grad-weaver
npm install                     # the dev tools only: rollup, uglify-js, eslint, playwright, webgpu
npm run dependency -- --check   # what this machine has, the command that gets what it lacks, and which tests it can run
npm run build                   # bundles and minifies src/ into dist/gradweaver.mjs, dist/gradweaver.cjs and dist/gradweaver.browser.mjs, and the website into dist/website/
```

`npm run dependency` checks and gets everything else the tests, benchmarks and examples use, all of it optional (what needs a missing part skips itself), on Windows, macOS, Linux and WSL. It gets what needs no administrator itself, and only what is missing, so running it again is cheap; for the rest (system libraries, a Vulkan driver, Python, Bun, Deno) it prints the command for this platform, and runs those a script may run with `--system` (`sudo apt-get`, `brew`, `winget`, each shown first):

```sh
npm run dependency                              # every part: npm packages, Playwright's browsers, Python environments, datasets
npm run dependency -- --check                   # only says what is there and what each test category would skip (--strict: fail on anything missing)
npm run dependency -- --for browser             # only what a test category needs (npm test -- --list names them)
npm run dependency -- --system                  # also runs the commands that need root or an installer, each shown first
npm run dependency -- --browsers                # one part: --tools, --packages, --browsers, --gpu, --python, --datasets, --runtimes
npm run dependency -- --datasets                # the datasets, into datasets/downloads/ (about 370 MB the first time)
npm run dependency -- --python                  # the Python environments with PyTorch and TensorFlow, in .venvs/
npm run dependency -- mnist iris                # only these datasets
npm run dependency -- pytorch                   # only this framework's environment (pytorch, tensorflow)
npm run dependency -- --python --cpu            # the CPU builds, also where there is an NVIDIA GPU (about 900 MB, not 6.5 GB)
npm run dependency -- --python-path python3.12  # makes the environments with this Python
```

Tests:

```sh
npm test                               # the development set: tests/unit/ and tests/conformance/ (needs only Node; nothing is built)
npm test -- --list                     # the categories of tests/: what each holds and needs
npm test unit/layers                   # categories, or folders or files below tests/
npm run test:changed                   # what the changes since the last commit can have touched
npm run test:all                       # every category, after a build: what CI runs
npm run test:wasm                      # every category again, with "wasm" as the CPU backend
node --test tests/unit/ops/kernels.test.js   # one test file (nothing is built)
npm test -- --test-name-pattern="matmul"     # the tests whose names match
npm run lint                           # the code style; add -- --fix to fix what it can
```

The tests are sorted by what they need, a folder of `tests/` each (`tests/categories.js`), and `npm test` runs those that need only Node. Tests that need what a machine lacks skip themselves: the GPU tests without a WebGPU adapter, the browser tests without Chromium, the PyTorch tests without a Python that has PyTorch, the dataset tests without the downloaded datasets; `npm run dependency -- --check` says which this machine would skip, and why. CI sets `GRADWEAVER_STRICT=1`, under which a missing browser or PyTorch fails its tests instead.

Other commands:

```sh
npm run bench          # training speed of each backend on fixed networks
npm run bench:compare  # the same networks in GradWeaver, PyTorch, TensorFlow and TensorFlow.js
npm run uninstall      # removes every file git does not track (node_modules, datasets, .venvs); asks first
npm run website        # serves the website (docs/website/) at https://localhost:8443/ to try it
```

## Contributing

How the code is organized, its conventions (bit-for-bit results on the CPU, every dtype, the files to update together) and what each folder holds are in [AGENTS.md](AGENTS.md), written for coding agents and as useful to people. The designs, with what was measured to decide them, are in [docs/plans/](docs/plans/), the finished ones in [docs/plans/done/](docs/plans/done/). The public API is declared in [src/index.d.ts](src/index.d.ts) and [src/types/](src/types/), which are its specification.

## License

MIT; see [LICENSE](LICENSE).
