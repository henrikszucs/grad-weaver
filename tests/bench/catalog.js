// The benchmarks by kind: each entry point of tests/bench/ with what it measures, what it needs,
// about how many minutes a full run takes on the RTX 3090 machine of the plans (an estimate, to
// choose what to run), its arguments where it takes some it cannot run without (`args`), and those
// of a quick run (`quick`: fewer runs, steps and sizes, to see that a change did not break or
// grossly slow a benchmark; never a baseline). run.mjs reads it (npm run bench -- --list), and
// tests/unit/tools/bench-catalog.test.js checks it against the folders. The other files of a
// folder are its helpers and pages; shared/ holds what several kinds use.
//
// What a benchmark needs: "build" (dist/, which run.mjs builds once first), "datasets"
// (datasets/downloads/, npm run dependency -- --datasets; one whose dataset is missing is skipped),
// "python" (.venvs/, npm run dependency -- --python), "browsers" (Playwright's), "gpu" (a GPU
// backend; one the machine lacks is passed over).

export const KINDS = Object.freeze({
    "training": "how fast the benchmarks' models train, alone and beside PyTorch, TensorFlow and TensorFlow.js; optimizers; what distribution's options cost in accuracy",
    "inference": "how fast they predict, beside PyTorch, ONNX Runtime, TensorFlow and TensorFlow.js; writing tokens; quantized files",
    "large": "ResNet-50 and GPT-2 small: steps, profiles by kind of work, single products and convolutions, PyTorch's side",
    "kernels": "single kernels and ops at given shapes, and where a step's time goes on WebGPU",
    "browser": "the same in Chromium, Firefox and WebKit, on WebGL, WebGPU and \"wasm\"",
    "memory": "\"wasm\" beyond one WebAssembly memory of 4 GiB",
    "distributed": "training on two instances, beside PyTorch's distribution",
    "zoo": "the model zoo's networks (tests/zoo/models/): a training step and a prediction on every backend beside PyTorch's own implementation, and in a browser"
});

// [name (its path below tests/bench/, without the extension of a .mjs), measures, needs, minutes, quick, args]
const ENTRIES = [
    ["training/train", "training speed of the eight benchmarks on every backend (npm run bench)", ["build", "datasets"], 20, ["--steps", "10"]],
    ["training/compare", "the same beside PyTorch, TensorFlow and TensorFlow.js (npm run bench:compare)", ["build", "datasets", "python"], 40, ["--steps", "10", "--runs", "1"]],
    ["training/optimizers", "a training step with SGD, RMSprop and Adagrad beside the benchmark's own", ["build", "datasets"], 10, ["--steps", "10"]],
    ["training/rounds-accuracy", "accuracy of training in rounds (syncEvery)", ["build", "datasets"], 30, ["--epochs", "1"]],
    ["training/custom-loop", "a training loop of one's own over a model (ops.update() in a Computation): a training step of mnist-cnn, cifar10-cnn, shakespeare and ResNet-18 by fit() and by a loop, on every backend, beside a loop of PyTorch's own", [], 6, ["--quick"]],
    ["training/gradient-accuracy", "accuracy with narrower gradients (gradientDType)", ["build", "datasets"], 30, ["--epochs", "1"]],
    ["inference/inference", "prediction speed beside PyTorch, ONNX Runtime, TensorFlow and TensorFlow.js", ["build", "datasets", "python"], 30, ["--calls", "10", "--runs", "1"]],
    ["inference/generation", "a token by predict() and by a step of the decoding pass", [], 3, ["--runs", "3"]],
    ["inference/generate-tokens", "a token and a prompt of generate() with GPT-2's vocabulary by the way of choosing, beside a decoder's step and the host's choice; the read and the choice apart, on each resource", [], 8, ["--models", "tiny", "--tokens", "4", "--runs", "1"]],
    ["inference/eager", "ops on tensors outside a model, eager and as one Computation, on every backend beside TensorFlow.js and PyTorch", [], 6, ["--quick"]],
    ["inference/input-gradients", "a model in a Computation: ResNet-18's prediction by predict() and by ops.predict(), and with its images' gradient, on every backend beside PyTorch's torch.autograd.grad", [], 6, ["--quick"]],
    ["inference/quantized", "accuracy of trained models and of their int8 and int4 files", ["build", "datasets"], 20, ["--seeds", "1"]],
    ["large/large", "ResNet-50 and GPT-2 small: build, steps, predictions, memory", ["gpu"], 10, ["--runs", "1"]],
    ["large/large-clock", "ResNet-50's and GPT-2's training step (a fit() of many batches) and prediction by the clock in bfloat16, as the plans compare them; a step's kernels (--kernels)", ["gpu"], 6, ["--batches", "10", "--runs", "1"]],
    ["large/large-profile", "where those networks' step, evaluation and prediction spend their GPU time, by kind and kernel (\"vulkan\", \"cuda\")", ["gpu"], 4, ["--runs", "1", "--top", "6"]],
    ["large/large-products", "those networks' products and convolutions one at a time, beside PyTorch's", ["gpu", "python"], 15, ["--runs", "3", "--top", "5"]],
    ["large/large-products-clock", "the same, or a zoo network's (unet, ddpm, convnext-tiny, ...), by the clock with the GPU kept at its clocks (the SM's MHz read per case), beside PyTorch's", ["gpu", "python"], 5, ["--runs", "1", "--top", "5", "--cases", "768] [768, 768]"]],
    ["large/matrix-products", "square products of 1,024 to 8,192 in bfloat16, float16 and float32 beside torch.matmul", ["gpu", "python"], 5, ["--runs", "3", "--sizes", "1024,2048"]],
    ["large/int8-products", "GPT-2's products with 8-bit operands on the matrix units beside bfloat16, and quantizing their inputs (\"vulkan\", \"cuda\")", ["gpu"], 2, ["--shapes", "4096,768,768"]],
    ["large/large_reference.py", "the large networks in PyTorch (--precision, --guide, --compile)", ["gpu", "python"], 5, ["--runs", "1"]],
    ["large/large_profile_reference.py", "where PyTorch's time goes in them, by aten op and kernel", ["gpu", "python"], 3, ["--runs", "1", "--top", "6"]],
    ["kernels/kernels", "GPU time of single WebGPU kernels at cifar10-cnn's shapes", ["gpu"], 3, ["--runs", "3"]],
    ["kernels/large-kernels", "single WebGPU kernels at the large networks' shapes", ["gpu"], 5, ["--runs", "3"]],
    ["kernels/long-rows", "WebGPU kernels of an invocation per row at many long rows", ["gpu"], 3, ["--runs", "3"]],
    ["kernels/split-sums", "split sums in one pass against two: ResNet-50's batch normalizations' statistics, one kernel at a time (\"vulkan\", \"cuda\")", ["gpu"], 2, ["--runs", "1", "--kinds", "variance"]],
    ["kernels/vulkan-spans", "where a \"vulkan\" prediction's or training step's time goes between the host and the GPU: the GPU's busy time beside the clock, the barriers, the calls into Vulkan (and \"cuda\"'s beside it)", ["gpu", "datasets"], 4, ["--calls", "20", "--steps", "5"]],
    ["kernels/vulkan-evaluation", "an evaluation's step beside a training step's on \"vulkan\" and \"cuda\": the clock, the GPU's busy time, the calls into Vulkan and CUDA", ["gpu", "datasets"], 4, ["--steps", "5", "--runs", "1"]],
    ["kernels/vulkan-latency", "how late a \"vulkan\" submit's end is told: the semaphore, a fence and vkWaitSemaphores beside a word the GPU writes", ["gpu"], 1, ["--runs", "100"]],
    ["kernels/recurrent-sequence", "an LSTM's whole sequence in one dispatch (a prototype) beside the layer's time steps unrolled: a prediction by the clock on \"vulkan\", \"cuda\" and \"webgpu\"", ["gpu"], 1, ["--seconds", "0.5"]],
    ["kernels/webgpu-profile", "where a prediction's or training step's time goes on WebGPU (or \"vulkan\", or a CPU backend)", ["gpu", "datasets"], 2, ["--calls", "5"], ["cifar10"]],
    ["kernels/cpu-attention", "attention and its gradient on \"js\" and \"wasm\"", [], 5, ["--runs", "3"]],
    ["kernels/attention-dropout", "attention with dropout: as its parts, fused, without", [], 5, ["--runs", "3"]],
    ["kernels/conv3d", "conv3d and its gradients", [], 5, ["--runs", "2"]],
    ["kernels/depthwise", "depthwise convolutions and their gradients", [], 5, ["--runs", "3"]],
    ["kernels/pooling", "maxPool and avgPool and their gradients", [], 5, ["--runs", "2"]],
    ["kernels/resample", "resizing an image with each filter (--browser: in a browser)", [], 3, ["--runs", "2"]],
    ["browser/browser", "training speed in a browser: webgl2, webgl, webgl:bytes, webgpu, wasm", ["build", "datasets", "browsers"], 15, ["--steps", "20"]],
    ["browser/browser-profile", "where a WebGL step's time goes, per program", ["datasets", "browsers"], 3, ["--steps", "10"], ["mnist-cnn"]],
    ["browser/browser-inference", "prediction speed in Chromium, Firefox and WebKit on each backend", ["build", "datasets", "browsers"], 15, ["--calls", "10", "--runs", "1"]],
    ["browser/browser-kernels", "single WebGL kernels at mnist-cnn's and shakespeare's shapes", ["browsers"], 3, ["--runs", "3"]],
    ["browser/browser-large", "the large networks in a browser on webgl2, webgl and webgpu", ["browsers"], 15, ["--runs", "1"]],
    ["browser/browser-large-kernels", "single WebGL kernels at the large networks' shapes", ["browsers"], 5, ["--runs", "2"]],
    ["browser/browser-wasm-memory", "\"wasm\" beyond one memory in Chromium, Firefox and WebKit", ["browsers"], 10, ["--only", "limits"]],
    ["memory/wasm-memory", "a network of 5 GiB of weights on \"wasm\", and what moving between memories costs", [], 10, ["--runs", "1", "--weights", "1"]],
    ["memory/wasm-value", "one value larger than a WebAssembly memory on \"wasm\"", [], 10, ["--runs", "1"]],
    ["distributed/distributed", "training on two GradWeaver instances, and the distribution plan's cost formula", ["build"], 10, ["--steps", "5"]],
    ["distributed/distributed-compare", "distribution on two processes beside PyTorch's (DDP, local SGD, GPipe)", ["build", "python"], 20, ["--steps", "5", "--runs", "1"]],
    ["zoo/zoo", "the zoo's networks by the clock on every backend beside PyTorch's own, in float32 and bfloat16: a training step and a prediction", ["gpu", "python"], 35, ["--batches", "5", "--runs", "1", "--warm-up", "2"]],
    ["zoo/zoo-browser", "the zoo's networks on \"webgpu\" in Chromium (or the backends and engines named)", ["browsers"], 8, ["--batches", "5", "--runs", "1", "--warm-up", "2"]],
    ["zoo/zoo-kernels", "where a training step of the zoo's networks spends its GPU time, kernel by kernel (\"cuda\", \"vulkan\")", ["gpu"], 5, ["--precisions", "float32", "--top", "6"]],
    ["zoo/zoo-kernels-clock", "the same with the GPU at its clocks: the steps of long fits, each dispatch timed by the device, a step's share of each kernel averaged, the SM clock read beside (\"cuda\", \"vulkan\")", ["gpu"], 4, ["resnet18", "--batches", "6", "--kept", "3", "--warm-up", "2", "--top", "6"]],
    ["zoo/zoo-beside", "a training step (or a prediction) of the zoo's networks on \"webgpu\" beside \"vulkan\": by the clock, then kernel by kernel", ["gpu"], 12, ["resnet18", "lstm", "--batches", "5", "--runs", "1", "--top", "6"]],
    ["zoo/zoo-hoisting", "the zoo's networks with the work on their weights kept between runs and without (compile.hoisting), in turns by the clock: a prediction, an evaluation's batch, a training step, a token of generation; the first prediction, the memory held and the dispatches, in processes of their own", ["gpu"], 150, ["mobilenet-v3-small", "--runs", "1", "--batches", "3", "--warm-up", "1"]],
    ["zoo/zoo-start", "a model's start in float32 and bfloat16 on every backend, each in a process of its own: its build, its weights imported from a file, its first prediction and the next, each with its whole result read", [], 60, ["adult-mlp", "tcn", "--runs", "1"]],
    ["zoo/zoo-fine-tuning", "MobileNetV3-Small's ImageNet network through ONNX, nested under a new last layer (gw.layers.Nested), by the clock on every backend beside PyTorch's, in float32 and bfloat16: a training step with the network frozen and one with the whole of it, by fit() and with the batch on the device, and a prediction", ["gpu", "python", "datasets"], 10, ["--batches", "5", "--runs", "1", "--warm-up", "2"]]
];

/** The benchmarks: { name, kind, file (below tests/bench/), measures, needs, minutes, quick, args }. */
export const BENCHMARKS = Object.freeze(ENTRIES.map(([name, measures, needs, minutes, quick, args = []]) => Object.freeze({
    name,
    "kind": name.split("/")[0],
    "file": name.endsWith(".py") ? name : `${name}.mjs`,
    measures,
    "needs": Object.freeze(needs),
    minutes,
    "quick": Object.freeze(quick),
    "args": Object.freeze(args)
})));
