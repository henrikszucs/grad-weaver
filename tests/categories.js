// The test categories, declared once: a folder of tests/ each, named for what its tests need, which
// tests/run.js (npm test) picks from, and which a tool may read to say what a machine can run; and
// COVERS, the table from changed paths to the tests that cover them (npm test -- --changed). Plain
// data: it imports nothing and does nothing as it loads.
//
// A category is { name, summary, needs, requires, default, build, wasm }:
//     name      its folder below tests/ (its tests are the *.test.js files under it, at any depth)
//     summary   what it holds, in a line
//     needs     what its tests need beyond Node and `npm install`, as keys: "webgpu" (an adapter of
//               the webgpu package), "vulkan" (a device of the "vulkan" backend: Node 26.9 or later,
//               for node:ffi, and a GPU with Vulkan 1.3), "cuda" (a device of the "cuda" backend:
//               the same Node, and an NVIDIA GPU with a driver of CUDA 13), "browsers" (Playwright's Chromium, Firefox and WebKit),
//               "python:pytorch" and "python:tensorflow" (the environments of .venvs/, which
//               `npm run dependency` makes, or GRADWEAVER_PYTHON), "datasets" (datasets/downloads/),
//               "dist" (the built library and website); a test whose need is missing skips (fails
//               under GRADWEAVER_STRICT, for what CI has: helpers/strict.js)
//     requires  the same in words
//     default   whether it is in the development set, which `npm test` runs
//     build     whether `npm test` builds dist/ before it runs it (unless --no-build or --wasm)
//     wasm      whether "wasm" as the CPU backend changes what it tests: true, false, or the files
//               (paths from its folder) for which it does
export const CATEGORIES = [
    {
        "name": "unit",
        "summary": "the library's parts on the CPU, from src/, by part: core, ops, compiler, backends, layers, training, model, formats, api, tools",
        "needs": [],
        "requires": "Node only",
        "default": true,
        "build": false,
        "wasm": true
    },
    {
        "name": "conformance",
        "summary": "the conformance sweep on the CPU: every op, every dtype, compiled as the interpreter computes it",
        "needs": [],
        "requires": "Node only",
        "default": true,
        "build": false,
        "wasm": true
    },
    {
        "name": "gpu",
        "summary": "the WebGPU cases (cases/webgpu/) in Node, through the webgpu package",
        "needs": ["webgpu"],
        "requires": "a WebGPU adapter for the webgpu package (a GPU, or Mesa's lavapipe)",
        "default": false,
        "build": false,
        "wasm": true
    },
    {
        "name": "vulkan",
        "summary": "the Vulkan cases (cases/vulkan/) in Node, through node:ffi: the device, its memory and transfers",
        "needs": ["vulkan"],
        "requires": "Node 26.9 or later (node:ffi) and a GPU with Vulkan 1.3 (on Linux, or Mesa's lavapipe)",
        "default": false,
        "build": false,
        "wasm": false
    },
    {
        "name": "cuda",
        "summary": "the CUDA cases (cases/cuda/) in Node, through node:ffi: the device, its memory and transfers, the probe",
        "needs": ["cuda"],
        "requires": "Node 26.9 or later (node:ffi) and an NVIDIA GPU with a driver of CUDA 13 (R580 or later)",
        "default": false,
        "build": false,
        "wasm": false
    },
    {
        "name": "browser",
        "summary": "the pages Playwright opens (browser/pages/): the CPU backends, the WebGPU and WebGL cases, the GPU conformance sweep, the built website",
        "needs": ["browsers", "dist"],
        "requires": "Playwright's Chromium (or Edge), Firefox and WebKit, and a build",
        "default": false,
        "build": true,
        "wasm": false
    },
    {
        "name": "reference",
        "summary": "comparisons with Keras (keras-*.test.js) and PyTorch (pytorch*.test.js; gpt2.test.js with GPT-2's downloaded weights)",
        "needs": ["python:pytorch", "python:tensorflow"],
        "requires": "a Python with PyTorch and safetensors, and one with TensorFlow and Keras (npm run dependency -- --python)",
        "default": false,
        "build": false,
        "wasm": true
    },
    {
        "name": "zoo",
        "summary": "the model zoo: real architectures on real data beside PyTorch's own implementation (torchvision's, transformers'), from the same weights: predictions, a training step, a short run, text written",
        "needs": ["python:pytorch", "datasets"],
        "requires": "a Python with PyTorch, torchvision, transformers and safetensors (npm run dependency -- --python pytorch), the datasets (npm run dependency -- --datasets)",
        "default": false,
        "build": false,
        "wasm": false,
        // Two files at a time, after the other categories' (tests/run.js): each uses the GPU and
        // many threads, and side by side a dozen took most of the 10 minutes a file has.
        "concurrency": 2
    },
    {
        "name": "datasets",
        "summary": "the downloaded datasets: what each holds, and short trainings on real data",
        "needs": ["datasets"],
        "requires": "the datasets in datasets/downloads/ (npm run dependency -- --datasets)",
        "default": false,
        "build": false,
        "wasm": true
    },
    {
        "name": "package",
        "summary": "the package as it ships: the bundles in dist/, and the README's programs run through them",
        "needs": ["dist"],
        "requires": "a build",
        "default": false,
        "build": true,
        "wasm": false
    },
    {
        "name": "website",
        "summary": "the website: its server, pages, programs, demos and build",
        "needs": ["dist"],
        "requires": "a build, for the demos' copy of the library and the built site",
        "default": false,
        "build": true,
        "wasm": ["website-demos.test.js"]
    }
];

// What a changed path can have touched, for `npm test -- --changed`: the entry of the longest prefix
// that matches it says what to run: categories, folders or files below tests/. A changed file of
// tests/ is not looked up here unless it is listed (the runner runs it, or what imports it); a path
// of src/ that no entry matches runs the development set, and any other path nothing. A document
// (*.md) runs nothing wherever it is.
export const COVERS = [
    { "prefix": "src/core/", "run": ["unit", "conformance"] },
    // A pass copied into another graph: ops.predict() and ops.loss() in a Computation, a Nested layer.
    { "prefix": "src/core/graph/copy.js", "run": ["unit", "conformance", "gpu/webgpu-computation-models.test.js", "gpu/webgpu-computation-training.test.js", "vulkan/vulkan-computation-models.test.js", "vulkan/vulkan-computation-training.test.js", "cuda/cuda-computation-models.test.js", "cuda/cuda-computation-training.test.js", "gpu/webgpu-nested-models.test.js", "vulkan/vulkan-nested-models.test.js", "cuda/cuda-nested-models.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js"] },
    // Products finished by the work after them: those of the matrix units on "vulkan" and "cuda", the
    // convolutions and products of float32 on the three GPU backends.
    { "prefix": "src/core/compiler/epilogues.js", "run": ["unit/compiler", "vulkan/vulkan-finished.test.js", "cuda/cuda-finished.test.js", "gpu/webgpu-finished-convolutions.test.js", "vulkan/vulkan-finished-convolutions.test.js", "cuda/cuda-finished-convolutions.test.js", "gpu/webgpu-finished-products.test.js", "vulkan/vulkan-finished-products.test.js", "cuda/cuda-finished-products.test.js", "browser/browser-webgpu.test.js"] },
    { "prefix": "src/core/compiler/siblings.js", "run": ["unit/compiler", "vulkan/vulkan-training.test.js", "cuda/cuda-training.test.js", "gpu/webgpu-training.test.js"] },
    { "prefix": "src/core/compiler/prologues.js", "run": ["unit/compiler", "vulkan/vulkan-fused-reductions.test.js", "cuda/cuda-fused-reductions.test.js"] },
    { "prefix": "src/core/compiler/statistics.js", "run": ["unit/compiler", "gpu/webgpu-statistics.test.js", "vulkan/vulkan-statistics.test.js", "cuda/cuda-statistics.test.js", "browser/browser-webgpu.test.js"] },
    // Slices read where they are used run on the GPUs alone: their element-wise groups (cases/webgpu/elementwise.js).
    { "prefix": "src/core/compiler/views.js", "run": ["unit/compiler", "unit/backends/gpu-views.test.js", "gpu/webgpu-elementwise.test.js", "gpu/webgpu-batch-sizes.test.js", "vulkan/vulkan-elementwise-shared.test.js", "cuda/cuda-elementwise-shared.test.js", "browser/browser-webgpu.test.js"] },
    // The work on weights kept between a step's runs: the split, and the stores' stamps, which say when it is done again.
    { "prefix": "src/core/compiler/hoist.js", "run": ["unit/compiler", "unit/model", "gpu/webgpu-kept-work.test.js", "vulkan/vulkan-kept-work.test.js", "cuda/cuda-kept-work.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js"] },
    { "prefix": "src/core/runtime/variables/", "run": ["unit", "conformance", "gpu/webgpu-kept-work.test.js", "gpu/webgpu-step-edge-cases.test.js", "vulkan/vulkan-kept-work.test.js", "vulkan/vulkan-step-edge-cases.test.js", "cuda/cuda-kept-work.test.js", "cuda/cuda-step-edge-cases.test.js"] },
    // Steps fed and read on a device: what a resource keeps between runs, and when a submit waits.
    { "prefix": "src/core/runtime/executable/", "run": ["unit", "conformance", "gpu", "vulkan", "cuda", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js", "browser/browser-conformance.test.js"] },
    { "prefix": "src/ops/", "run": ["unit", "conformance", "reference/pytorch-ops.test.js"] },
    // Ops on tensors (gw.ops.eager) and Computations, on every backend; the sweep runs each op eagerly too.
    { "prefix": "src/ops/eager/", "run": ["unit/ops", "unit/api", "conformance", "gpu/webgpu-computations.test.js", "gpu/webgpu-computation-models.test.js", "gpu/webgpu-computation-training.test.js", "gpu/webgpu-handed-steps.test.js", "gpu/webgpu-conformance.test.js", "vulkan/vulkan-computations.test.js", "vulkan/vulkan-computation-models.test.js", "vulkan/vulkan-computation-training.test.js", "vulkan/vulkan-conformance.test.js", "cuda/cuda-computations.test.js", "cuda/cuda-computation-models.test.js", "cuda/cuda-computation-training.test.js", "cuda/cuda-conformance.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js", "browser/browser-conformance.test.js"] },
    { "prefix": "src/dtypes/", "run": ["unit", "conformance"] },
    { "prefix": "src/backend/", "run": ["unit", "conformance", "gpu", "vulkan", "cuda"] },
    { "prefix": "src/backend/cpu/", "run": ["unit", "conformance"] },
    { "prefix": "src/backend/js/", "run": ["unit", "conformance"] },
    { "prefix": "src/backend/wasm/", "run": ["unit", "conformance", "browser/browser.test.js"] },
    { "prefix": "src/backend/gpu/", "run": ["gpu", "vulkan", "cuda", "unit/backends", "unit/api", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js"] },
    // Its shaders, helpers and list of kernels are the "vulkan" backend's too, compiled by its compiler.
    { "prefix": "src/backend/webgpu/", "run": ["gpu", "vulkan", "cuda", "unit/backends", "unit/api", "browser/browser-webgpu.test.js"] },
    // Its dtypes are the "cuda" backend's too.
    { "prefix": "src/backend/vulkan/", "run": ["vulkan", "cuda", "unit/backends", "unit/api"] },
    { "prefix": "src/backend/cuda/", "run": ["cuda", "unit/backends", "unit/api"] },
    // The desktop backends' module, and the stand-ins the browser bundle holds in its place.
    { "prefix": "src/backend/desktop", "run": ["unit/backends", "unit/api", "vulkan", "cuda", "package"] },
    { "prefix": "src/backend/webgl/", "run": ["unit/backends", "unit/api", "browser/browser-webgl.test.js"] },
    { "prefix": "src/backend/remote/", "run": ["unit/backends", "unit/model", "unit/api", "browser/browser.test.js"] },
    { "prefix": "src/layers/", "run": ["unit/layers", "unit/compiler", "unit/model", "reference", "zoo"] },
    // A model inside another (gw.layers.Nested): the layer, and the model's side of it.
    { "prefix": "src/layers/nested/", "run": ["unit/layers", "unit/model", "reference/pytorch.test.js", "gpu/webgpu-nested-models.test.js", "vulkan/vulkan-nested-models.test.js", "cuda/cuda-nested-models.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js", "zoo/fine-tuning.test.js"] },
    { "prefix": "src/activations/", "run": ["unit/layers", "unit/compiler", "unit/model"] },
    { "prefix": "src/initializers/", "run": ["unit/layers", "unit/model", "reference/keras-initializers.test.js"] },
    { "prefix": "src/regularizers/", "run": ["unit/training", "unit/layers", "unit/model", "reference/keras-regularizers.test.js"] },
    { "prefix": "src/losses/", "run": ["unit/training", "unit/compiler", "unit/model", "reference/keras-losses.test.js", "zoo"] },
    { "prefix": "src/metrics/", "run": ["unit/training", "unit/layers", "unit/model"] },
    { "prefix": "src/optimizers/", "run": ["unit/training", "unit/model", "reference/keras-optimizers.test.js", "reference/pytorch-optimizers.test.js", "zoo"] },
    { "prefix": "src/model/", "run": ["unit"] },
    { "prefix": "src/model/nested-side.js", "run": ["unit/layers", "unit/model", "gpu/webgpu-nested-models.test.js", "vulkan/vulkan-nested-models.test.js", "cuda/cuda-nested-models.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js", "zoo/fine-tuning.test.js"] },
    { "prefix": "src/model/build/nested.js", "run": ["unit/layers", "unit/model", "gpu/webgpu-nested-models.test.js", "vulkan/vulkan-nested-models.test.js", "cuda/cuda-nested-models.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js", "zoo/fine-tuning.test.js"] },
    // What a Computation reads of a model (ops.predict()), on the CPU and the GPUs.
    { "prefix": "src/model/computation-side.js", "run": ["unit/ops", "gpu/webgpu-computation-models.test.js", "gpu/webgpu-computation-training.test.js", "vulkan/vulkan-computation-models.test.js", "vulkan/vulkan-computation-training.test.js", "cuda/cuda-computation-models.test.js", "cuda/cuda-computation-training.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js"] },
    // What a training loop over a model in a Computation reads and writes of it (ops.update()).
    { "prefix": "src/model/computation-training.js", "run": ["unit/ops", "gpu/webgpu-computation-training.test.js", "vulkan/vulkan-computation-training.test.js", "cuda/cuda-computation-training.test.js", "browser/browser-webgpu.test.js", "browser/browser-webgl.test.js"] },
    { "prefix": "src/model/distribution/", "run": ["unit/layers/nested-resources.test.js", "unit/model", "unit/api", "gpu/webgpu-distribution.test.js"] },
    { "prefix": "src/model/pytorch/", "run": ["unit/model", "unit/api", "reference/pytorch.test.js", "reference/pytorch-recurrent.test.js", "reference/pytorch-import.test.js"] },
    { "prefix": "src/model/safetensors/", "run": ["unit/model", "unit/api", "reference/pytorch.test.js", "reference/pytorch-import.test.js", "reference/keras-import.test.js"] },
    { "prefix": "src/model/import/", "run": ["unit/layers/nested-files.test.js", "unit/model", "reference/pytorch-import.test.js", "reference/pytorch-training.test.js", "reference/keras-import.test.js", "zoo"] },
    { "prefix": "src/model/generation/", "run": ["unit/model", "gpu/webgpu-training.test.js", "browser/browser-webgl.test.js", "zoo/gpt2.test.js", "zoo/smollm.test.js", "zoo/translation.test.js"] },
    // The decoding pass, of one input and of one of several (generation: { input }).
    { "prefix": "src/model/build/decoding.js", "run": ["unit/model", "gpu/webgpu-training.test.js", "browser/browser-webgl.test.js", "zoo/gpt2.test.js", "zoo/translation.test.js"] },
    { "prefix": "src/model/build/held.js", "run": ["unit/model", "gpu/webgpu-training.test.js", "browser/browser-webgl.test.js", "zoo/translation.test.js"] },
    { "prefix": "src/precision/", "run": ["unit/layers/nested-resources.test.js", "unit/layers/nested-models.test.js", "unit/model", "unit/compiler", "gpu/webgpu-precision.test.js"] },
    { "prefix": "src/data/", "run": ["unit/model", "unit/core", "gpu/webgpu-tensor-datasets.test.js"] },
    { "prefix": "src/data/tokenizers/", "run": ["unit/model/tokenizers.test.js", "unit/model/tokenizers-wordpiece.test.js", "unit/model/tokenizer-fixtures.test.js", "unit/api", "datasets/tokenizers.test.js", "reference/tokenizers.test.js"] },
    { "prefix": "src/formats/", "run": ["unit/formats", "unit/tools/build.test.js", "reference/formats.test.js", "reference/hdf5.test.js", "reference/numpy.test.js", "unit/model/torch-file.test.js", "reference/pytorch-files.test.js", "unit/model/onnx-export.test.js", "unit/model/onnx-import.test.js", "reference/onnx-export.test.js"] },
    { "prefix": "src/model/torch-file/", "run": ["unit/model/torch-file.test.js", "unit/model/torch-modules.test.js", "unit/model/torch-writer.test.js", "reference/pytorch.test.js", "unit/model/import.test.js", "reference/pytorch-files.test.js", "reference/pytorch-import.test.js"] },
    { "prefix": "src/model/keras/", "run": ["unit/layers/nested-files.test.js", "unit/model/keras-import.test.js", "reference/keras-files.test.js", "reference/keras-export.test.js", "unit/model/tensor-files.test.js"] },
    { "prefix": "src/model/npy/", "run": ["unit/formats/npy.test.js", "reference/numpy.test.js", "unit/model/tensor-files.test.js"] },
    { "prefix": "src/model/tfjs/", "run": ["unit/layers/nested-files.test.js", "unit/model/tfjs.test.js", "reference/tfjs-files.test.js"] },
    { "prefix": "src/model/onnx/", "run": ["unit/layers/nested-files.test.js", "unit/model/onnx-export.test.js", "unit/model/onnx-import.test.js", "unit/model/onnx-import-ops.test.js", "unit/model/onnx-import-normalize.test.js", "unit/model/import-edge-cases.test.js", "reference/onnx-export.test.js", "reference/onnx-import.test.js", "reference/onnx-import-keras.test.js", "reference/onnx-import-diffusion.test.js", "reference/onnx-website.test.js", "gpu/webgpu-training.test.js"] },
    { "prefix": "src/model/shards.js", "run": ["unit/model/torch-modules.test.js", "reference/pytorch-files.test.js"] },
    { "prefix": "src/compiler/", "run": ["unit/compiler", "unit/api"] },
    { "prefix": "src/index.js", "run": ["unit"] },
    { "prefix": "src/errors.js", "run": ["unit"] },
    { "prefix": "src/version.js", "run": ["unit/api", "package"] },
    { "prefix": "src/index.d.ts", "run": [], "note": "the declarations: npx -p typescript tsc --noEmit src/index.d.ts" },
    { "prefix": "src/types/", "run": [], "note": "the declarations: npx -p typescript tsc --noEmit src/index.d.ts" },
    { "prefix": "src/build/", "run": ["unit/tools/build.test.js", "package", "website", "browser/browser-website.test.js", "browser/browser-website-tools.test.js"] },
    { "prefix": "src/website/", "run": ["website", "browser/browser-website.test.js"] },
    { "prefix": "src/serve.js", "run": ["website"] },
    { "prefix": "src/icons/", "run": ["website"] },
    { "prefix": "src/uninstall.js", "run": ["unit/tools"] },
    { "prefix": "src/features/", "run": ["unit/backends/features.test.js", "unit/api"], "note": "and its document: npm run features" },
    { "prefix": "docs/architecture/backend-features.md", "run": ["unit/backends/features.test.js"] },
    { "prefix": "docs/website/pages/docs/ops/", "run": ["unit/backends/features.test.js", "website", "browser/browser-website.test.js"] },
    { "prefix": "src/dependency/", "run": ["unit/tools/dependency.test.js", "unit/tools/dependency-report.test.js"], "note": "and try it: npm run dependency -- --check" },
    { "prefix": "src/dependency/python/", "run": ["unit/tools/dependency.test.js", "reference"], "note": "and try it: npm run dependency -- --python --check" },
    { "prefix": "docs/website/", "run": ["website", "browser/browser-website.test.js", "browser/browser-website-tools.test.js"] },
    { "prefix": "docs/website/js/demos/speed-", "run": ["website", "browser/browser-website-tools.test.js", "reference/onnx-website.test.js"] },
    { "prefix": "docs/", "run": [], "note": "documents" },
    { "prefix": "examples/nlp/gpt2/", "run": ["reference/gpt2.test.js"], "note": "and run it: node examples/nlp/gpt2/main.mjs" },
    { "prefix": "examples/", "run": [], "note": "examples: CI runs those that train in seconds" },
    { "prefix": "datasets/", "run": ["datasets", "unit/tools/dataset-readers.test.js", "unit/tools/dataset-downloads.test.js"] },
    { "prefix": "dist/", "run": ["package", "website", "browser"] },
    { "prefix": "package.json", "run": ["unit", "package"] },
    { "prefix": "eslint.config.mjs", "run": [], "note": "npm run lint" },
    { "prefix": ".github/", "run": [], "note": "the workflows: CI's, and publishing's" },
    { "prefix": "tests/run.js", "run": ["unit/tools/runner.test.js", "unit/tools/runner-edge-cases.test.js"], "note": "and try it: npm test -- --list" },
    { "prefix": "tests/bench/", "run": ["unit/tools/bench-catalog.test.js"], "note": "benchmarks, not tests: their catalog's test (and npm run bench -- --list)" }
];
