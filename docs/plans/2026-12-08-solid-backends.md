# Plan: A solid base for the five backends

**Status:** in progress; steps 1 and 2 done (2026-12-08): the conformance sweep, on `"js"` and `"wasm"`, which found every op in agreement; and the declared features on the CPU backends: `compile.precision`, kernel dtype declarations and the upgrade of older op versions. The decisions below are confirmed (2026-12-08).
**Date:** 2026-12-08
**Related:** the core plan's [milestones](2026-11-27-core-architecture.md#milestones) 3 and 4, whose open parts this takes up; [the GPU plan](2026-11-27-desktop-gpu-acceleration.md), whose Phase 3 (the native backends) waits for this one; [the WebGL plan](done/2026-12-01-webgl-backends.md) and [the WebAssembly plan](done/2026-11-30-webassembly-backend.md).

## Goal

Before GradWeaver gains a backend, the five it has (`"js"`, `"wasm"`, `"webgl"`, `"webgl2"`, `"webgpu"`) are made solid:

- every op runs on every backend, for every dtype it takes, and agrees with the reference: bit for bit on the CPU, within float32 precision on a GPU, exactly where a result must be exact;
- nothing that the declarations promise throws "is not implemented yet";
- a device that cannot calculate as the backend needs is refused when it is added, with an error that says why, never trained on with wrong results;
- the platforms the README marks "not tested yet" are tested, or the plan says what testing them needs;
- then, measured, the work the web backends leave to the host or to an op's parts.

**In this order** ([decision 1](#decisions)): a feature is built and tested on `"js"` first, the backend that runs everywhere and is the reference; then on the web backends; then it is made fast. The steps below follow it.

## What exists

- **Tests per op:** every op has a definition, a general `"js"` kernel and a gradient rule or a decomposition (`tests/graph.test.js`), its values are tested in `tests/kernels.test.js` and its gradient numerically in `tests/autodiff.test.js`; compiled steps are compared with the interpreter for every element-wise op and every pair of native dtypes, for random graphs and for training. The GPU cases (`tests/webgpu-cases/`, `tests/webgl-cases/`) are written by hand, a group of ops or layers at a time. **No test runs every op of the registry on every backend**: an op, a dtype or an edge value (±0, NaN, ±Infinity, a dimension of 0, the batch dimension) that no case names is not checked anywhere but on `"js"`.
- **Declared, not implemented:** the compile option `precision` (`COMPILE_OPTIONS_TO_COME` in `src/model/compile.js`); a `fallback` to a resource that is not `"js"`; a `fallback` for a model on another instance's resource (`src/model/remote/remote-replica.js`); the storage, compute and accumulation dtypes of a plugin's kernel declarations (milestone 4). Also: a graph saved with an older version of an op loads but cannot run (`src/ops/registry.js`).
- **`"wasm"`:** products, convolutions, attention, normalization, pooling and the reductions in WebAssembly SIMD; every other op (softmax, `gather`, the shape ops) on the `"js"` kernels, which is correct and only slower.
- **`"webgl"`** (WebGL 1, no integers in its shaders) leaves to the host: int32 and uint32 values, and with them `gather`, `scatterAdd`, `indexSelect`, `indexAdd` and `Embedding` by int32 indices, the sparse losses' and metric's class numbers, `argMax` and `argMin`; `isNaN` and `isFinite`; random numbers, and with them dropout and the noise layers. **`"webgl"` and `"webgl2"`** run `attention`, `attentionGrad` and `quantizedMatmul` as their parts. **Every GPU backend** runs `PSNR` on the host. (The website's Ops and Layers pages label each.)
- **Devices that misreport:** WebKit's WebGL 1 (Playwright's WebKit on Linux, found 2026-12-08) reports highp floats with 23 bits and float render targets, but calculates like half floats: values off near the 10th bit, indices wrong past 2048. The backend trusts what the context reports (`getShaderPrecisionFormat` in `src/backend/webgl/context.js`), so it trains there with wrong results: 65 cases of the WebGL page fail. `"webgl2"` passes every case on the same browser.
- **Lost devices and limits:** a lost WebGPU device or WebGL context ends the model's calls with `ResourceLostError`, and a tensor larger than a device holds is refused with `OutOfMemoryError`. The losses are tested on both, the refusal on WebGL.
- **`"webgpu"`, open since milestone 3:** calculating in float16 (`shader-f16` only stores); 8-bit dtypes stored four to a word; shapes as shader parameters (a new batch size compiles new shaders, 0.1 to 0.3 s); dropout inside attention's kernels (a layer with dropout keeps the decomposition, on every backend); reductions fused with the element-wise work before them; a compile cache kept between runs.
- **Platforms not tested:** `"webgpu"` in Node.js on Linux (Vulkan) and macOS (Metal), in Firefox and in Safari; Android and iOS browsers. Tested: Node.js on Windows (Direct3D 12, NVIDIA and AMD), Chromium-based browsers on a GPU and on SwiftShader; WebGL in Edge, Firefox and WebKit.

## Steps

### On `"js"`, the reference

1. **A conformance sweep, generated from the op registry.** For every registered op: inputs for every dtype its definition takes, at shapes that cover the batch dimension, a dimension of 0, one element and broadcasting, and values that cover ±0, NaN, ±Infinity, the dtype's limits and subnormals; its attributes at their defaults and at a few chosen values (written cases, where a generated value would be meaningless: an axis, a kernel size). The sweep compares the interpreter with compiled `"js"` steps, fused and not, bit for bit; and checks each differentiable op's gradient numerically. The cases are data (`tests/conformance/`), free of Node, so that the GPU pages run the same ones later. What it finds is fixed, each with a test in an edge-cases file. Done (2026-12-08): `tests/conformance.test.js` and `tests/conformance/` ([testing-and-tools.md](../architecture/testing-and-tools.md#the-conformance-sweep) describes them). Every op of the registry has cases, or a reason in `EXEMPT` (the four state ops, which every case and the training tests use); the 52 element-wise ops' are made from their definitions, the other 58 ops' written, a family a file, and a test fails for an op without either. The dtypes: the 16 built-in ones and five that names and classes make (`int5`, `uint3`, `float6_e3m2`, `float12_e5m6_ieee`, a codebook); every pair of them for the element-wise ops with two inputs, `matmul`, `dense` and `conv2d` (whose rules promote any pair: 420 mixed pairs each, which no test had met), and every integer dtype as indices for `gather`, `scatterAdd`, `indexSelect` and `indexAdd`. Compiled steps, with the compiler's passes and without fusion and rewrites, agree with the interpreter bit for bit in every case, on `"js"` and on `"wasm"` (`npm run test:wasm`); every differentiable op's gradient agrees with central differences in float64 (336 cases, a quantization's scales included), and compiled with interpreted. A planted mistake shows the sweep would see one: a kernel of `add` that gives +0 for -0 + -0, and a gradient rule off by a factor. 210 tests, about 10 seconds. Two things differ from the text above:
    - **Threads are not swept.** A kernel splits its work only from `THREAD_WORK` (2^20 multiply-adds), far above a case's size; `tests/threads.test.js` compares large ones on several threads, as before.
    - **The cases are not in the op definitions**, which would put test data in the bundle: they are in `tests/conformance/`, and the test that every op has cases makes a new op get them.
2. **The declared features, on `"js"`:**
    - **`compile.precision`**, a model's default float dtype ([decision 3](#decisions)): a precision plan that gives every float weight and layer output that dtype, which a plan given with `gw.precision.apply()` then overrides tensor by tensor. It rounds values and never changes how an op calculates, as every plan, so `suggest()` and the tests' comparisons hold.
    - **Kernel dtype declarations** (milestone 4): a `KernelDefinition` names today only the result dtypes it handles (`dtypes`); it gains which dtypes it stores, calculates and accumulates in (the fields designed in this step, beside `dtypes`, and declared in `src/types/backend.d.ts`), kernel selection takes a kernel only for what it declares, and the compiler casts around a kernel that calculates in a wider dtype than it stores. The built-in `"js"` kernels declare theirs.
    - **Graphs of older op versions:** an op's definition may give an adapter from an older version, and loading runs it; no op has a second version yet, so this is the mechanism and a test with an op of a test's own.

    Done (2026-12-08), on `"js"` and `"wasm"`, with three choices made on the way:
    - **`compile.precision`** (`src/precision/uniform.js`) is the uniform plan of its dtype over every trained weight and layer output in float32: float32 is what it replaces, so what a layer chose for itself (a float64 weight) keeps its dtype. `create()` and `load()` apply it to what they build, and the variables start where they would have: their initializers' values, or a file's, with a checkpoint's optimizer state and counters. `gw.precision.apply()` takes it too, under its plan's entries; a model keeps its compile options without it, so a later plan is not narrowed again. `tests/precision-compile.test.js`: a model made with it is the model made without it and given the plan by hand, bit for bit (evaluating, predicting with weights and with masters, training), for float16, bfloat16 and an FP8 format made by class; a checkpoint loaded with it keeps its masters and optimizer state byte for byte.
    - **Kernel dtype declarations** (`src/backend/kernel-dtypes.js`): the roles are entries of `dtypes`, `{ storage, compute, accumulate }`, rather than fields beside it, since the registry already took such entries; `registerKernel()` now takes them, and a function for a family of dtypes, and checks them. `plan()` shows `computeDType` and the new `accumulateDType` (float64 for the sums of floats on a CPU). The general `"js"` kernels declare every dtype as the reference calculates it, the composite ones and `"wasm"`'s float32 (summed in float64) and float64. Casting around is done without conversion nodes: on a device of host memory, a kernel of float32 (or float64) runs a packed float that the host holds in that array (bfloat16, FP8, FP4, codebooks), made for the node as float32 and its result rounded afterwards, which is what the reference does, so the result is the same bit for bit; never a composite op, whose reference rounds what its decomposition stores. So `"wasm"`'s products now run bfloat16 and FP8 nodes; the sweep checks them on `npm run test:wasm`. A kernel that declares a narrower compute dtype than its storage is not refused: `plan()` shows it. Tests: `tests/extensions.test.js` (a plugin's kernel, through the package) and `tests/compiler-kernels.test.js` (the built-in declarations, and where nothing is cast around: a GPU device, a composite op, float16, integers).
    - **Older op versions:** the adapter is the older version's `upgrade` (`src/ops/registry.js`), not a field of the newer one: the older version stays defined anyway, since loading checks a node by its own version's attributes and rules. `rebuildModel()` puts the upgrade in place of each such node before anything is built on the graph (`src/model/build/upgrade.js`), and checks that it gives the node's shapes and dtypes. `tests/op-versions.test.js`: a model saved with version 1 of an op of its own loads after version 2 replaced it and predicts and trains as before, bit for bit; one without an upgrade is refused by `load()`, which says why.

### On the web backends

3. **The sweep on every backend.** `"wasm"` against `"js"`, bit for bit, on one thread and several. The GPU backends within float32 precision and exactly where the result must be exact (integers, comparisons, rounding to a narrow dtype), in Node where WebGPU has an adapter and on the browser pages in Chromium, Firefox and WebKit; an op that a backend leaves to the host or runs as its parts is run there and checked all the same. What it finds is fixed on that backend.
4. **Devices are measured, not trusted.** When a WebGL resource is added, a probe shader calculates what the backend relies on: float32 arithmetic to 24 bits, integer-valued floats up to 2^24 (indices), NaN and infinities where the backend expects them, rendering to the texture format it picked. A device that falls short is refused with an error that names what it got wrong ([decision 4](#decisions)), and `"auto"` goes on to the next backend. WebGPU gets the same probe, which costs one shader, though no device has been seen to fail it. The tests treat a refused device as one that is not there: WebKit's WebGL 1 cases skip, saying why.
5. **The declared features, on the web backends:** `compile.precision` and the kernel dtype declarations on each (a GPU's narrow storage and float32 arithmetic become declarations rather than special cases); a `fallback` to any resource, not only `"js"`, values moving between the two through the host as they do between the GPU and the host today; and a `fallback` on another instance's resource, where the other instance falls back on its side.
6. **Platforms.** WebGPU in Playwright's Firefox and WebKit, where they give an adapter (probed first; on this machine WebKit's WebGL needed system libraries, its WebGPU may need more); in Node.js on Linux through Vulkan, in CI too if Dawn's SwiftShader Vulkan runs there; Deno and Bun added to CI, running the platform examples, which only Node runs there now. What needs hardware this project's machines do not have (macOS and Metal, Safari 26, Android, iOS) stays marked "not tested yet", and the README says so per platform, as it does.

### Faster, measured first

Each of these is measured before it is built, and kept only if it pays, as in the earlier speed plans:

7. **Dropout inside attention's kernels**, on `"js"` first (the decomposition's random numbers, bit for bit), then `"wasm"` and the GPUs, so that a Transformer with dropout trains with the fused op.
8. **`"wasm"`:** kernels for the ops it leaves to `"js"` where a profile of the benchmarks shows them (softmax and `gather` first).
9. **WebGL:** attention as a kernel of its own on `"webgl2"`; on `"webgl"`, `argMax`, `argMin` and `gather` with float indices where every index is below 2^24 (exact in float32), so that `Embedding` and the sparse losses stay on the GPU ([open question 1](#open-questions)).
10. **`"webgpu"`:** shapes as shader parameters, where the batch size changes (an epoch's last batch, `predict()` of many sizes); reductions fused with the work before them; arithmetic in float16 where a plan asks for it and the device has `shader-f16`; the new optimizers' training steps measured (step 2 of [the optimizers plan](done/2026-12-08-optimizers-losses-initializers.md), which needs a machine with a WebGPU adapter).

## Testing

- **The sweep** is the new test: `tests/conformance.test.js` on `"js"` and `"wasm"` (and under `npm run test:wasm`), the same cases on the GPU pages and in `tests/webgpu-*.test.js`. It counts the cases it runs per op and backend, so that a change that drops cases shows.
- **Each declared feature** with tests of its own: `compile.precision` against the same plan given by hand, bit for bit; kernel dtype declarations with a plugin's kernel (`tests/extensions.test.js`, through the public package); a `fallback` between two resources against the model on one.
- **The probe** with a device that lies: a wrapped context (a Proxy, as the tests that wrap devices do) that reports highp and rounds what the probe reads back to half precision, so that the refusal is tested in every browser, not only in WebKit.
- Every step keeps the rules of every part: the compiled step and the interpreter agree bit for bit on the CPU, `"js"` and `"wasm"` give the same results for any number of threads, and a GPU agrees within float32 precision.

## Risks

- **The sweep finds a lot.** Generated cases reach corners no case has, on five backends; fixing them is the work of steps 1 and 3, and they may take longer than the rest.
- **Tolerances.** A GPU agrees within float32 precision, which for a long sum or a transcendental function is wider than one rounding; the sweep needs a bound per op family (the hand-written cases have them), and a bound too loose would hide a bug.
- **The probe refuses devices that work for most models.** WebKit's WebGL 1 trains a small model to the same accuracy for all its half precision; a refusal is still right, since results that differ silently are worse than a backend that says no, and `"auto"` falls back to `"wasm"`.
- **CI's time.** The sweep runs on every backend in three browser engines; it must stay within minutes, by sampling dtypes per op family where the full product is large.

## Decisions

Confirmed on 2026-12-08:

1. **`"js"` first, then the web backends, then speed**, for every feature: the reference that runs everywhere is never behind the others.
2. **The conformance cases are generated from the op registry**, with hand-given cases only where a generated value would be meaningless, so that a new op is checked on every backend without a case being written for it.
3. **`compile.precision` is a uniform precision plan**: every float weight and layer output in the given dtype, masters as a plan makes them, and a plan given later overrides it per tensor. It changes how values are rounded, never how an op calculates.
4. **A device that calculates below what its backend needs is refused when it is added**, with an error that says what the probe measured, rather than trained on with a diagnostic.
5. **`"webgl"` keeps int32 and uint32 values on the host**: GLSL ES 1.00 has no integers, and a float holds one exactly only below 2^24. Step 9 moves only ops whose integer results are indices below 2^24 to the GPU.

## Not in this plan

- New backends (Phase 3 of [the GPU plan](2026-11-27-desktop-gpu-acceleration.md): `"cuda"`, `"rocm"`, `"oneapi"`, and `"directx"`, `"vulkan"`, `"metal"`): the next plan, once this one is done.
- Splitting a tensor larger than a device's largest buffer or texture: it is refused with `OutOfMemoryError`, as today.
- A compile cache kept between runs (IndexedDB, a file): [open question 5](2026-11-27-core-architecture.md#open-questions) of the core plan.

## Open questions

1. **Indices as floats on `"webgl"`:** worth the special case? It keeps `Embedding` and the sparse losses on the GPU of a WebGL 1 device, which is an old device by now; measured in step 9 before it is built.
2. **Which platforms can be tested at all:** a Mac (Metal, Safari 26), an Android phone (Chrome's WebGPU), an iPhone or iPad. Step 6 tests what this project's machines reach; the rest needs a machine that has it.
3. **The sweep's size:** every dtype of every op on five backends and three browser engines may be too much for CI; which part runs on every push, and which only before a release?
