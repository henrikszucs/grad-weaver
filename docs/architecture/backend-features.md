# What each backend does, and what is missing

For a developer or a user who wants to know, per backend, what works and what does not. The tables of dtypes and ops are generated from the registries (`npm run features`, `src/features/`), so they cannot drift from the code; the rest is written by hand from the code, and [How this document is kept](#how-this-document-is-kept) says which is which. How each backend is built is in [cpu-backends.md](cpu-backends.md), [webgpu.md](webgpu.md), [webgl.md](webgl.md), [vulkan.md](vulkan.md) and [cuda.md](cuda.md); what is tested where, in [testing-and-tools.md](testing-and-tools.md).

## The backends

- **Implemented**, in `src/backend/`: `"js"` (the CPU in JavaScript: the default and the reference), `"wasm"` (the CPU, with kernels in WebAssembly SIMD), `"webgl"` (a GPU through WebGL 1; in two configurations, texels of floats or, where WebGL 1 cannot render to float textures, of bytes), `"webgl2"` (WebGL 2), `"webgpu"`, `"vulkan"` (a GPU through Vulkan, in Node.js 26.9 or later, on Windows and Linux), `"cuda"` (an NVIDIA GPU through its driver, in Node.js 26.9 or later, on Windows and Linux: [its plan](../plans/2026-12-15-cuda-backend.md)), and `"remote"` (a resource of another GradWeaver instance, which runs it on one of the seven).
- **Not planned**: `"rocm"`, `"oneapi"`, `"directx"` and `"metal"` ([the GPU backends plan](../plans/2026-11-27-desktop-gpu-acceleration.md#decisions), decision 15).

## Capabilities by backend

"Host" is the CPU of the instance that runs the model. A step on a GPU backend runs there what the GPU cannot: with the `"js"` kernels, on the calling thread.

| | `"js"` | `"wasm"` | `"webgl"` | `"webgl2"` | `"webgpu"` | `"vulkan"` | `"cuda"` | `"remote"` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training, evaluation, inference | yes | yes | yes | yes | yes | yes | yes | yes, on the other instance |
| Runs in | every runtime | every runtime whose WebAssembly has SIMD (1) | browsers: pages, and workers with `OffscreenCanvas`; not Node.js, Deno or Bun | as `"webgl"` | browsers with WebGPU; Node.js with the `webgpu` package (Dawn); Deno | Node.js 26.9 or later (`node:ffi`), Deno (with `--allow-ffi`) and Bun, through their FFIs, on Windows and Linux; not browsers | Node.js 26.9 or later (`node:ffi`), Deno (with `--allow-ffi`) and Bun, through their FFIs, with NVIDIA's driver of CUDA 13 (R580 or later) and a GPU of Maxwell or newer, on Windows and Linux (tested in WSL); not browsers | wherever a channel reaches the other instance |
| `"auto"` picks it | last | where no GPU backend is taken | third, not on a software renderer | second, not on a software renderer | first, but after `"cuda"` or `"vulkan"` where one is taken | first but after `"cuda"`, on NVIDIA's GPUs, where it was measured faster than `"webgpu"`; not on other vendors' yet, nor on a CPU (lavapipe) | first, on Windows and Linux (where the first GPU is Maxwell or newer) | never |
| Threads (`options.threads`) | yes (2) | yes (2) | no | no | no | no | no | the other resource's |
| Results | the reference: the interpreter's, bit for bit, for any number of threads | those of `"js"`, bit for bit | within float32 precision; integers exactly (3) | as `"webgl"` | as `"webgl"` | as `"webgl"`; float64 in float64, its functions within 1e-12 of the host's | as `"vulkan"`, whose kernels it runs | its backend's |
| NaN, infinities, -0 | as the reference (which NaN, its payload, is not promised) | as `"js"` | not promised (4) | kept (5) | kept (5) | kept (5) | kept (5) | its backend's |
| Dtypes | every dtype, in its host array | as `"js"` | what float32 holds exactly, as float32 values; int32 only as indices (6) | in 32-bit words | in 32 bits, narrow floats in 16 with `shader-f16`; int8 and int4 variables that are not trained (a quantized file's codes) packed in 8 and 4 bits | each in its own width where the GPU has the feature (float64, float16, the 8- and 16-bit integers), else as `"webgpu"`; the narrow floats in float16; int4 variables that are not trained packed in 4 bits (int8 too where the device has no 8-bit integers) | as `"vulkan"` with every feature: float64, float16 and the 8- and 16-bit integers in their own widths, the narrow floats in float16, int4 variables that are not trained packed in 4 bits | the other resource's |
| A probe refuses a device that calculates wrongly | no device to probe | — | yes (7) | yes (7) | yes (7) | yes (7) | yes (7) | — |
| Choosing a GPU (`listDevices()`, `device`) | — | — | by power preference, which a browser may ignore | as `"webgl"` | by index or name; in Node.js any GPU Dawn sees, by name | by index or name, any GPU Vulkan sees, discrete ones first | by index or name, any GPU NVIDIA's driver sees | — |
| The application's own device | — | — | its WebGL 1 context, or a canvas | its WebGL 2 context, or a canvas | its `GPUDevice` | no | no | — |
| Tensors kept on the resource (`tensor.to()`, `predict()` on them, batches of a dataset) | host memory | host memory | yes | yes | yes | yes | yes | no: a `TypeError` (8) |
| `fromPixels()` and `toPixels()` | on the host | on the host | on the GPU: images, video frames, canvases, its context's textures; draws into a texture or the context's canvas | as `"webgl"` | on the GPU: the same sources and a `GPUTexture`; draws into a `GPUTexture`, a canvas's current texture included | on the host, the tensor then copied to the resource | as `"vulkan"` | no |
| `fromBuffer()` and `toBuffer()` | — | — | no | a `WebGLBuffer` | a `GPUBuffer` | no | no | — |
| Fused element-wise groups (`compile.fusion`) | generated JavaScript (9) | WebAssembly for groups of float32 and bool values, JavaScript for the others (9) | fragment shaders, GLSL ES 1.00 (10) | fragment shaders, GLSL ES 3.00 (10) | compute shaders, WGSL (10) | compute shaders, WGSL compiled to SPIR-V (10) | those of `"vulkan"`, their SPIR-V written as PTX (10) | its backend's |
| Products finished by the element-wise work after them | no | no | no | no | no | `matmul` and `matmulTransposed` on the matrix units (14) | those of `"vulkan"` (14) | its backend's |
| Reductions through the element-wise work before them | no | no | no | no | no | split `reduceSum` and `reduceMean` of float32 (15) | those of `"vulkan"` (15) | its backend's |
| Split sums in one pass (the last workgroup adds up the others' sums) | — | — | no | no | no: two passes, without a fence of the device's scope | split reductions of 32-bit sums, and `variance` (16) | `variance` (16) | its backend's |
| A value's mean and variance in one kernel (a batch normalization's statistics) | — | — | no | no | no | yes (17) | yes (17) | its backend's |
| Rewrites (`compile.rewrites`): `dense`, `conv2dBias`, `matmulTransposed` | yes | yes | yes | yes | yes | yes | yes | its backend's |
| Attention as one op | yes (11) | yes (11) | no: its parts | without dropout (11) | yes (11) | yes (11) | yes (11) | its backend's |
| Random numbers in a step (dropout, noise) | a kernel | the `"js"` kernel | on the host | on the GPU | on the GPU | on the GPU | on the GPU | its backend's |
| Dropout inside attention's kernels | yes | yes | no | no: its parts | yes | yes | yes | its backend's |
| A step at a new batch size | a new plan; nothing to compile but generated loops | as `"js"` | a new plan, whose programs are compiled | as `"webgl"` | a new plan, on shaders that read sizes as parameters, shared by batch sizes (12) | a new plan, whose kernels are compiled for it (12) | as `"vulkan"`, the driver compiling each kernel's PTX (12) | its backend's |
| Assignments made in the variable's memory | — | — | no (a draw cannot read the texture it writes) | no | yes | yes | yes | its backend's |
| `compile.kernels`, `compile.precision` | yes | yes | yes | yes | yes | yes | yes | yes |
| `compile.fallback` | nothing to fall back from (13) | as `"js"` | yes: `"resource:<id>"` of any local backend | as `"webgl"` | as `"webgl"` | as `"webgl"` | as `"webgl"` | the other instance's CPU (13) |
| Kernels of plugins (`gw.backend.registerKernel()`) | yes | yes, and it runs those of `"js"` | yes | yes | yes | yes | yes | no: they are registered in the other instance |
| What ends a device, after which its steps fail | its removal; a worker thread that ended by itself | as `"js"` | its removal; the context lost (it is not restored) | as `"webgl"` | its removal; the `GPUDevice` lost | its removal; the device lost (`VK_ERROR_DEVICE_LOST`) | its removal; a result of CUDA that leaves the context unusable (a kernel stopped by Windows' watchdog, or one that failed on the GPU), which ends every `"cuda"` resource of the process for the rest of it | its removal; the channel closed; a request past its `timeout` |
| `gw.memory()` counts | its buffers | its buffers, and the model's variables | its textures (four values' memory a value on float texels) | its textures | its buffers, not the staging buffers of reads | its buffers, not its staging memory | its buffers, not its staging memory | what this instance's models hold on the other instance, as of its last answer |
| A limit of its memory (`addResource({ memory })`) | yes, its variables too | yes | yes | yes | yes | yes | yes | that of the resource it stands for, or the offer's (`offerResources({ memory })`), the smaller |
| Models on several resources by `distribution` (`"replicas"`, `"sections"`) | yes | yes | not tested yet | not tested yet | yes | yes | yes | yes |
| `model.plan()`, `model.diagnostics()` | yes | yes | yes | yes | yes | yes | yes | the other instance's, for the batch size it last ran |

1. `isAvailable("wasm")` compiles a small SIMD module: false without WebAssembly SIMD, or under a Content Security Policy without `'wasm-unsafe-eval'`.
2. More than one thread needs `SharedArrayBuffer`: Node.js, Deno and Bun have it, a browser only on a cross-origin isolated page; without it `addResource()` rejects. On a page's main thread a step returns a Promise while workers compute. A job is shared only when its result is float32 or float64 and it has 2^20 multiply-adds or more. An application bundled into one file names the library's file with `workerUrl`.
3. A GPU calculates float32 in float32, where the CPU sums in float64, and rounds a 32-bit integer operand of a float calculation to float32 first; float32's subnormal numbers may be read as zero. Narrow dtypes are rounded as the host rounds them (on `"webgpu"`, but bfloat16's subnormals). The rules are in `tests/cases/conformance/agreement.js`.
4. GLSL ES 1.00 sees no bits of a float: `"webgl"` promises neither NaN nor the infinities through arithmetic, nor -0, and runs `isNaN` and `isFinite` on the host.
5. Tested on the bits in WGSL and GLSL ES 3.00, since both languages may assume that there are none, and in SPIR-V, which keeps them where the device has `SignedZeroInfNanPreserve` (`"vulkan"` asks for it), and so does the PTX `"cuda"` writes of it (IEEE's arithmetic, no `.ftz`): where the reference has NaN the GPU has NaN, where it has an infinity that infinity, and `maximum`, `minimum`, `relu` and `reduceMax` keep -0.
6. The table of dtypes below has each. On `"webgl"` the GPU takes int32 values where the result is exact from float32 numbers (`src/backend/webgl/indices.js`): the indices of `gather`, `indexSelect`, `scatterAdd` and `indexAdd`, `argMax`'s results, `greater` and `equal` against values known to be below 2^24, a cast to bool. No tensor of `"webgl"` holds more than 2^24 elements.
7. One shader, run as a kernel runs, when the resource is added: float32 multiplication, addition and division, whole numbers up to 2^24, elements past 2048, and on `"webgl2"` and `"webgpu"` NaN, the infinities and -0. A device that falls short rejects with `DeviceRefusedError`, and `"auto"` goes on to the next backend. Refused so far: WebKit's WebGL 1 on Linux (it reports float32 and calculates at half precision; on Windows it passes). No WebGPU device has been seen to fail. `"auto"` also goes on where a device cannot be made (a context the browser no longer gives).
8. A model on a `"remote"` resource is given tensors on the host; its variables are on the other instance.
9. JavaScript is generated with `new Function`: under a Content Security Policy that forbids it, groups are not fused, and each op runs by its kernel. `"wasm"` generates WebAssembly for the ops of its own table (not `mod` and `quantize`, nor groups with integers or float64, such as a loss's labels and an optimizer's step count); `exp`, `tanh` and the other functions of `Math` are the engine's, called for each element.
10. A group is split to what one kernel binds: the context's texture units on WebGL (and its outputs to the draw buffers, the rest drawn again), the storage buffers per shader stage on WebGPU, the push constants on Vulkan, and the kernel's one parameter on CUDA (30 buffers); a `concat` of more inputs is drawn in passes on WebGL and copied an input at a time on WebGPU. A scalar constant of a group takes a binding too. Shaders are compiled by the device, so no Content Security Policy stands in the way.
11. `attention` and `attentionGrad` stay one op for float32 (on the CPUs also float64) heads of up to 32 numbers, or up to 64 where steps × positions is at least 2^20 (`fusesWell()` in `src/ops/definitions/composite/attention.js`); elsewhere every backend runs their parts.
12. A step's first batch size keeps shaders made for it alone, which are faster. On `"vulkan"` and `"cuda"` every batch size compiles kernels of its own, as `"webgpu"` did before its shaders took sizes as parameters (WebGPU's general sources write float literals that f64 does not meet). On WebGL, shapes are constants of every program's source: a new batch size compiles its programs (100 to 300 ms each on ANGLE over Direct3D 11 the first time, [webgl.md](webgl.md)); browsers keep compiled programs across contexts, and a small model's `predict()` at a size never seen took 18 to 96 ms once, a last short batch of `fit()` nothing measurable ([the WebGL review](../plans/done/2026-12-15-webgl-review.md), step 7).
13. `compile.fallback` names the resource that runs an op for which a GPU backend has no kernel at all (an op of a plugin with a `"js"` kernel only: every built-in op has a kernel, a decomposition or a place on the host); without it such a step does not compile (`kernel-missing`). A CPU device ignores it. A model on a `"remote"` resource sends only whether it has one, and the other instance then uses its own `"js"` kernels.
14. A product whose result one fused group alone reads does that group's work as it stores its results, which are never written out (`src/core/compiler/epilogues.js`, `src/backend/vulkan/kernels/finished-products.js`): a dense layer's bias and activation, a residual. Of bfloat16 or float16, its group's values of the result's shape bfloat16 or of 32 bits, no variable assigned in place; a product whose sum is split runs apart. `plan()` shows such a unit as `fused(matmul, ...)` with the kernel `<backend>.matmul.finished`.
15. A reduction of a value that a fused group computes reads a copy of the group's work, which its kernel does as it loads, and the value is never written out (`src/core/compiler/prologues.js`, `src/backend/vulkan/kernels/reduction-prologues.js`): a batch normalization's gradient's sums. Where the copy would read more than twice the value's bytes, or a product's result that would be finished, it is not made; a reduction not split at its batch size runs apart. `plan()` shows such a unit as `fused(..., reduceSum)` with the kernel `<backend>.reduceSum.ofFused`.
16. Where the device has a fence of its scope (its target's `deviceFence`, the compiler's `deviceFence()`), a split `reduceSum`, `reduceMean` or `reduceMax` calculated in 32 bits, the reductions through work before them (15) and `variance` (a batch normalization's statistics, of bfloat16 too) take one dispatch, where they took two or three: the workgroups store their partial sums as atomics and count themselves in, and the last of a block of results to count adds them up, in two levels where they are many, in a fixed order, so that the results are the same from run to run (`src/backend/webgpu/shaders/last-workgroup.js`). On `"cuda"`, the variance alone, which saves two dispatches (its target's `onePassSaves`): a launch in its CUDA graph costs about 1 µs, and the sums of one pass took longer on the GPU than their two passes. The products' split sums keep their second pass, which the last workgroup of a tile would read alone.
17. A mean and a variance of one value over the same axes (`reduceMean` and `variance`, or a bfloat16 model's `reduceWidened` of each) are one unit of two results (`src/core/compiler/statistics.js`), whose kernel reads the value once, the variance's moments in one pass with the mean written too (`src/backend/vulkan/kernels/statistics.js`), where groups take a workgroup or more; elsewhere the two run apart.

<!-- generated by npm run features: begin -->

### Dtypes by backend

What a device holds a tensor of each dtype in: as it is, in a wider dtype (each result rounded back to the dtype's values), or not at all: `host` is work that placement leaves to the CPU. The last four rows are dtypes made by name, at the limits of what the GPU backends hold.

| Dtype | `"js"` | `"wasm"` | `"webgl"` | `"webgl2"` | `"webgpu"` | `"webgpu"` with `shader-f16` | `"vulkan"` | `"cuda"` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `float16` | as it is | as it is | in float32 | in float32 | in float32 | as it is | as it is | as it is |
| `float32` | as it is | as it is | as it is | as it is | as it is | as it is | as it is | as it is |
| `float64` | as it is | as it is | host | host | host | host | as it is | as it is |
| `int8` | as it is | as it is | in float32 | in int32 | in int32 | in int32 | as it is | as it is |
| `int16` | as it is | as it is | in float32 | in int32 | in int32 | in int32 | as it is | as it is |
| `int32` | as it is | as it is | host (the GPU gives it as the result of `argMax`) | as it is | as it is | as it is | as it is | as it is |
| `uint8` | as it is | as it is | in float32 | in uint32 | in uint32 | in uint32 | as it is | as it is |
| `uint16` | as it is | as it is | in float32 | in uint32 | in uint32 | in uint32 | as it is | as it is |
| `uint32` | as it is | as it is | host | as it is | as it is | as it is | as it is | as it is |
| `bool` | as it is | as it is | as it is | as it is | as it is | as it is | as it is | as it is |
| `fp4_e2m1` | in float32 | in float32 | in float32 | in float32 | in float32 | in float16 | in float16 | in float16 |
| `fp8_e4m3` | in float32 | in float32 | in float32 | in float32 | in float32 | in float16 | in float16 | in float16 |
| `fp8_e5m2` | in float32 | in float32 | in float32 | in float32 | in float32 | in float16 | in float16 | in float16 |
| `bfloat16` | in float32 | in float32 | in float32 | in float32 | in float32 | in float32 | as it is | as it is |
| `int4` | in float64 | in float64 | in float32 | in int32 | in int32 | in int32 | in int32 | in int32 |
| `uint4` | in float64 | in float64 | in float32 | in int32 | in int32 | in int32 | in int32 | in int32 |
| `int24` | in float64 | in float64 | in float32 | in int32 | in int32 | in int32 | in int32 | in int32 |
| `int30` | in float64 | in float64 | host | in int32 | in int32 | in int32 | in int32 | in int32 |
| `int31` | in float64 | in float64 | host | host | host | host | host | host |
| `float24_e8m15` | in float64 | in float64 | host | host | host | host | in float64 | in float64 |

### Ops by backend

The 125 ops of the registry, in its order; ops that every backend runs alike share a row. ° marks a composite op (65 of them). A cell says:

- `—`: a value of the graph (an input, a constant, a variable read or assigned): no work of its own.
- `shares memory`: the result is its input's memory; nothing runs.
- `from shapes`: known when a step is planned for a batch size; nothing runs.
- `fused`: an element-wise op, run by the backend's generated code, alone or with its element-wise neighbours as one loop or shader: JavaScript on `"js"`; on `"wasm"` WebAssembly for groups of float32 and bool values, JavaScript for other groups and for the ops marked `as JavaScript`; GLSL and WGSL on the GPUs, where each such op is also a kernel of its own (`<backend>.<op>.generated`).
- `kernel`: a kernel of the backend's own for the op, with the names of its variants, the last part of `<backend>.<op>.<name>` as `model.plan()` shows it and `compile.kernels` forces it (without names: `js.<op>.reference` alone). `*` marks a variant with limits (shapes, attributes, texels of four values or four draw buffers on WebGL; on `"wasm"` float32 and float64 in the forms it takes): it runs where it applies and costs least, another kernel of the op otherwise, on `"wasm"` a `"js"` kernel.
- `"js"` kernel: `"wasm"` has no kernel of its own for the op and runs the `"js"` kernels in its memory.
- `parts`: a composite op (°) lowered to its decomposition, whose ops run as their own rows say.
- `host`: no kernel of the GPU backend takes the op: it runs on the CPU with the `"js"` kernels, its values moved there and back.
- `for …, else …` and `… for …`: the result dtypes the op's kernels take, where that is not every dtype the device stores (the table above), and how the op runs for the others. A dtype the device does not store runs on the host whatever the op.

| Op | `"js"` | `"wasm"` | `"webgl"` | `"webgl2"` | `"webgpu"` | `"vulkan"` | `"cuda"` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `input`, `constant`, `read`, `assign` | — | — | — | — | — | — | — |
| `add`, `sub`, `div`, `greater`, `maximum`, `minimum`, `neg`, `abs`, `relu`, `sqrt`, `exp`, `log`, `tanh`, `cast`, `select`, `pow`, `sin`, `cos`, `floor`, `ceil`, `round`, `sign`, `erf`, `log1p`, `expm1`, `equal`, `logicalAnd`, `logicalOr`, `logicalNot` | fused | fused | fused | fused | fused | fused; host for float24_e8m15 | fused; host for float24_e8m15 |
| `mul` | fused | fused | fused; host for int16, uint16 | fused; host for int24, int30 | fused; host for int24, int30 | fused; host for int24, int30, float24_e8m15 | fused; host for int24, int30, float24_e8m15 |
| `stopGradient`, `reshape` | shares memory | shares memory | shares memory | shares memory | shares memory | shares memory | shares memory |
| `mod`, `quantize` | fused | fused, as JavaScript | fused | fused | fused | fused; host for float24_e8m15 | fused; host for float24_e8m15 |
| `isNaN`, `isFinite` | fused | fused | host | fused | fused | fused; host for float24_e8m15 | fused; host for float24_e8m15 |
| `transpose`, `broadcastTo` | kernel | `"js"` kernel | kernel: direct | kernel: direct | kernel: generated | kernel: generated; host for float24_e8m15 | kernel: generated; host for float24_e8m15 |
| `dim` | kernel | `"js"` kernel | from shapes | from shapes | from shapes | from shapes | from shapes |
| `concat`, `slice` | kernel | `"js"` kernel | kernel: direct | kernel: direct | kernel: copy | kernel: copy; host for float24_e8m15 | kernel: copy; host for float24_e8m15 |
| `matmul` | kernel: reference, rows | kernel: simd* | kernel: direct, packed*, blocked*; for the floats, else host | kernel: direct, packed*, blocked*; host for the packed integers | kernel: tiled, split, rows*; host for the packed integers | kernel: tiled, split, rows*, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 | kernel: tiled, split, rows*, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 |
| `reduceSum` | kernel: reference, rows | kernel: simd* | kernel: direct, split; for the floats, else host | kernel: direct, split; host for the packed integers | kernel: generated, split; host for the packed integers | kernel: generated, split; host for int4, uint4, int24, int30, float24_e8m15 | kernel: generated, split; host for int4, uint4, int24, int30, float24_e8m15 |
| `reduceMean`, `reduceMax` | kernel: reference, rows | kernel: simd* | kernel: direct, split | kernel: direct, split | kernel: generated, split | kernel: generated, split; host for float24_e8m15 | kernel: generated, split; host for float24_e8m15 |
| `argMax`, `gather` | kernel | `"js"` kernel | kernel: direct | kernel: direct | kernel: rows | kernel: rows; host for float24_e8m15 | kernel: rows; host for float24_e8m15 |
| `cumulativeSum` | kernel | `"js"` kernel | kernel: direct; for the floats, else host | kernel: direct; host for the packed integers | kernel: rows; host for the packed integers | kernel: rows; host for int4, uint4, int24, int30, float24_e8m15 | kernel: rows; host for int4, uint4, int24, int30, float24_e8m15 |
| `conv2d` | kernel: reference, rows | kernel: simd* | kernel: direct, packed*, blocked*; for the floats, else host | kernel: direct, packed*, blocked*; host for the packed integers | kernel: tiled*, split*, direct; host for the packed integers | kernel: tiled*, split*, direct, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 | kernel: tiled*, split*, direct, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 |
| `conv2dTranspose` | kernel: reference, rows | kernel: simd* | kernel: direct, packed*, blocked*; for the floats, else host | kernel: direct, packed*, blocked*; host for the packed integers | kernel: tiled*, split*, phases*, direct; host for the packed integers | kernel: tiled*, split*, phases*, direct, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 | kernel: tiled*, split*, phases*, direct, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 |
| `conv2dKernelGradient` | kernel: reference, rows | kernel: simd* | kernel: direct, split, packed*, blocked*; for the floats, else host | kernel: direct, split, packed*, blocked*; host for the packed integers | kernel: tiled*, depthwise*, direct; host for the packed integers | kernel: tiled*, depthwise*, direct, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 | kernel: tiled*, depthwise*, direct, bfloat16Matrices*, float16Matrices*; host for int4, uint4, int24, int30, float24_e8m15 |
| `scatterAdd`, `indexAdd` | kernel | `"js"` kernel | kernel: direct; for the floats, else host | kernel: direct; host for the packed integers | kernel: direct, listed; host for the packed integers | kernel: direct, listed; host for int4, uint4, int24, int30, float24_e8m15 | kernel: direct, listed; host for int4, uint4, int24, int30, float24_e8m15 |
| `indexSelect` | kernel | `"js"` kernel | kernel: direct | kernel: direct | kernel: direct | kernel: direct; host for float24_e8m15 | kernel: direct; host for float24_e8m15 |
| `resample` | kernel: reference, rows | `"js"` kernel | kernel: direct; for the floats, else host | kernel: direct; host for the packed integers | kernel: taps; host for the packed integers | kernel: taps; host for int4, uint4, int24, int30, float24_e8m15 | kernel: taps; host for int4, uint4, int24, int30, float24_e8m15 |
| `randomUniform` | kernel | `"js"` kernel | host | kernel: philox | kernel: philox | kernel: philox; host for float24_e8m15 | kernel: philox; host for float24_e8m15 |
| `softmax`°, `logSoftmax`° | kernel: rows; for float32, float64, else parts | `"js"` kernel; for float32, float64, else parts | kernel: rows; for float32, else parts | kernel: rows; for float32, else parts | kernel: rows, shared; for float32, else parts | kernel: rows, shared; for float32, else parts | kernel: rows, shared; for float32, else parts |
| `sigmoid`°, `normalizeWith`° | fused; for the native dtypes, else parts | fused; for the native dtypes, else parts | fused | fused | fused | fused; parts for float24_e8m15 | fused; parts for float24_e8m15 |
| `less`°, `lessEqual`°, `greaterEqual`°, `notEqual`°, `logicalXor`°, `trunc`°, `square`°, `reciprocal`°, `rsqrt`°, `clip`°, `softplus`°, `softsign`°, `elu`°, `selu`°, `hardSigmoid`°, `hardSilu`°, `gelu`°, `geluExact`°, `silu`°, `mish`°, `logSigmoid`°, `flip`°, `roll`°, `tile`°, `repeat`°, `stack`°, `pad`°, `oneHot`°, `reduceMin`°, `argMin`°, `reduceAny`°, `reduceAll`°, `randomNormal`°, `conv3d`°, `conv3dTranspose`°, `conv3dKernelGradient`°, `avgPool`°, `resize`°, `spaceToDepth`°, `depthToSpace`°, `fakeQuantize`°, `dequantize`° | parts | parts | parts | parts | parts | parts | parts |
| `variance`°, `normalize`°, `normalizeGrad`° | kernel: groups; for float32, float64, else parts | kernel: simd*; for float32, float64, else parts | kernel: groups, split; for float32, else parts | kernel: groups, split; for float32, else parts | kernel: groups; for float32, else parts | kernel: groups; for float32, else parts | kernel: groups; for float32, else parts |
| `dense`° | kernel: rows; for float32, float64, else parts | kernel: simd*; for float32, float64, else parts | kernel: direct, packed*, blocked*; for float32, else parts | kernel: direct, packed*, blocked*; for float32, else parts | kernel: tiled, split, rows*; for float32, else parts | kernel: tiled, split, rows*; for float32, else parts | kernel: tiled, split, rows*; for float32, else parts |
| `conv2dBias`° | kernel: rows; for float32, float64, else parts | kernel: simd*; for float32, float64, else parts | kernel: packed*, blocked*, direct; for float32, else parts | kernel: packed*, blocked*, direct; for float32, else parts | kernel: tiled*, direct, split*; for float32, else parts | kernel: tiled*, direct, split*; for float32, else parts | kernel: tiled*, direct, split*; for float32, else parts |
| `matmulTransposed`° | kernel: rows | kernel: simd* | kernel: direct, packed*, blocked*; for the floats, else parts | kernel: direct, packed*, blocked*; parts for the packed integers | kernel: rows*, tiled, split; parts for the packed integers | kernel: rows*, tiled, split, bfloat16Matrices*, float16Matrices*; parts for int4, uint4, int24, int30, float24_e8m15 | kernel: rows*, tiled, split, bfloat16Matrices*, float16Matrices*; parts for int4, uint4, int24, int30, float24_e8m15 |
| `reduceMaxGrad`° | kernel: groups; for float32, float64, else parts | kernel: simd*; for float32, float64, else parts | kernel: groups; for float32, else parts | kernel: groups; for float32, else parts | kernel: groups; for float32, else parts | kernel: groups; for float32, else parts | kernel: groups; for float32, else parts |
| `attention`°, `attentionGrad`° | kernel: heads; for float32, float64, else parts | kernel: heads*; for float32, float64, else parts | parts | kernel: rows; for float32, else parts | kernel: rows; for float32, else parts | kernel: rows, tiles*, bfloat16Matrices, float16Matrices; for float32, else parts | kernel: rows, tiles*, bfloat16Matrices, float16Matrices; for float32, else parts |
| `attentionDropout`°, `attentionDropoutGrad`° | kernel: heads; for float32, float64, else parts | kernel: heads*; for float32, float64, else parts | parts | parts | kernel: rows; for float32, else parts | kernel: rows; for float32, else parts | kernel: rows; for float32, else parts |
| `classValue`° | parts | parts | parts | parts | kernel: rows; for float16, float32, bfloat16, else parts | kernel: rows; for float16, float32, bfloat16, else parts | kernel: rows; for float16, float32, bfloat16, else parts |
| `logSumExp`° | parts | parts | kernel: groups; for float32, else parts | kernel: groups; for float32, else parts | kernel: rows, shared; for float32, else parts | kernel: rows, shared; for float32, else parts | kernel: rows, shared; for float32, else parts |
| `reduceWidened`° | parts | parts | parts | parts | kernel: passes; for float32, else parts | kernel: passes; for float32, else parts | kernel: passes; for float32, else parts |
| `maxPool`°, `maxPoolGrad`° | parts | parts | parts | parts | kernel: windows; for float32, else parts | kernel: windows; for float32, else parts | kernel: windows; for float32, else parts |
| `quantizedMatmul`° | kernel: rows; for float32, float64, else parts | `"js"` kernel; for float32, float64, else parts | parts | parts | kernel: tiled, split, rows*; for float32, else parts | kernel: tiled, split, rows*; for float32, else parts | kernel: tiled, split, rows*; for float32, else parts |
| `dequantizedMatmul`°, `dequantizedDense`° | kernel: rows; for float32, float64, else parts | kernel: simd*; for float32, float64, else parts | parts | parts | kernel: tiled, split, rows*; for float32, else parts | kernel: tiled, split, rows*; for float32, else parts | kernel: tiled, split, rows*; for float32, else parts |

### What a backend runs another way

Composite ops that another backend has a kernel for and this one runs as their parts, and ops that none of its kernels takes, which run on the host (the labels of the website's Ops pages):

- `"js"`: as its parts: `classValue`, `logSumExp`, `reduceWidened`, `maxPool`, `maxPoolGrad`
- `"wasm"`: as its parts: `classValue`, `logSumExp`, `reduceWidened`, `maxPool`, `maxPoolGrad`; on the `"js"` kernel where `"js"` has a faster one than its reference: `resample`, `softmax`, `logSoftmax`, `quantizedMatmul`
- `"webgl"`: as its parts: `attention`, `attentionGrad`, `attentionDropout`, `attentionDropoutGrad`, `classValue`, `reduceWidened`, `maxPool`, `maxPoolGrad`, `quantizedMatmul`, `dequantizedMatmul`, `dequantizedDense`; on the host: `isNaN`, `isFinite`, `randomUniform`
- `"webgl2"`: as its parts: `attentionDropout`, `attentionDropoutGrad`, `classValue`, `reduceWidened`, `maxPool`, `maxPoolGrad`, `quantizedMatmul`, `dequantizedMatmul`, `dequantizedDense`
- `"webgpu"`: nothing
- `"vulkan"`: nothing
- `"cuda"`: nothing

<!-- generated by npm run features: end -->

A cell is about the dtype of an op's result. Its inputs count too, which the tables do not show: a composite op is kept as one op only where its inputs have the dtypes and shapes its kernels take (by default all of the result's dtype; `kernelInputs` of the op: `attention`'s head sizes, `quantizedMatmul`'s codes), and an op runs on a GPU only if the device stores every value of it. On a GPU, small work whose inputs are on the host already stays there too (results of up to 16 elements without a batch dimension: the step counter, Adam's bias correction), and so does float64, which the built-in metrics and optimizers use for their totals and scalars. `model.plan()` shows where each op of a model runs and with which kernel, and `model.diagnostics()` what runs on the host and why.

### Layers, losses, metrics and optimizers

They are made of ops, so they run on every backend, as their ops do. The website lists each with a label where a backend runs it another way: [layers](../website/pages/docs/layers/) (by family), [losses](../website/pages/docs/losses.html), [metrics](../website/pages/docs/metrics.html), [optimizers](../website/pages/docs/optimizers.html), and the ops themselves in [ops](../website/pages/docs/ops/). From the ops above:

- On `"webgl"`: `Dropout`, `SpatialDropout1D` to `3D`, `GaussianNoise`, `GaussianDropout`, `AlphaDropout` and the attention layers' `dropout` draw their random numbers on the host; `MultiHeadAttention`, `GroupQueryAttention` and `Attention` (with dot-product scores) run attention as its parts; `Embedding` casts float tokens to int32 on the host (integer tokens stay on the GPU); `SparseCategoricalAccuracy` and `SparseTopKCategoricalAccuracy` with `ignoreClass`, `Precision`, `Recall`, `F1`, `MeanIoU` and `AUC` count on the host (int32).
- On `"webgl2"`: the same three attention layers with `dropout` run attention as its parts while training.
- On every GPU backend: `PSNR` calculates in float64, on the host; the totals of every metric and the optimizers' scalars (the step count, the learning rate, `Nadam`'s product of momenta) are float64 too, a few numbers a step.

## What is missing

Only what the code and the documents show; nothing here is a plan.

### `"js"`

- Fused groups need `new Function` (note 9), and threads `SharedArrayBuffer` (note 2).
- Kernels faster than the reference exist for the products, the convolutions, the reductions, `resample`, softmax, normalization, max pooling's gradient and attention (the table above has their names and dtypes); every other op runs the reference kernel.
- A worker thread killed in the middle of a chunk while the calling thread blocks is waited for without end, which stays so: nothing a blocked thread can read tells it ([cpu-backends.md](cpu-backends.md)). Where the job is waited for asynchronously (a page's main thread), the job fails.
- Not done, by [the core plan](../plans/2026-11-27-core-architecture.md): fused reductions (a group that ends in `reduceSum`), integer kernels for quantized models, a public conformance check and public thread jobs for the kernels of plugins, a compile cache kept between runs. These hold for every backend.
- Tested in Node.js, and in Chromium, Firefox and WebKit (on a cross-origin isolated page, on three threads). Bun and Deno run only the platform example: by hand (Bun 1.4.5, Deno 2.9.9, 2026-12-18), since CI, which would run it, does not run (GitHub Actions are not available to the owner); macOS, Android and iOS are not tested.

### `"wasm"`

- Its own kernels take float32 and float64 only, and of those: the products (every form of `matmulTransposed`, its transposes read in place), the convolutions of one group (a grouped or depthwise one runs the `"js"` kernel: "a SIMD kernel for it is open", [cpu-backends.md](cpu-backends.md)), attention, normalization in the layouts of the layers, and the reductions with channels last. Everything else runs the `"js"` kernels, among them the four ops for which `"js"` has a faster kernel and `"wasm"` none (the list above: `resample`, `softmax`, `logSoftmax`, `quantizedMatmul`).
- Generated WebAssembly takes groups of float32 and bool values only (note 9); attention's softmax and dropout are JavaScript.
- Not available without WebAssembly SIMD or under a Content Security Policy without `'wasm-unsafe-eval'` (`"auto"` then takes `"js"`).
- Memory: a device's values go beyond the 4 GiB of one WebAssembly memory, in several memories ([cpu-backends.md](cpu-backends.md), "Beyond 4 GiB"), and a value larger than a memory (4,032 MiB: a memory's last 64th is kept for operands copied in) has a buffer of its own outside them. A kernel in WebAssembly whose operands are in several memories has the smaller part of them copied for its call (all of them where no memory of theirs has room for the others: on one thread, where a memory does not grow while a step runs, in the first step that needs the room). A kernel in WebAssembly one of whose operands is outside the memories, or whose operands are more than 4 GiB together, **runs the `"js"` kernel of its op for that call** (the same results; about half as fast), and so does a fused group (generated JavaScript): there is no kernel in WebAssembly that computes in pieces, and none on 64-bit memory. What is refused: a value of 2^31 elements or more outside the memories (8 GiB of float32: the `OutOfMemoryError` says `at most 2147483647 elements`; the `"js"` kernels keep some indices in 32 bits, and `"js"` itself does not check), and what the engine does not give as one buffer (measured: 12 GiB in Chromium and Edge 159, 16 GiB in Firefox 162 and WebKit 27.2; no limit found in Node 26 below the machine's memory). 64-bit memory and the multi-memory proposal (no copies) are not used. Tested in Node.js and, with memories made small, in Chromium, Firefox and WebKit (`tests/browser/pages/memories.js`); with memories of a real 4 GiB (5 GiB of weights in two memories, and one weight of 4.4 GiB) by hand in Node.js and in each of those engines (`tests/bench/memory/wasm-value.mjs`, `tests/bench/browser/browser-wasm-memory.mjs`).
- Tested as `"js"` is: the whole suite runs on it (`npm run test:wasm`), and the browsers' pages train on it. The same platforms are open.

### `"webgl2"`

- No kernel for `attentionDropout`, `attentionDropoutGrad` and `quantizedMatmul`: they run as their parts, which at the benchmarks' shapes is as fast ([the WebGL review](../plans/done/2026-12-15-webgl-review.md), step 6).
- No tensor larger than a texture (16,384² values on most GPUs; GPT-2 small's scores at a batch of 16 are 823 M): refused by name with `OutOfMemoryError`, before anything is allocated.
- `scatterAdd`, `indexAdd` and `cumulativeSum` draw each result element's whole loop, and some kernels draw long single draws (GPT-2 small's `attentionGrad`: 0.51 s on an RTX 3090): a GPU many times slower can pass the 2 s after which Windows resets it, and the context is lost. WebGPU's listed `scatterAdd` and `indexAdd` are not ported (step 5 of the review).
- Host only: float64, packed integers of more than 30 bits, packed floats that float32 does not hold, codebooks of more than 256 levels; long sums of packed (saturating) integers (the products, `reduceSum`, `cumulativeSum`, the convolutions, `scatterAdd`, `indexAdd`, `resample`) and products of packed integers of more than 15 bits. No 16-bit storage: every value takes a 32-bit texel.
- A new batch size compiles its programs (note 12); no assignment in place; `"auto"` passes over it on a software renderer.
- Browsers only. The application's WebGL state is left changed, and a WebGL error the application leaves pending fails the resource's next step.
- Tested in Edge, Firefox and WebKit on an NVIDIA RTX 3090 under Windows (headless browsers draw on the GPU there, through ANGLE on Direct3D 11), in Edge on an AMD GPU and on SwiftShader, and on Linux and in CI drawn in software. ResNet-50 and GPT-2 small train on it ([the review](../plans/done/2026-12-15-webgl-review.md), step 3). In WSL2 headless browsers draw in software, and the NVIDIA GPU is reached only by a headed Chromium through ANGLE on OpenGL over Mesa's d3d12 driver, which the tests do not use. macOS, Android, iOS and Intel GPUs are not tested.

### `"webgl"`

Everything of `"webgl2"`, and:

- No kernel for `attention` and `attentionGrad` either (their kernels need texels of four values and a general kernel): attention runs as its parts.
- On the host: `randomUniform` (and so `randomNormal`, dropout and noise), `isNaN`, `isFinite`; uint32; int32 but as indices (note 6); packed integers of more than 24 bits; long sums of integers and bools, and products of 16-bit integers.
- NaN, the infinities and -0 are not promised (note 4). No tensor of more than 2^24 elements. No `fromBuffer()` and `toBuffer()`.
- On float texels a value takes an RGBA float texel, four times the memory. On byte texels (WebGL 1 that cannot render to float textures) the packed and blocked kernels of the products and convolutions do not apply, and every read and write of a value decodes and encodes its four bytes; that configuration is tested only by forcing it (`"options": { "texels": "bytes" }`), not on a device that needs it. Without `WEBGL_draw_buffers` a draw writes one texture, and the blocked kernels do not apply.
- WebKit's WebGL 1 on Linux is refused by the probe (note 7); on Windows (Playwright's WebKit 27.2) it passes and runs every case.
- At a batch where a tensor passes 2^24 values it is refused by name: ResNet-50 at 224 × 224 trains at a batch of 8 and is refused at 10; GPT-2 small not at all (its table of tokens is 38.6 M values).

### `"webgpu"`

- Every op has a kernel; nothing runs as its parts or on the host for want of one.
- Host only: float64, packed integers of more than 30 bits, wider packed floats, codebooks of more than 256 levels; long sums of packed integers and products of packed integers of more than 15 bits, as on `"webgl2"`.
- `shader-f16` gives 16-bit storage of float16, FP8 and FP4; arithmetic is in f32 all the same ("arithmetic in float16" stays under "Next" in the core plan's milestone 3).
- Results are not bit for bit the CPU's (note 3); bfloat16's subnormal numbers may become 0.
- `softmax` of many long rows along an inner axis keeps the kernel of an invocation per row. A kernel of an invocation per row of neighbouring elements walks many long rows in bands of 16,384, each a shader of its own (up to 16 a kernel; [webgpu.md](webgpu.md), "Rows walked at once").
- Tested in Node.js on Windows (Direct3D 12, NVIDIA and AMD GPUs) and on Linux on Mesa's lavapipe (Vulkan on the CPU), in Chromium (a GPU, SwiftShader) and in Firefox on Linux (behind `dom.webgpu.enabled`, on lavapipe). Not tested: a GPU through Vulkan on Linux, macOS and Metal, Safari (Playwright's WebKit on Linux has no WebGPU), Firefox on Windows (headless, it gives no adapter), Android, iOS, and Deno's WebGPU.

### `"vulkan"`

- Every op has a kernel, in every dtype it can hold, float64 included; nothing runs as its parts or on the host for want of one. A device opened without an optional feature (`options.features`) holds what needs it as `"webgpu"` does, and float64 on the host.
- Only where the runtime has an FFI: Node.js 26.9 or later (`node:ffi`, for which Node prints an `ExperimentalWarning`), Deno with `--allow-ffi` (without it, `"auto"` passes over the backend, asking Deno without a prompt) and Bun; on Windows and Linux. Bun's calls through its FFI are wrapped, and MNIST's step took 25% longer there than in Node; Deno's as long as Node's.
- `"auto"` takes it only on NVIDIA's GPUs, the only ones it was measured on; AMD's and Intel's are not tested.
- Each batch size compiles its kernels (note 12), and no pipeline cache is kept on disk: the first step of a large network compiles for seconds (2.7 s for ResNet-50, 6 s for GPT-2 small), as on `"webgpu"`.
- Matrix units (cooperative matrices, where the device has `VK_KHR_cooperative_matrix`, and for bfloat16 `VK_KHR_shader_bfloat16`) only for `matmul`, `matmulTransposed`, `conv2d`, `conv2dTranspose`, `conv2dKernelGradient` (channels in multiples of 8), `attention` and `attentionGrad` of bfloat16 or float16 values, which a model of `precision: "bfloat16"` or `"float16"` gives its products, convolutions and attention (since 2026-12-16; `kernels/matrix-product.js`, 98% of `torch.matmul`'s speed at 4,096³; `kernels/attention-matrices.js`, 1.6 times PyTorch's time): not yet for `dense` ([the plan](../plans/2026-12-16-faster-than-pytorch.md), step 5). float32 models keep float32 arithmetic. Subgroup operations (a subgroup's shuffles and barrier) only in the kernels on the matrix units and in float32 attention by tiles (`kernels/attention-tiles.js`, `attention-grad-tiles.js`). On the same GPU, in bfloat16 ResNet-50's and GPT-2 small's training steps take about PyTorch's time on CUDA (2026-12-17); in float32 ResNet-50's about PyTorch's (cuBLAS, cuDNN) and GPT-2 small's about 1.6 times it ([the latest](../../tests/bench/README.md), 2026-12-20).
- No `fromPixels()` on the GPU (images are read on the host), no `fromBuffer()` or `toBuffer()`, no application's own device; a model on several of its resources is tested on one GPU only (in sections over three, and replicas and sections with the CPU: the distribution cases).
- Results are not bit for bit the CPU's (note 3); float32 and float64 subnormal numbers may become 0 on NVIDIA's GPUs, whose drivers keep them only for 16 bits.
- A model larger than the GPU's memory is refused with `OutOfMemoryError` at the first weight that does not fit, once those before it are drawn and sent (28 GiB of weights on the RTX 3090: after 29 s); the resource goes on.
- On Windows, NVIDIA's driver (621.01) slows GPT-2 small's long kernels 8 to 25 times for seconds at a time, from about 15 to 40 s into a run, in float32 and bfloat16 alike, the GPU's memory busy meanwhile ([the hardening plan](../plans/done/2026-12-18-hardening-the-backends.md), step 6 and open question 7); `"cuda"` runs the same kernels steadily, and `"auto"` takes it on NVIDIA's GPUs.
- Tested in Node.js 26.13 on Windows on an NVIDIA RTX 3090 (driver 621.01), and on Linux on Mesa's lavapipe (25.0, in WSL; on CI too), which holds no buffer past 2 GiB; a lost device through Vulkan wrapped ([vulkan.md](vulkan.md)). Not tested: AMD and Intel GPUs, a GPU under Linux, a real lost device (it resets the GPU).

### `"remote"`

- It runs nothing here: no kernels of plugins, no tensors on it (note 8), no choice of GPU; `gw.precision.suggest()` cannot measure a plan's peak memory there.
- An op of the user's own or of a plugin must be defined in the other instance before it offers its resources, or the model is refused, with the ops named.
- A request has no time limit unless the resource was added with a `timeout`: past it, the resource is lost. The other instance computes and allocates whatever it is asked for, within the `memory` its resource was added with and the `memory` of its offer.
- `listResources()` gives its `link` once measured (bytes per second and latency), from the times every answer carries (protocol 3). A channel with a `partSize` sends longer messages in parts, for transports that limit a message's size; they follow each other in order, so a small message still waits behind a large one.
- Tested between instances on one machine (a loopback channel, a test link of a set bandwidth and latency, a worker thread, a Web Worker, a child process over IPC, TCP); a WebSocket between two machines is not tested.

### `"cuda"`

- Every op has a kernel, `"vulkan"`'s written as PTX, in every dtype, float64 included; nothing runs as its parts or on the host for want of one.
- Only where the runtime has an FFI: Node.js 26.9 or later, Deno with `--allow-ffi` and Bun (Bun's calls through its FFI are wrapped, and MNIST's step took 22% longer there than in Node; Deno's as long as Node's); with NVIDIA's driver of CUDA 13 (R580 or later): a driver of CUDA 12 is refused until its profile is built, and older ones; on GPUs from Maxwell (5.0) on, Kepler refused by name.
- On Linux tested in WSL, on Windows' driver; a native Linux with NVIDIA's Linux driver is not tested. A prediction that reads a large result is slower there (GPT-2 small's 823 MB of scores: 337 ms, 238 on Windows).
- Each batch size compiles its kernels (note 12), and the driver compiles each kernel's PTX, more slowly than Vulkan's its SPIR-V: the first step of ResNet-50 takes 7.3 s (4.6 on `"vulkan"`), of GPT-2 small 6.9 s; the driver keeps compiled kernels on disk, so a second run compiles less.
- Tensor cores (from compute capability 8.0) only for `matmul`, `matmulTransposed`, the convolutions, `attention` and `attentionGrad` of bfloat16 or float16 values, as on `"vulkan"` (since 2026-12-16: `"vulkan"`'s kernel, its cooperative matrices written as `mma.sync`), 86% of `torch.matmul`'s speed at 4,096³; no `cp.async` or tuning by measurement. Large networks in bfloat16 take about PyTorch's step on CUDA on the same GPU (2026-12-17), in float32 1.05 (ResNet-50) to 1.6 (GPT-2 small) times it (cuBLAS, cuDNN; 2026-12-16). Of the benchmarks, the convolutional ones train 6 to 16% slower than on `"webgpu"`, and 11 to 24% slower than at the release (2026-12-16), since the speed work of 2026-12-17 ([tests/bench/README.md](../../tests/bench/README.md), 2026-12-20).
- No `fromPixels()` on the GPU (images are read on the host), no `fromBuffer()` or `toBuffer()`, no application's own context; a model on several of its resources is tested on one GPU only, as on `"vulkan"`.
- Results are not bit for bit the CPU's (note 3); subnormal numbers are kept in every width.
- A long kernel is not split: one past the 2 s after which Windows' watchdog stops it loses the device, and no case makes one. The longest of the large networks' training steps on the RTX 3090 take 42 to 46 ms (GPT-2 small's output layer, batch 8 in float32), so a GPU some 45 times slower would reach it ([the hardening plan](../plans/done/2026-12-18-hardening-the-backends.md), step 5).
- A kernel's fault (`CUDA_ERROR_ILLEGAL_ADDRESS`, or another result that leaves a context unusable) ends CUDA for the process, as CUDA has it: every `"cuda"` resource is lost with it, a new one is refused with the reason until the process restarts, and `"auto"` passes over the backend; a reset of the primary context does not help ([cuda.md](cuda.md)).
- On Windows, NVIDIA's driver lets `"cuda"` allocate past the GPU's memory, from the host's (its CUDA Sysmem Fallback Policy, on by default): a model larger than the GPU's memory runs, slowly (28 GiB of weights on the 24 GiB RTX 3090: a prediction in 0.55 to 0.87 s), where `"vulkan"` refuses it.
- Tested in Node.js 26.13 on Windows 11 and in WSL (Ubuntu) on an NVIDIA RTX 3090 (driver 621.01, CUDA 13.5), and each refusal through a stand-in of the driver ([the plan](../plans/2026-12-15-cuda-backend.md), step 5). Not tested: a native Linux, other GPUs, a driver of CUDA 12, Windows' TCC and MCDM modes, several GPUs.

### The GPU backends beside PyTorch

[The model zoo](../plans/done/2026-12-20-model-zoo.md) timed real networks on `"webgpu"`, `"vulkan"` and `"cuda"`, which share their kernels, beside PyTorch's own implementations on the same GPU (`tests/bench/zoo/`). In bfloat16 most train at PyTorch's pace or faster; where they are slower, one kind of work is most of it:

- The depthwise convolutions' kernel gradient (`conv2dKernelGradient.direct`) runs an invocation per weight, each summing over the whole batch and image: 78% of ConvNeXt-Tiny's float32 step on `"cuda"` (4.4 to 8 times PyTorch's time), most of MobileNetV3-Small's and EfficientNet-B0's (3 to 3.6 times).
- The sums by index (`indexAdd.listed`, a scatter-add): 89% of a graph convolutional network's step (graph networks take 5 to 8 times PyTorch's time).
- Recurrent layers are unrolled, each step small dispatches: an LSTM or GRU of 200 steps takes 5 to 14 times cuDNN's time, which runs a layer as one kernel.
- float32 convolutions of few channels on large images run at about 8 TFLOPS: a U-Net and DDPM's U-Net train in about twice PyTorch's float32 time (at PyTorch's pace in bfloat16).

The zoo also found that float32 and bfloat16 runs may part from float64 on one backend and not another where a value lies within rounding of a decision (a ReLU's, a max pool's): a near-tie, not a kernel's error; it compares on batches without one.

### The backends not planned

`"rocm"`, `"oneapi"`, `"directx"` and `"metal"` are not planned ([decision 15](../plans/2026-11-27-desktop-gpu-acceleration.md#decisions)).

## How this document is kept

`npm run features` (`src/features/index.js`) writes what stands between the two `generated by npm run features` comments, and `npm run features -- --check` exits with 1 if it is stale. It imports the backends, which registers their kernels (no device is opened, so it runs in Node.js without a GPU), and reads:

- **Dtypes by backend**: for each built-in dtype and four made by name, what a device holds it in: the host's array on the CPUs (`hostDType()`), and on a GPU `canStore()` and `storageDType()` of the device's class, called on the `target` such a device has (WebGL 1 with float texels, WebGL 2, WebGPU without and with `shader-f16`).
- **Ops by backend**: for every op of the op registry and each backend, its kernels in the kernel registry, which of them have limits (`supports`), and for each dtype the device stores whether a kernel without limits takes it (`kernelUsable()`, as the compiler asks when it keeps a composite op, places an instruction and checks a step's coverage); whether the backend's generator has code for an element-wise op (`canEmit()`), and on `"wasm"` whether that is WebAssembly (the `OPS` of `elementwise-text.js`).
- **What a backend runs another way**: from that, the composite ops a backend lowers though another has a kernel, and the ops none of its kernels takes: `gaps()`, which the labels of the website's Ops pages agree with.

It cannot see, and so this document says by hand: everything in [Capabilities by backend](#capabilities-by-backend) and [What is missing](#what-is-missing); what a kernel's limits are (the `*` of a variant: its `supports()` is a function of a node and a device); what depends on a node's inputs, attributes and shapes (`kernelInputs`, int32 as indices on `"webgl"`, small work on the host); the `"webgl"` configuration with byte texels (the same kernels, fewer of the variants with limits); and which layers emit which ops. When a capability changes, change its row and its entry under "What is missing" with it.
