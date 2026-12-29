# Plan: Convolutions finished by the work after them

**Status:** in progress (2026-12-29): steps 1 and 2 done, [what was found](#what-was-found-2026-12-29) below: MobileNet-V3-small's and EfficientNet-B0's predictions 15 to 26% faster by the clock on `"webgpu"`, `"vulkan"` and `"cuda"`, their training steps 0 to 7%. The owner chose this plan on 2026-12-29, after [gradients in a Computation](done/2026-12-29-gradients-in-computations.md), as the next piece of development, and to carry it through. The [decisions](#decisions-proposed) are proposed, and stand until the owner changes them. It takes up [open question 3](done/2026-12-26-desktop-gaps-left.md#open-questions) of the desktop gaps: EfficientNet's and MobileNet's element-wise work, fused into the convolutions' stores.
**Date:** 2026-12-29
**Related:** [the desktop gaps left](done/2026-12-26-desktop-gaps-left.md) (open question 3); [closing the gap](done/2026-12-17-closing-the-gap.md) (step 3: products finished by the work after them, `core/compiler/epilogues.js` and `backend/vulkan/kernels/finished-products.js`); [WebGPU speed](done/2026-12-22-webgpu-speed.md) (step 5: why `"webgpu"` has no prologues).

## Goal

A convolution whose result only one fused group of element-wise work reads runs as one kernel: the kernel does the group's work as it stores its results. The result is never written to memory and read back, and the group's dispatch is gone. This applies on `"webgpu"`, `"vulkan"` and `"cuda"`. The work it takes in:

- in a prediction, a batch normalization (an affine map per channel) and the activation after it, and a residual added;
- in a training step, the activation's gradient after the gradient into an image.

MobileNet-V3-small and EfficientNet-B0 are the networks people run in browsers. Their predictions spend about 40% of their GPU time in element-wise kernels, and most of that reads a convolution's result once ([below](#what-was-found-2026-12-29)).

**Done when:**

- On `"webgpu"`, `"vulkan"` and `"cuda"`, a convolution of float32 (`conv2d`, `conv2dBias`, `conv2dTranspose`) whose result only one fused group of its shape reads runs finished by that group: on its tiled, depthwise and direct kernels. `plan()` shows the unit as `fused(conv2d, ...)` with the kernel `<backend>.conv2d.finished`.
- On `"vulkan"` and `"cuda"`, the same holds for convolutions of bfloat16 and float16 on the matrix units.
- Finished convolutions agree with the interpreter within float32's precision (the GPU's rule), in GPU cases run on every backend, in Node and in a browser. A plan finishes what the rules allow and runs the rest apart.
- MobileNet-V3-small's and EfficientNet-B0's predictions take less GPU time and less time by the clock on each of the three backends, measured before and after in the same conditions. Their training steps are not slower.

## What exists

- **The compiler's side** (`core/compiler/epilogues.js`, `finishProducts()`) works for any op. After fusion, an instruction whose result one fused unit alone reads (no fetch, no assignment) becomes one unit with it, where the generator's `canFinish(product, unit, program, device)` allows it: `{ fused: true, product, members, inputs, outputs, scopes, group }`. At each batch size, the generator's `finishes()` says whether its kernel takes the shapes; where it does not, the plan runs the product and the group apart (`unitsAt()` in `core/runtime/executable/units.js`).
- **Only `"vulkan"` and `"cuda"` finish anything**: `matmul` and `matmulTransposed` of bfloat16 and float16 on the matrix units (`finished-products.js`). Their template (`matrix-template.js`) takes a `finish(shader)` that gives bindings and the helpers its store calls. The matrix units' convolutions (`conv-matrices.js`) are passes of the same template, which nothing finishes yet.
- **`"webgpu"`'s generator has no `canFinish`.** It joins a value's statistics into one kernel and reads slices through views, nothing more.
- **The convolution kernels** are shared by the three backends (`backend/webgpu/shaders/`), built for `"vulkan"` through its target, and written as PTX for `"cuda"`:
    - the tiled one (`conv-tiled.js` on the products' template, `products.js` and `tiled.js`) stores each result through lines it is given (`store`, element `(m, n)` at `m * N + n`);
    - the depthwise one (`depthwise-conv.js`) stores a run of up to 8 positions of one channel;
    - the direct ones (`conv.js`) store an element an invocation;
    - the split one (`split-product.js`) sums chunks in a first pass and stores in a second.
    
    Each store goes through one helper, `stored()` of `stored.js`, which rounds the sum and, for `conv2dBias`, adds the bias and applies the activation.
- **The element-wise emitters** of `"webgpu"` (`webgpu/wgsl/elementwise.js`) and of `"vulkan"` (`vulkan/kernels/elementwise.js`, whose `memberLines()` the matrix units' finish calls) make a group's members from its operands, a value at a time.

## What was found (2026-12-29)

Step 1, on the RTX 3090, float32, the zoo's ports (`tests/bench/zoo/zoo-beside.mjs`, kernel by kernel, each dispatch timed on its own; a scratch script read the fused programs).

**Where a prediction's GPU time goes**, in milliseconds and dispatches (`"webgpu"` | `"vulkan"`):

| Kernel | MobileNet-V3-small, batch 128 | EfficientNet-B0, batch 64 |
|---|---|---|
| generated (element-wise) | 2.48 \| 2.13 (84) | 6.11 \| 5.57 (145) |
| `conv2d.tiled` | 2.01 \| 1.97 (21) | 4.17 \| 3.92 (28) |
| `conv2d.depthwise` | 0.98 \| 0.95 (11) | 2.44 \| 2.41 (16) |
| `reduceMean.generated` | 0.25 \| 0.25 (10) | 1.29 \| 1.47 (17) |
| `conv2d.split` (two passes) | 0.16 \| 0.13 (4) | 0.50 \| 0.52 (10) |
| `conv2dBias.tiled` | 0.11 \| 0.10 (16) | 0.25 \| 0.24 (28) |
| everything | 6.05 \| 5.60 (154) | 14.81 \| 14.19 (254) |
| by the clock | 7.12 \| 5.95 | 16.32 \| 14.45 |

**Who reads each convolution's result.** In a prediction, every convolution of both networks is read by one fused group of its own shape, and by nothing else:

- MobileNet-V3-small: 21 on the tiled kernel (485 MiB of results), 11 depthwise (201 MiB), 9 `conv2dBias` of the squeeze-and-excitation (1 MiB), and 2 split ones (5 MiB). The other 9 `conv2dBias` feed the second convolution of their squeeze-and-excitation, which is no group.
- EfficientNet-B0: 28 tiled (1,069 MiB), 16 depthwise (563 MiB), 32 `conv2dBias` (2 MiB, 4 of them split), and 5 split ones (13 MiB).

Finishing them saves writing each result and reading it back: about 1.34 GiB of memory traffic in MobileNet's prediction and 3.2 GiB in EfficientNet's, which at the card's 936 GB/s is at most 1.5 ms of 6.0 and 3.7 ms of 14.8. It also saves 41 and 72 dispatches. The groups' kernels took much of that time. The remaining element-wise work is the squeeze-and-excitation's: a global mean, the per-channel scale multiplied in, and the activation of its first convolution.

**In a training step**, the forward convolutions cannot be finished. Each result is read by five units: the batch normalization's statistics, its normalization, `dim`, and two groups of the backward pass. What can be finished is the gradient into an image, whose result one group alone reads:

- MobileNet-V3-small: 4 strided depthwise ones on the direct kernel (273 MiB), 7 depthwise (132 MiB), 13 tiled (83 MiB), 4 split (5 MiB);
- EfficientNet-B0: 7 direct (482 MiB), 12 depthwise (443 MiB), 15 tiled (44 MiB), 7 split (7 MiB).

That is about 1 GiB and 1.9 GiB of traffic saved, at most 1.1 ms of MobileNet's 26.0 ms step on `"vulkan"` (4%) and 2.1 of EfficientNet's 63.4 (3%). The kernels' gradients are also read by one group each (41 and 65), but those groups are the optimizer's update, which writes variables, and their values are small.

On `"webgpu"` the training step's dispatches timed one at a time add up to more than its clock time (52.4 ms against 35.4 for MobileNet), since a pass per dispatch changes how they run. Only the prediction's numbers on `"webgpu"` are used as they are.

**Step 2** made the float32 convolutions finished on the three backends, as designed. Three things were found on the way:

- **A value a channel is loaded at the channel.** The finish first loaded a batch normalization's values at `at % channels`: a remainder and an address for each of a block's 64 values. It now takes the channel that the kernel has at hand (`c`), which neighbouring values share.
- **`"cuda"`'s registers.** On `"cuda"` the finished tiled kernels first took 2.17 times as long as the convolution and its group apart, some 5 times, where on `"vulkan"` they took less. `ptxas` spilled 996 bytes a thread at the 128 registers that `.minnctapersm 2` leaves an invocation. The writer of PTX had made the finish's ifs instructions under predicates, and a register set only under a predicate is kept alive from the kernel's start, through the product's loop (zeroing those registers at the start took the spill to 72 bytes). The writer now sets such a register whole by its first setter, unguarded, where no side reads it before (`firstSetters()` of `speculate.js`), and looks at an if's and its else's sides together: MobileNet's hardswish, whose min and max are chains of ifs and elses, spilled 872 bytes before that. EfficientNet-B0's 44 finished tiled convolutions took 11.64 ms of GPU and take 7.61, and none of MobileNet's finished kernels spills.
- **Compile time.** One of MobileNet's kernels, finished by its hardswish, took 625 ms to write as PTX: the writer's if-conversion counted every block's predecessors again for each of its 2,743 changes over 2,792 blocks, and each variable had a pass of its own over the function. Both now keep what they work out, and the PTX is the same byte for byte over the 3,427 kernels of seven zoo networks' training steps and predictions, written in 3.2 s where they took 8.7.

Timed by the clock in one process, finished and apart in turns, the least of three rounds (`fit()`'s step; the GPU mostly at P2 and P3 for the steps, so these are slower than step 1's GPU time, and are compared only with each other):

| Network, backend | Prediction, apart → finished | Training step |
|---|---|---|
| MobileNet-V3-small (batch 128), `"webgpu"` | 7.01 → 5.23 ms (−25%) | 35.25 → 35.24 ms |
| `"vulkan"` | 6.10 → 4.91 ms (−20%) | 54.53 → 51.57 ms |
| `"cuda"` | 6.12 → 5.18 ms (−15%) | 57.67 → 53.77 ms |
| EfficientNet-B0 (batch 64), `"webgpu"` | 16.44 → 12.18 ms (−26%) | 69.15 → 66.42 ms |
| `"vulkan"` | 14.54 → 11.20 ms (−23%) | 65.70 → 61.57 ms |
| `"cuda"` | 15.11 → 11.58 ms (−23%) | 70.06 → 64.84 ms |

A prediction's GPU time, kernel by kernel (`zoo-beside.mjs --predict`; on `"cuda"` its kernels timed by the device): MobileNet's took 6.05 ms on `"webgpu"`, 5.60 on `"vulkan"` and 6.79 on `"cuda"`, and takes 4.48, 4.20 and 5.10; EfficientNet's 14.81, 14.19 and 16.05, now 10.85, 10.85 and 12.01. A prediction is 41 and 72 dispatches fewer (113 and 182).

A training step finishes the same convolutions on every backend: MobileNet's 24 gradients into images, and EfficientNet's 34 with 16 of its squeeze-and-excitation's `conv2dBias`, whose result one group alone reads in a step too. On `"webgpu"` the step has as many units fewer (794 to 770, 1,276 to 1,226). On `"vulkan"` and `"cuda"` it has more fewer (802 to 750, 1,214 to 1,123). There, 19 and 25 of the batch normalizations' gradient sums had worked the group before them out as they loaded (`reduceSum.ofFused`); they now read the finished group's result, since `prologues.js` makes no copy of a group that the device finishes (its result is written out anyway). Without those copies, more sibling groups merge: MobileNet's 38 divisions, in pairs.

The first prediction, which compiles every kernel, took longer finished. Each backend compiles in its own way:

| First prediction | `"webgpu"` | `"vulkan"` | `"cuda"`, the driver's cache warm | `"cuda"`, no cache |
|---|---|---|---|---|
| MobileNet-V3-small, apart | 0.91 s (102 sources) | 0.31 s | 0.45 s | 1.90 s |
| finished | 1.20 s (74 sources) | 0.30 s | 0.56 s | 2.81 s |
| EfficientNet-B0, apart | 1.16 s (124 sources) | 0.51 s | 0.65 s | 2.32 s |
| finished | 1.37 s (90 sources) | 0.50 s | 0.76 s | 3.40 s |

- `"webgpu"` compiles fewer sources but larger ones. Dawn in Node keeps nothing between runs.
- NVIDIA's Vulkan driver keeps compiled pipelines on disk. EfficientNet's finished kernels took 1.09 s on the first run that met them, and the cache could not be turned off to time the apart ones.
- On `"cuda"` the driver compiles larger kernels for longer where its cache does not hold them (`CUDA_CACHE_DISABLE=1`), once a machine. Before the writer's two changes above, the first prediction took 2.16 s finished with the cache warm.

## Design

### Which convolutions

`canFinish(product, unit, program, device)` allows a convolution under these conditions:

- The op is `conv2d`, `conv2dBias` or `conv2dTranspose`, of float32: its inputs and its result.
- The group's result has the convolution's shape. A group of another shape reads each result more than once (the squeeze-and-excitation's multiply).
- The group writes no variable in place, and reads no variable of integers, which a plan may hold packed.
- The convolution's inputs, the group's other inputs and its outputs fit the device's bindings.

Its values may be of any dtype. The finish writes a value an invocation, as the group's own kernel does, so values that `"vulkan"` and `"cuda"` hold in 8 or 16 bits need no condition (a bool output is one of the cases). Only the matrix units' finish, which writes 8 values at a time, takes values of 32 bits and bfloat16 alone.

`conv2dKernelGradient` is left out: its result is a kernel's gradient, and the optimizer's update reads it.

At each batch size, `finishes(unit, values, shapes, device)` chooses the kernel the convolution would run alone (`selectKernel()` at these shapes) and finishes the unit where that kernel can be finished: the tiled, depthwise and direct ones. The split and phase kernels run apart from their group ([decision 2](#decisions-proposed)). So a finished convolution never runs a slower kernel than it would alone.

### The kernels' finish

Each kernel that can be finished takes an optional `finish`: `{ inputs, outputs, helpers }`. Here `inputs` are the dtypes of the group's other inputs, `outputs` the dtypes of its outputs, and `helpers` the lines of `fn finish(at: u32, c: u32, p: <compute type>)`. With a finish, a kernel:

- binds the convolution's inputs, then the group's other inputs, then its outputs, in place of its result;
- stores each result as `finish(index, channel, value);`, where `value` is what it would have stored, before its conversion to storage: the sum rounded to the result's dtype, and for `conv2dBias` with its bias and activation. That is the value the group would have loaded. The channel is the index along the result's last axis, which every kernel has at hand: `conv2dBias` reads its bias there.

`stored.js` splits its helper into the value and the store, and a new `storeLine()` writes either the store or the call. The products' template passes the finish through to `productOf()`, so the tiled convolutions take it. The tiled products of `matmul.js` could take it the same way, through their own `productOf()` ([step 4](#steps)).

The finish itself is made from the unit by a module the generators share (`backend/webgpu/shaders/finish.js`), given the backend's member lines:

- it loads each of the group's other inputs at `at`; a value a channel (a batch normalization's) at `c`, which neighbouring values share (a block of the tiled kernel's 64 values has 8 channels); others through their broadcast's steps;
- it works the members out with the backend's emitter (`"webgpu"`'s and `"vulkan"`'s, each a `memberLines()`);
- it writes the outputs at `at`.

The group's values thus come from the same expressions as in its own kernel, on the same values.

### The generators

- `"webgpu"`'s generator gains `canFinish`, `finishes`, and an `emit` for a finished unit (`webgpu/kernels/finished.js`). The kernel serves any batch size as the generated kernels do, through `generalPasses()` (`batch-sizes.js`).
- `"vulkan"`'s and `"cuda"`'s `canFinish` and `finishes` take convolutions too, beside their products on the matrix units. Their `emit` builds the kernel's finished shader with their own member lines, then the pipeline and dispatch (`dispatcherOf()`).
- Which kernels can be finished is a table kept by the generators' module: the kernel's name, and its shader function, which takes the finish. Kernels are registered as they are, so the kernel registry's records do not change.

### The matrix units' convolutions

On `"vulkan"` and `"cuda"`, a `conv2d` or `conv2dTranspose` of bfloat16 or float16 on the matrix units (`conv-matrices.js`) passes the finish to its template, as `matrixProductPasses()` does, where its sum is whole. The finish is `finished-products.js`'s `finishOf()`: values of the result's shape 8 at a time where its rows are of a multiple of 8, and the rest one at a time. Mixed-precision predictions gain from this, and so do the backward pass's gradients into images.

## Steps

1. **Measure** (done, [above](#what-was-found-2026-12-29)): where the mobile networks' predictions and steps spend their GPU time, and which convolutions one group alone reads.
2. **Float32 convolutions finished on the three backends.** The work:
    - the shared kernels take a finish: tiled, depthwise and direct, with `stored.js`'s helpers;
    - the shared finish module;
    - `"webgpu"`'s generator gains finishing, and `"vulkan"`'s and `"cuda"`'s generators take convolutions.

    Tests go in a group of GPU cases of their own (`tests/cases/webgpu/finished-convolutions.js`, run on `"webgpu"`, `"vulkan"` and `"cuda"` in Node and in a browser). Each case compares its results with the interpreter's and checks which units its plan finishes:
    - a convolution with a batch normalization and an activation;
    - a depthwise convolution with a residual added;
    - `conv2dBias` with the work after it;
    - a gradient into an image with an activation's gradient;
    - a group that reads the result through a broadcast;
    - those that run apart: a split convolution, a result also fetched, a group of another shape.

    Then measure MobileNet's and EfficientNet's predictions and steps again.
3. **The matrix units' convolutions finished** on `"vulkan"` and `"cuda"`: `conv-matrices.js` takes the finish, and `finished-products.js` allows convolutions. Cases in `tests/cases/vulkan/finished.js`. Measure the mixed-precision predictions and steps.
4. **The other networks, and the tiled products of float32.** Measure the zoo's other networks of convolutions: ResNet-50, the U-Net, DDPM and ConvNeXt. Then try finishing the tiled `matmul`, `dense` and `matmulTransposed` of float32, which share the template: a transformer's bias and GELU, or a residual after a projection, on `"webgpu"`. Keep it only if it pays.
5. **The documents**: `docs/architecture/compiler-and-runtime.md` (products finished), `webgpu.md` and `vulkan.md`, the backend features' capability table, and this plan's record.

## Decisions (proposed)

1. **A convolution is finished only by a group of its shape that alone reads its result**, as products are. Work of a larger shape that reads it (the squeeze-and-excitation's multiply) stays a kernel of its own.
2. **Split convolutions run apart.** Their partial sums would have to be a buffer the plan keeps for each kernel, since generated kernels have no scratch memory of their own, where scratch memory is shared by every kernel of a plan. In both networks they are the late layers, whose results are small (5 and 13 MiB).
3. **The same kernel as alone.** A finished convolution runs the kernel that selection chooses for it alone, finished, or runs apart. Finishing never changes which kernel computes the sums.
4. **Float32 on the WGSL kernels.** On `"webgpu"` this leaves out 16-bit models, whose convolutions are rounded float32 work there. They can follow if a measurement asks for them.
5. **The group's other inputs are read a value at a time**, at the result's index. The tiled kernel stores a value at a time already, and the group's inputs other than a residual are a channel's values.

## Open questions

These are the owner's; this plan does not decide them:

1. **A batch normalization's statistics in training.** Every forward convolution's result is read by its statistics, its normalization and its gradient. One kernel could write the result and sum its statistics as it stores (cuDNN's "ConvBNStats"), saving a read of each result, about 0.7 GiB of MobileNet's step. That needs sums across workgroups in a kernel's store, which none of the WGSL kernels does.
2. **The squeeze-and-excitation's multiply as the next convolution's prologue.** It scales each channel of a group's result, and the next convolution is pointwise. Its loads could multiply as they read: a finish on the input side, which the template does not have.
3. **WebGL** has its own convolution kernels in GLSL and its own generator. Browsers without WebGPU would gain the same, at the cost of a second implementation.

## Risks

- **Registers.** A tiled kernel that works a group out for each of its 16 or 64 results holds more values at once, and may fit fewer workgroups on a multiprocessor. A prediction's groups are short (5 to 10 ops); a long backward group is measured, and can be refused by a limit on members. (Step 2: on `"cuda"`, `ptxas` spilled registers that the writer of PTX had set only under predicates, fixed in the writer; no group needed a limit.)
- **Compile time.** A finished kernel's source is its group's own, so layers with the same convolution no longer share a pipeline unless their groups match too. The first prediction is timed before and after. (Step 2: fewer sources, since each finished one takes a group's source with it, but larger ones. The first prediction takes 0.2 to 0.3 s longer on `"webgpu"`, as long on `"vulkan"` from its driver's cache, 0.11 s longer on `"cuda"` from its driver's cache and 0.9 to 1.1 s without it.)
- **Bindings.** `"webgpu"` guarantees 8 storage buffers a stage (Dawn on this card gives more). A convolution with a bias, three per-channel values and a residual, and one output, needs 7; canFinish counts them.

## Not in this plan

- WebGL's kernels and the CPU backends ("wasm" only has to work, and its fused loops are another emitter).
- Split and phase kernels ([decision 2](#decisions-proposed)), and `conv2dKernelGradient`.
- A training step's batch normalizations ([open question 1](#open-questions)).
