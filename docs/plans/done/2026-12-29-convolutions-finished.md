# Plan: Convolutions finished by the work after them

**Status:** done (2026-12-29), [what was found](#what-was-found-2026-12-29) below. Step 2 made MobileNet-V3-small's and EfficientNet-B0's predictions 15 to 26% faster by the clock on `"webgpu"`, `"vulkan"` and `"cuda"`, and their training steps 0 to 7%; ResNet-50's predictions 9 to 13%. Step 3, the matrix units' convolutions of mixed precision, did not pay, and its code is not kept. Step 4 finished the tiled products of float32 the same way: BERT-base's, DeiT-tiny's and ConvNeXt-tiny's predictions 5 to 16% faster, their training steps 2 to 8%. The owner chose this plan on 2026-12-29, after [gradients in a Computation](2026-12-29-gradients-in-computations.md), as the next piece of development, and to carry it through. The [decisions](#decisions-proposed) are proposed, and stand until the owner changes them. It takes up [open question 3](2026-12-26-desktop-gaps-left.md#open-questions) of the desktop gaps: EfficientNet's and MobileNet's element-wise work, fused into the convolutions' stores.
**Date:** 2026-12-29
**Related:** [the desktop gaps left](2026-12-26-desktop-gaps-left.md) (open question 3); [closing the gap](2026-12-17-closing-the-gap.md) (step 3: products finished by the work after them, `core/compiler/epilogues.js` and `backend/vulkan/kernels/finished-products.js`); [WebGPU speed](2026-12-22-webgpu-speed.md) (step 5: why `"webgpu"` has no prologues).

## Goal

A convolution whose result only one fused group of element-wise work reads runs as one kernel: the kernel does the group's work as it stores its results. The result is never written to memory and read back, and the group's dispatch is gone. This applies on `"webgpu"`, `"vulkan"` and `"cuda"`. The work it takes in:

- in a prediction, a batch normalization (an affine map per channel) and the activation after it, and a residual added;
- in a training step, the activation's gradient after the gradient into an image.

MobileNet-V3-small and EfficientNet-B0 are the networks people run in browsers. Their predictions spend about 40% of their GPU time in element-wise kernels, and most of that reads a convolution's result once ([below](#what-was-found-2026-12-29)).

**Done when:**

- On `"webgpu"`, `"vulkan"` and `"cuda"`, a convolution of float32 (`conv2d`, `conv2dBias`, `conv2dTranspose`) whose result only one fused group of its shape reads runs finished by that group: on its tiled, depthwise and direct kernels. `plan()` shows the unit as `fused(conv2d, ...)` with the kernel `<backend>.conv2d.finished`.
- On `"vulkan"` and `"cuda"`, the same holds for convolutions of bfloat16 and float16 on the matrix units. (Step 3 built this, and it did not pay: [what was found](#what-was-found-2026-12-29). Its code is not kept.)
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

**Step 3** finished the matrix units' convolutions on `"vulkan"` and `"cuda"` as [designed](#the-matrix-units-convolutions). This covered a `conv2d` or a `conv2dTranspose` of bfloat16 or float16 in one pass of its own, its sum whole, and the cases passed on both backends. It did not pay, so its code is not kept. Measured in mixed precision (bfloat16):

- **Kernel by kernel** on `"vulkan"`, each dispatch timed on its own: MobileNet-V3-small's 39 finished convolutions took 5.16 ms. Apart, the same convolutions took 2.07 ms and their groups about 2.10 ms.
- **Registers** were not the cause. On `"cuda"`, `ptxas` gave the finished kernels the registers of the kernels apart, 119 to 182 a thread, with no spills.
- **Loads** were part of it. The finish read a batch normalization's four values of a channel, and the hardswish's three numbers, a value at a time: about 450 loads more a kernel than the convolution alone. Read as vectors, and once for 8 values where all 8 share one, the finished convolutions took 4.61 ms, about as long as apart.

By the clock, in one process, finished and apart in turns, the least of three rounds, with only the matrix units' convolutions left out for "apart" (the GPU mostly at P3):

| Network, backend | Prediction, apart → finished | Training step |
|---|---|---|
| MobileNet-V3-small (batch 128), `"vulkan"` | 4.86 → 5.21 ms (+7%) | 39.11 → 39.96 ms |
| `"cuda"` | 5.38 → 5.22 ms (−3%) | 44.24 → 44.29 ms |
| EfficientNet-B0 (batch 64), `"vulkan"` | 9.39 → 9.03 ms (−4%) | 49.29 → 49.87 ms |
| `"cuda"` | 10.29 → 9.36 ms (−9%) | 53.49 → 54.05 ms |

The groups after these convolutions are bound by their arithmetic, not by memory:

- **Each value's work:** it is rounded to bfloat16 three times (the product, the normalization and the activation) and divided exactly (the normalization's `div`), while its traffic is 4 bytes, a bfloat16 read and written.
- **Finished,** that arithmetic runs in the epilogue of a kernel whose registers leave 3 workgroups of 4 subgroups on a multiprocessor. It works on one 16 × 16 matrix at a time, between barriers.
- **Apart,** a kernel of its own runs it at full occupancy, beside its own loads.

In float32 (step 2), each value saves twice the traffic, and the groups round nothing.

**Work on the weights alone, again at each prediction.** Of a prediction's generated units, many read nothing but variables:

- **Float32:** each batch normalization's `sqrt(variance + epsilon)`: 31 of MobileNet-V3-small's 84 generated units and 48 of EfficientNet-B0's 145. After step 2 these are most of the generated units left in its prediction.
- **Mixed precision:** besides those, each weight cast to bfloat16. In all, 103 of MobileNet's 177 generated units (2.55 M values) and 157 of EfficientNet's 273 (5.31 M values).

Their values change only when the weights do. [Open question 4](#open-questions).

**Step 4**, first, timed the zoo's other networks of convolutions with step 2's finish, the same way. Float32; "apart" finishes nothing:

| Network (batch), backend | Prediction, apart → finished | Training step |
|---|---|---|
| ResNet-50 (16), `"webgpu"` | 11.58 → 10.13 ms (−13%) | 40.46 → 39.46 ms |
| `"vulkan"` | 10.59 → 9.49 ms (−10%) | 37.91 → 37.33 ms |
| `"cuda"` | 11.13 → 10.17 ms (−9%) | 39.15 → 37.86 ms |
| U-Net (16), `"webgpu"` | 8.74 → 8.29 ms (−5%) | 27.83 → 27.32 ms |
| `"vulkan"` | 7.49 → 7.29 ms (−3%) | 30.67 → 30.33 ms |
| `"cuda"` | 7.89 → 7.46 ms (−5%) | 32.18 → 31.45 ms |
| DDPM (64), `"webgpu"` | 61.96 → 59.81 ms (−3%) | 190.98 → 184.17 ms |
| `"vulkan"` | 51.58 → 50.63 ms (−2%) | 160.21 → 156.88 ms |
| `"cuda"` | 54.85 → 53.73 ms (−2%) | 164.16 → 160.29 ms |
| ConvNeXt-tiny (64), `"webgpu"` | 46.14 → 46.18 ms | 158.01 → 156.64 ms |
| `"vulkan"` | 40.58 → 40.94 ms | 142.79 → 140.77 ms |
| `"cuda"` | 42.59 → 42.89 ms | 152.84 → 150.73 ms |

- **ConvNeXt's prediction finishes no convolution.** Its convolutions are depthwise, and each is read by a layer normalization, which is a reduction. Its training step finishes the gradients into images.
- **ResNet-18** (batch 128, images of 32 × 32) stayed within its noise. 32 of its prediction's 37 convolutions split their sums, and split convolutions run apart ([decision 2](#decisions-proposed)). On `"cuda"`, over six rounds, its prediction took 1.273 ms apart and 1.266 finished, its step 5.73 and 5.65.

Then **the tiled `matmul`, `dense` and `matmulTransposed` of float32 take the finish** as the convolutions do, on the three backends: `matmul.js`'s `productOf()` now stores through `storeLine()`. Products of few rows (`.rows`) and split sums run apart.

- **What is finished:** BERT-base's prediction finishes 48 of its 73 dense layers: the GELU after each feed-forward block's first layer, the residual after each projection back, and the queries' scale. ConvNeXt-tiny's finishes 36: GELU, and the layer scale with its residual.
- **Registers:** on `"cuda"` the finished products take as many registers as those apart, 124 to 127, and none spills (`ptxas -v` over ConvNeXt's prediction).

By the clock, with only the products' finish left out for "apart":

| Network (batch), backend | Prediction, apart → finished | Training step |
|---|---|---|
| BERT-base (32), `"webgpu"` | 44.20 → 41.30 ms (−7%) | 149.84 → 146.49 ms |
| `"vulkan"` | 39.38 → 37.04 ms (−6%) | 131.88 → 126.72 ms |
| `"cuda"` | 41.08 → 38.84 ms (−5%) | 138.56 → 132.75 ms |
| DeiT-tiny (128), `"webgpu"` | 28.59 → 24.94 ms (−13%) | 112.96 → 108.75 ms |
| `"vulkan"` | 26.46 → 22.38 ms (−15%) | 107.46 → 99.85 ms |
| `"cuda"` | 27.97 → 23.48 ms (−16%) | 116.65 → 106.82 ms |
| ConvNeXt-tiny (64), `"webgpu"` | 46.28 → 40.26 ms (−13%) | 156.72 → 153.22 ms |
| `"vulkan"` | 40.79 → 35.13 ms (−14%) | 140.94 → 132.50 ms |
| `"cuda"` | 42.70 → 36.29 ms (−15%) | 150.58 → 141.34 ms |
| GPT-2 small (8), `"webgpu"` | 33.56 → 32.30 ms (−4%) | 111.23 → 110.63 ms |
| `"cuda"` | 37.78 → 33.28 ms (−12%) | 106.50 → 104.40 ms |

GPT-2 in float32 was not timed on `"vulkan"`: long runs of it have lost the device on this card.

## Design

### Which convolutions

`canFinish(product, unit, program, device)` allows a convolution under these conditions:

- The op is `conv2d`, `conv2dBias` or `conv2dTranspose`, of float32: its inputs and its result. (Since step 4 also `matmul`, `dense` and `matmulTransposed`, finished on their tiled kernel.)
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

`stored.js` splits its helper into the value and the store, and a new `storeLine()` writes either the store or the call. The products' template passes the finish through to `productOf()`, so the tiled convolutions take it, and since [step 4](#steps) the tiled products of `matmul.js` through their own `productOf()`: `matmul`, `dense` and `matmulTransposed`.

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

On `"vulkan"` and `"cuda"`, a `conv2d` or `conv2dTranspose` of bfloat16 or float16 on the matrix units (`conv-matrices.js`) passes the finish to its template, as `matrixProductPasses()` does, where its sum is whole. The finish is `finished-products.js`'s `finishOf()`: values of the result's shape 8 at a time where its rows are of a multiple of 8, and the rest one at a time. Mixed-precision predictions gain from this, and so do the backward pass's gradients into images. (Step 3 built this and measured it. It did not pay, since the groups after these convolutions are bound by their arithmetic, which the matrix kernels' epilogue runs at their low occupancy. The code is not kept.)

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

    Then measure MobileNet's and EfficientNet's predictions and steps again. (Done: [what was found](#what-was-found-2026-12-29).)
3. **The matrix units' convolutions finished** on `"vulkan"` and `"cuda"`: `conv-matrices.js` takes the finish, and `finished-products.js` allows convolutions. Cases in `tests/cases/vulkan/finished.js`. Measure the mixed-precision predictions and steps. (Done: it did not pay, and its code is not kept: [what was found](#what-was-found-2026-12-29).)
4. **The other networks, and the tiled products of float32.** Measure the zoo's other networks of convolutions: ResNet-50, the U-Net, DDPM and ConvNeXt. Then try finishing the tiled `matmul`, `dense` and `matmulTransposed` of float32, which share the template: a transformer's bias and GELU, or a residual after a projection, on `"webgpu"`. Keep it only if it pays. (Done: the convolutions gain on ResNet-50, the U-Net and DDPM; the products pay on the three backends and are kept: [what was found](#what-was-found-2026-12-29).)
5. **The documents**: `docs/architecture/compiler-and-runtime.md` (products finished), `webgpu.md` and `vulkan.md`, the backend features' capability table, and this plan's record. (Done.)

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
4. **The weights' work kept between predictions.** A prediction works out each batch normalization's `sqrt(variance + epsilon)` again, and in mixed precision casts each weight to bfloat16 again. That is 31 to 157 of a prediction's dispatches, and their values change only when the weights do ([step 3's record](#what-was-found-2026-12-29)). A step could keep what the units that read variables alone work out, and run them again only after a variable is written: by training, by setting weights or by loading. Where that would be kept and checked is open, for example a count of writes that a variable store keeps, compared with the count at the step's last run. It would be a plan of its own. **Answered** by [the work on weights kept between runs](2026-12-29-work-on-weights-kept.md) (done 2026-12-29): a step's work on its weights alone runs once and stays on its resource until a weight it reads is written (`compile.hoisting`, on by default), on every backend.

## Risks

- **Registers.** A tiled kernel that works a group out for each of its 16 or 64 results holds more values at once, and may fit fewer workgroups on a multiprocessor. A prediction's groups are short (5 to 10 ops); a long backward group is measured, and can be refused by a limit on members. (Step 2: on `"cuda"`, `ptxas` spilled registers that the writer of PTX had set only under predicates, fixed in the writer; no group needed a limit.)
- **Compile time.** A finished kernel's source is its group's own, so layers with the same convolution no longer share a pipeline unless their groups match too. The first prediction is timed before and after. (Step 2: fewer sources, since each finished one takes a group's source with it, but larger ones. The first prediction takes 0.2 to 0.3 s longer on `"webgpu"`, as long on `"vulkan"` from its driver's cache, 0.11 s longer on `"cuda"` from its driver's cache and 0.9 to 1.1 s without it.)
- **Bindings.** `"webgpu"` guarantees 8 storage buffers a stage (Dawn on this card gives more). A convolution with a bias, three per-channel values and a residual, and one output, needs 7; canFinish counts them.

## Not in this plan

- WebGL's kernels and the CPU backends ("wasm" only has to work, and its fused loops are another emitter).
- Split and phase kernels ([decision 2](#decisions-proposed)), and `conv2dKernelGradient`.
- A training step's batch normalizations ([open question 1](#open-questions)).
