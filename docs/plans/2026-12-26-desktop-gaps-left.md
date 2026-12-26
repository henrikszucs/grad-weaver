# Plan: the gaps to PyTorch left on the desktop

**Date:** 2026-12-26

**Status:** in progress: the owner said on 2026-12-26 to go on with the plans, committing to `dev` alone; the [decisions](#decisions-proposed) stand as proposed until the owner changes them. [Step 1](#step-1-what-was-measured-2026-12-26) is done: GPT-2's products and the U-Nets', ResNet-50's and ConvNeXt-Tiny's products and convolutions by the clock, ConvNeXt-Tiny's and DeiT-tiny's steps by kernel, the template's SASS. Part 2's workgroups for few columns came first, as step 1 found them the largest single gain: the U-Net's step on `"cuda"` went from 1.60 times PyTorch's to 1.43 ([below](#part-2-item-2-workgroups-of-8--32-2026-12-26)). Then Part 3 on ConvNeXt-Tiny: GELU's erf without branches, the layer normalizations' gradient in one pass, offsets that merge dimensions and a kernel of the depthwise convolutions took its bfloat16 step from 1.49 times PyTorch's to 1.00 on `"vulkan"` and from 1.94 to 1.11 on `"cuda"`, both within the goal's 1.15 ([below](#part-3-convnext-tinys-work-beside-its-products-2026-12-26)); DeiT-tiny, and the time `"cuda"` takes over `"vulkan"`'s on the same shaders, come next.

**Related:** [faster than PyTorch](done/2026-12-16-faster-than-pytorch.md) (its goal table; Winograd, its open question 3), [float32 products and attention](done/2026-12-21-float32-products-and-attention.md) (its step 3 measured the template's limit and left "a kernel built as cuBLAS's" to a plan of its own: this one), [the zoo's gaps and float32](done/2026-12-21-zoo-gaps-and-float32.md) (where the U-Nets' and ConvNeXt's time goes), [the model zoo](done/2026-12-20-model-zoo.md) (the networks, and the harness that times them beside PyTorch's own), [the first release](2026-12-14-first-release.md) (the owner's priorities: the desktop backends as close to PyTorch as they can be, then the web's speed).

## Goal

Since the release's measurements (`tests/bench/baselines/2026-12-23-release-zoo.json`, the website's Speed comparison), most of the zoo trains at PyTorch's pace or faster on `"cuda"` and `"vulkan"` in both precisions. Where it does not, as a multiple of PyTorch's training step on the faster of the two, on the RTX 3090:

| Network | Precision | Times PyTorch's step | Where the time goes (2026-12-21) |
| --- | --- | ---: | --- |
| DDPM's U-Net, the U-Net | float32 | 1.62, 1.57 | the tiled 3 × 3 convolutions, 75% of the step, in about equal parts forward, input gradient and kernel gradient; 8 TFLOPS on the U-Net's first layers' few channels |
| ConvNeXt-Tiny | bfloat16 | 1.56 (`"cuda"` 2.01) | the layer normalizations' gradient (`normalizeGrad.groups`, 29 ms of the step's GPU time) and the MLP's products |
| DeiT-tiny | bfloat16, float32 | 1.29, 1.17 | products, and the work beside them |
| BERT-base | float32 | 1.16 | products, 70 to 80% of the step |
| GPT-2 small at 1,024 tokens | float32 | 1.21 (`large-clock.mjs`, 2026-12-21) | products at 1.16 times cuBLAS's time |

(The LSTM and the GRU of that baseline, 3.6 to 4.4 times, have trained faster than PyTorch since [the recurrent layers as one op](done/2026-12-23-recurrent-layers-as-one-op.md).) Three kernels decide these rows: the float32 product template (`src/backend/webgpu/shaders/tiled.js`), which the matrix products and the float32 convolutions share (implicit GEMM, `conv-tiled.js`), its blocks for products of few columns, and the bfloat16 networks' work beside their products. All are WGSL that `"webgpu"`, `"vulkan"` and `"cuda"` share, so what serves the first priority serves the second.

**Done when** the U-Nets' float32 steps take at most 1.25 times PyTorch's on the faster desktop backend (Winograd aside: [open question 1](#open-questions)), ConvNeXt-Tiny's bfloat16 step at most 1.15 times, BERT-base's and DeiT-tiny's float32 steps at most 1.05 times and DeiT-tiny's bfloat16 at most 1.1, and GPT-2 small's float32 products one at a time at most 1.05 times cuBLAS's on `"cuda"`; or each part has been measured, and its outcome and the limit it met recorded here. The zoo's tests pass on every backend throughout.

## Where it stands

- **The product template** (`tiled.js`): a workgroup of 16 × 16 invocations steps 16 along the sum (`TILE`, `blocks.js`), loads a tile of each operand into one stage of workgroup memory, and sums it between two barriers; each invocation computes a block of 8 × 8, 8 × 4 or 4 × 4 results (`blockingOf()`), the block of 8 × 8 in 128 registers on `"cuda"`, two workgroups a multiprocessor. It reaches about 55% of the RTX 3090's float32 peak, where cuBLAS reaches 65 to 74%: GPT-2's products one at a time 176.0 ms on `"cuda"` and 183.5 on `"vulkan"`, cuBLAS's 151.3 ([float32 products, step 3](done/2026-12-21-float32-products-and-attention.md#step-3-blocks-of-8--4-what-was-found-2026-12-21)). That step named the limit: one stage with two barriers a step, and indices worked out for every load. Loads a step ahead in registers changed nothing ([the zoo's gaps, step 6](done/2026-12-21-zoo-gaps-and-float32.md)): `ptxas` moved them back down to their stores, and at a step of 16 a block of 8 × 8 would need 16 more registers for them, past the 128 that two workgroups allow. Two stages were never built for this template; the matrix units' template has them (`src/backend/vulkan/kernels/matrix-template.js`: each invocation loads its share of the next tiles while the subgroups multiply the current ones, and stores it into the other stage after, one barrier a tile).
- **The U-Nets' convolutions**: the U-Net's double 3 × 3 convolutions (`tests/zoo/models/unet.js`, on images of 128 × 128 in `zoo.mjs`) have 32, 64, 128, 256 and 512 filters, the fewest on the largest images. As a product, a convolution's N is its filters: at 32, `blocking()` gives an invocation 2 columns, a block of 4 × 2, which holds no vec4s (`tiledProduct()` takes vec4s only where both sides are multiples of 4). The first layer sums 27 terms (3 channels). DDPM's U-Net (`ddpm.js`, CIFAR-10's configuration in `zoo.mjs`) has 128 and 256 channels on images of 32 × 32 and smaller: its gap is the template's pace, and Winograd's.
- **ConvNeXt-Tiny in bfloat16**: after the depthwise convolutions' kernel gradient was made partial sums ([the zoo's gaps, Part 1](done/2026-12-21-zoo-gaps-and-float32.md)), its step's GPU time was 163 ms on `"cuda"`, of which the layer normalizations' gradient over the channels (`normalizeGrad.groups`) 29; `"cuda"` takes 2.01 times PyTorch's step and `"vulkan"` 1.56, a difference no earlier plan looked into.

## How to measure, and what misleads

- **Beside PyTorch, the same hour**: `zoo/zoo.mjs` (each network's step and prediction, and PyTorch's own), `large/large-products-clock.mjs` (a network's products and convolutions one at a time by the clock, GPT-2's, ResNet-50's or a zoo network's, beside cuBLAS and cuDNN, the SM clock read per case: [step 1](#step-1-what-was-measured-2026-12-26)), `zoo/zoo-kernels.mjs` (a zoo network's step by kernel, timed by the device), `large/large-profile.mjs` and `large_profile_reference.py`.
- **The GPU's power states**: after a few seconds without work the RTX 3090 drops to P3 (about 800 MHz, its memory at half its clock), and climbs back over three to five seconds of work. `large/large-products.mjs`'s short runs timed by the device left it there on 2026-12-26 (every product twice as long as on 2026-12-21, at that day's commit too), and so did a warm-up of a second and a half after each case's setup; `large-products-clock.mjs` warms each case up until its time stops falling, and says the clock it ran at.
- **One GPU backend a process, and two runs before a regression**: `"cuda"` timed after a long run of `"vulkan"` in one process is slower, and some networks' steps are bimodal from process to process.
- **`"vulkan"` on the RTX 3090**: a stall a few seconds after a process compiles its steps, and long runs of GPT-2 or SmolLM-135M in float32 have lost the device (NVIDIA's driver). Those two are not run there in long processes; `large-products.mjs` and the zoo's tests are.
- **A new kernel runs on lavapipe in WSL first**: an access out of bounds ends the process there, where on the RTX 3090 it resets the owner's display; after one lost device, nothing is retried on the GPU before lavapipe has found the cause.
- **The SASS** (Triton's `ptxas` and `cuobjdump` in WSL) tells registers, spills and a step's instructions, not where time goes; a kernel is kept for its time, measured.

## Part 1: the product template in two stages

1. **A step of 8 along the sum, in two stages** for the blocks of 8 rows (8 × 8, 8 × 4): an invocation's share of a step's tiles is then 4 values of each operand, which it loads for the next step while this one is summed and stores into the other stage after: one barrier a step instead of two, and 8 registers in flight instead of 16. As CUTLASS's SIMT kernels and the matrix units' template do. Two stages of tiles of 128 × 8 take 16 KB of workgroup memory (`"vulkan"` and `"cuda"` have 48).
2. **The loads' offsets advanced along the sum**: worked out once a tile and advanced by a step, rather than from the indices at every load (`rowA` does part of it for the convolutions today).
3. **On `"webgpu"`**, where 16 KB of workgroup memory allow it: blocks of 4 × 4 in two stages (8 KB at a step of 8).
4. **Measured at every product and convolution** that the template serves: GPT-2's, the zoo's transformers', ResNet-50's and the U-Nets' convolutions, on both desktop backends, beside cuBLAS and cuDNN; `blockingOf()`'s rules measured again for the new template.

## Part 2: products of few columns

1. **The U-Nets' convolutions one at a time** beside cuDNN's, so that each layer's gap is known (a benchmark of their own, added beside the others: benchmarks are added, not changed). Done: `large-products-clock.mjs` ([step 1](#step-1-what-was-measured-2026-12-26)).
2. **Workgroups shaped for few columns**: where N is 16 or 32, a workgroup of 32 × 8 or 64 × 4 invocations, so that each still computes a block of vec4s, or another block that the measurement names. Done for 17 to 32 columns ([below](#part-2-item-2-workgroups-of-8--32-2026-12-26)).
3. **The first layer's 27 terms** (3 channels), and other sums shorter than a step, measured apart.

## Part 3: the bfloat16 networks' work beside their products

1. **ConvNeXt-Tiny and DeiT-tiny kernel by kernel** (`zoo-kernels.mjs`) beside PyTorch's, on `"cuda"` and `"vulkan"`, and why `"cuda"` takes 1.3 times `"vulkan"`'s time on ConvNeXt.
2. **The layer normalizations' gradient** (`normalizeGrad.groups`) in fewer passes, as its statistics allow.
3. **Whatever else the measurement names**, the largest first.

## Steps

Each step is committed to `dev` when it is done, with its findings here; the zoo's tests, the conformance sweep and the GPU cases run on every backend before each commit that changes a kernel.

1. **Measured**: GPT-2's products and ResNet-50's convolutions one at a time (`large-products.mjs`), the U-Nets', ConvNeXt-Tiny's and DeiT-tiny's steps by kernel (`zoo-kernels.mjs`), and the template's SASS at a block of 8 × 8 and of 4 × 4. **Done when** today's numbers are recorded, and each part knows what to try first.
2. **Part 1, item 1, on the matrix products**: two stages at a step of 8 for blocks of 8 rows. **Done when** GPT-2's products one at a time are measured against today's on both backends, and the change kept or recorded.
3. **Part 1, item 1, on the convolutions** (`conv-tiled.js` and its gradients). **Done when** ResNet-50's and the U-Nets' convolutions are measured likewise.
4. **Part 1, items 2 to 4**: offsets advanced, `"webgpu"`'s blocks of 4 × 4, the rules of blocks. **Done when** GPT-2's products take at most 1.05 times cuBLAS's on `"cuda"`, or the template's new limit is measured and recorded.
5. **Part 2**: products of few columns. **Done when** the U-Nets' convolutions are measured one at a time beside cuDNN's, and their steps take at most 1.25 times PyTorch's, or each layer's limit is recorded.
6. **Part 3**: the bfloat16 networks. **Done when** ConvNeXt-Tiny's bfloat16 step takes at most 1.15 times PyTorch's and DeiT-tiny's at most 1.1, or likewise.
7. **Measured again**: the zoo beside PyTorch, a baseline in `tests/bench/baselines/`, the table in `tests/bench/README.md` and the section "The GPU backends beside PyTorch" of `docs/architecture/backend-features.md` brought up to date. **Done when** they are.

## Step 1: what was measured (2026-12-26)

- **A benchmark of its own**: `tests/bench/large/large-products-clock.mjs` (with `step-products.mjs`, a network's distinct products and convolutions, and `../shared/gpu-clocks.mjs`, the SM clock by nvidia-smi) times each case by the clock with the GPU kept busy, warmed up until its time stops falling, and says the clock it ran at: the cases here ran at 1,800 to 2,000 MHz, PyTorch's at 1,860. Its PyTorch side, `large_products_reference.py`, read the convolutions given pads by positions (since [the porting plan](done/2026-12-25-porting-pytorch-models.md)'s step 1) as unpadded, which cuDNN refused; it reads them now.
- **GPT-2 small's products** (float32, batch 4; 12 distinct, 219 a training step): 163.6 ms on `"cuda"`, 174.3 on `"vulkan"`, cuBLAS's 136.7: 1.20 and 1.28 times. In ms each:

    | Products | A step holds | `"cuda"` | `"vulkan"` | cuBLAS |
    | --- | ---: | ---: | ---: | ---: |
    | 768 × 768, three forms | 48 each | 0.283 to 0.294 | 0.255 to 0.269 | 0.233 to 0.247 |
    | sums of 3,072 terms into 768 columns, two forms | 12 each | 1.109, 1.111 | 1.229, 1.283 | 0.861, 0.866 |
    | sums of 768 terms into 3,072 columns, two forms | 12 each | 0.968, 0.971 | 1.014, 1.043 | 0.877, 0.888 |
    | the weights' gradients, sums of 4,096 terms | 12 each | 0.939, 0.940 | 1.041, 1.043 | 0.710, 0.712 |
    | the vocabulary's (50,257), three forms | 1 each | 17.9, 16.4, 15.1 | 22.3, 17.5, 16.7 | 18.7, 13.7, 10.9 |

    `"vulkan"` is the faster on the products of 768 × 768, at 1.07 to 1.13 times cuBLAS's time, `"cuda"` on the rest. The template runs at 16 to 21 TFLOPS on these, cuBLAS at 20 to 29.
- **The U-Net's convolutions** (float32, batch 16, images of 128 × 128; 56 distinct, 68 a step): 26.6 ms on `"cuda"` against cuDNN's 13.1, which is the step's whole gap (34.6 ms against PyTorch's 21.6 in the release's baseline). Those of 32 filters on the images of 128 × 128, products of 32 columns (forward, transposed and their kernel gradients), ran at 4.9 to 6.1 TFLOPS and made 5.7 ms of the gap; the others at 13 to 18, cuDNN's at 22 to 47.
- **DDPM's U-Net's** (batch 64, images of 32 × 32; 98 distinct, 367 a step): 152.0 ms on `"cuda"` against 76.7. The forward convolutions take 42.4 against 25.2, the transposed 40.5 against 18.9, the kernel gradients 54.7 against 21.3 and its products 14.4 against 11.2. cuDNN's 3 × 3 layers run at 35 to 58 TFLOPS counted as direct multiply-adds, past the GPU's float32 peak at 1,905 MHz (82 multiprocessors × 128 lanes × 2 × 1.905 GHz = 40 TFLOPS): they are Winograd's or FFTs, which decision 1 leaves out. The template runs at 13.4 TFLOPS on the kernel gradients on average, 17.2 on the forward convolutions and 18.0 on the transposed. A step of DDPM at 1.25 times PyTorch's (151.6 ms, of which 44.7 are the step's other work) asks its products and convolutions to average 22 TFLOPS, 1.4 times today's: about what cuBLAS reaches on large products, so DDPM meets the goal only if Part 1 brings the template close to cuBLAS.
- **ResNet-50's** (batch 16, as `large-networks.mjs` builds it; 71 distinct, 161 a step): 29.4 ms on `"cuda"` against 25.6, 1.15 times. Its 1 × 1 convolutions run at cuDNN's pace (12.8 to 15.3 TFLOPS against 11.7 to 16.5), its 3 × 3 at 12.8 to 15.4 against 13.1 to 31.3.
- **ConvNeXt-Tiny's and DeiT-tiny's bfloat16 steps by kernel**: `zoo-kernels.mjs` timed ConvNeXt's at 233 ms of GPU time on `"vulkan"`, where `zoo.mjs` timed its step at 119 by the clock: it times the one step of a fit of one batch, after four such fits, between which the GPU idles and drops its clocks. A benchmark of its own, `tests/bench/zoo/zoo-kernels-clock.mjs`, profiles the steps of long fits instead (a kernel's share a step is its difference between a fit of 24 batches and one of 8, over 16): 117 ms of GPU time at 2,010 MHz for a step of 120 timed so. (`"cuda"` launches each kernel on its own while it times them, which starves the GPU: 1,365 MHz; its profile tells shares, not times.) ConvNeXt's step on `"vulkan"`, in ms: products finished by element-wise work (`matmul.finished`, `matmulTransposed.finished`) 45.5, other products 16.3, `normalizeGrad.groups` 11.4, the generated element-wise kernels 10.4, the depthwise 7 × 7 convolutions 19.2 (forward 6.6, kernel gradient 6.5, transposed 6.1), reductions 11.3, `normalize.groups` 3.0. DeiT-tiny's (`zoo-kernels.mjs`, by share): products about 55%, generated work 10.6%, `normalizeGrad.groups` 8.4%, attention's gradient 8.1%.
- **ConvNeXt's products one at a time** in bfloat16 (`large-products-clock.mjs convnext-tiny --precision bfloat16 --cases matmul`): 28.2 ms on `"cuda"`, cuBLAS's 28.0, at 35 to 67 TFLOPS each: the products are at PyTorch's pace, and the work beside them is the gap. Its depthwise 7 × 7 convolutions (`--cases conv2d`): 35.0 ms on `"cuda"`, 22.3 on `"vulkan"`, PyTorch's 20.5; its forward ones 0.06 to 0.19 ms each against 0.11 to 1.08 on `"vulkan"`, its transposed slower than ours (2.59 ms against 1.01 at 56 × 56); `"cuda"`'s 1.3 to 1.9 times `"vulkan"`'s at the same clocks.
- **The template's SASS** (Triton's `ptxas -v` for sm_86, and `cuobjdump`): its blocks of 8 × 8 take exactly 128 registers, without spills, and 16,896 bytes of workgroup memory; a step of 16 along the sum holds 1,024 FFMA, 64 LDS.128, 16 LDG, 16 STS and two barriers. Blocks of 4 × 4 take 64 registers (the U-Net's workgroups of 8 × 32 too, with 10,752 bytes). So two stages with the next tiles' loads held in registers fit blocks of 4 × 4 and 8 × 4, not 8 × 8 (Part 1's risk).
- **What each part tries first**: Part 2's workgroups for few columns, the U-Net's 5.7 ms and the largest single gain ([below](#part-2-item-2-workgroups-of-8--32-2026-12-26)); then Part 3's work beside ConvNeXt's products, which held most of its gap ([below](#part-3-convnext-tinys-work-beside-its-products-2026-12-26)); then Part 1, the template's pace, where the kernel gradients are the slowest family (13.4 TFLOPS on DDPM's, 12.8 to 13.9 on ResNet-50's and the U-Net's).

## Part 2, item 2: workgroups of 8 × 32 (2026-12-26)

The template took its workgroup's shape from TILE, 16 × 16 invocations. It now takes it from its blocks (their `shape` in `blocks.js`, [across, down]), and a product of 17 to 32 columns and at least 128 rows takes blocks of 4 × 4 in workgroups of 8 × 32: tiles of 128 × 32, whose blocks hold vec4s, where 16 × 16 invocations gave blocks of 4 × 2, which hold none. Every other product's WGSL is as it was (1,536 configurations compared with the template before). The U-Net's products of 32 columns, one at a time, in ms:

| Case (the U-Net's, batch 16) | `"cuda"` before, after | `"vulkan"` before, after | cuDNN |
| --- | ---: | ---: | ---: |
| conv2d [16, 128, 128, 32] × [3, 3, 32, 32], two | 0.795, 0.363 | 0.800, 0.341 | 0.217 |
| conv2d [16, 128, 128, 64] × [3, 3, 64, 32] | 1.578, 0.775 | 1.584, 0.697 | 0.369 |
| conv2dTranspose of the first, two | 0.803, 0.379 | 0.802, 0.361 | 0.215 |
| conv2dKernelGradient of the first, two | 0.981, 0.551 | 0.959, 0.543 | 0.401 |
| conv2dKernelGradient of the second | 1.705, 0.904 | 1.700, 0.889 | 0.709 |
| conv2dTranspose [16, 64, 64, 64] × [3, 3, 32, 64] | 0.427, 0.252 | | 0.114 |

The forward and transposed convolutions went from 6 TFLOPS to 12.5 to 14.2, the kernel gradients from 5 to 9 to 11: their tiles of 128 rows hold the 288 rows of a kernel of 3 × 3 × 32 in three, the last a quarter full. The U-Net's convolutions together took 22.1 ms on `"cuda"`, 1.69 times cuDNN's; its layers of 128 × 128 on `"vulkan"` 6.6 ms, from 11.0. Nothing else changed beyond the runs' spread.

The U-Net's training step (`zoo.mjs`, the same hour): 29.1 ms on `"cuda"` (34.7 in the release's baseline), PyTorch's 20.3, 1.43 times; on `"vulkan"` 33.0 to 33.4 in three processes, 34.9 without the new workgroups, and its prediction 8.2 ms from 10.1. So `"vulkan"`'s step gained 1.6 ms of the 4.3 its kernels did, and its prediction all of its 1.8: during its steps the GPU was 97% busy but in P3 (936 MHz) for two thirds of the time, where under `"cuda"` it held P2 at 1,837 MHz (nvidia-smi every 100 ms). That looks like NVIDIA's driver lowering a Vulkan application's power state between its submits (each step is a submit and a wait of about 30 ms), not like the kernels: `"cuda"`'s context holds P2, and `large-products-clock.mjs`'s back-to-back runs held P0 on `"vulkan"` too. The faster desktop backend is `"cuda"` for the U-Net now. Its step is at 1.43 times PyTorch's, from 1.60, and the 1.25 of the goal is 25.4 ms, 3.7 ms less: Part 1's. The GPU cases have a case of its own (`tests/cases/webgpu/products.js`: a matmul, a dense, a convolution and both its gradients of 24 and 30 columns, tiled and split); the `gpu`, `vulkan` and `cuda` categories pass on the RTX 3090, and the products', convolutions' and kernels' cases on lavapipe.

## Part 3: ConvNeXt-Tiny's work beside its products (2026-12-26)

[Step 1](#step-1-what-was-measured-2026-12-26) found ConvNeXt-Tiny's bfloat16 products at cuBLAS's pace one at a time, and its step's products finished by element-wise work (`vulkan/kernels/finished-products.js`: the work done as the product's results are stored, in place of their writing) at 45.5 ms where the products alone take about 14. Three changes, each measured by `zoo.mjs` the same hour, in its own process a backend, its step and prediction in ms:

| ConvNeXt-Tiny, bfloat16, batch 64 | `"vulkan"` step | prediction | `"cuda"` step | prediction |
| --- | ---: | ---: | ---: | ---: |
| before | 119.3 | 39.7 | 155.1 | 42.7 |
| erf without branches | 97.8 | 27.1 | 126.9 | 36.1 |
| and normalizeGrad's one pass, the merged offsets | 89.8 | 25.8 | 104.6 | 35.7 |
| and a kernel of the depthwise convolutions | 79.6 | 20.3 | 88.7 | 30.1 |

PyTorch's step took 79.9 ms in the release's baseline: `"vulkan"` from 1.49 times it to 1.00, `"cuda"` from 1.94 to 1.11, both within the goal's 1.15 (to be measured again beside PyTorch at step 7).

- **erf** (`ERF_F32` in `src/backend/gpu/math.js`, `erfF32` in `webgpu/wgsl/math.js`): GELU's erf was fdlibm's, rational functions in three ranges, whose branches a subgroup runs one after another where its values differ, with divisions and two exps; as the work that finishes a product, in the matrix units' kernel (whose occupancy is low), it made a product of 0.32 ms take 2.06 (ConvNeXt's first stage, [200,704, 96] × [96, 384], `"vulkan"`; a micro-benchmark of a product finished by each work, read by a second product as in the network). Finished by a bias it took 0.44, a ReLU 0.47, exp 0.54, SiLU 0.52, the tanh approximation of GELU 0.78, GELU's gradient 1.96. Now erf has no branch: x + x P(x^2) below 1, 1 - exp(Q(|x| - 2.5)) from there to 4, the polynomials fitted to the reference's erf (Lawson's weighted least squares, toward the least largest error) and evaluated by fused multiply-adds; within 1.71 units in the last place of the reference over float32's values, where fdlibm's in float32 is within 0.84 (both far within the 1e-5 that a GPU's results are held to). The product finished by GELU takes 0.58 ms, by its gradient 0.68, and GELU alone 0.53, from 0.61 (a copy of the same values, read and written, 0.46 to 0.48). The tanh approximation, GPT-2's GELU, now takes the longer as a product's work (0.78); its tanh (Cephes' `tanhf`, `TANH_F32`) is the next of its kind to look at.
- **normalizeGrad in one pass** (`shaders/normalize.js`): the sums of a layer normalization's gradient over its channels took a pass of one invocation a group, which read the group's 96 to 768 elements one after another, then a pass of one invocation an element. Groups that one workgroup adds up (not columns, at most 4,096 elements) take one pass now, as `normalize`'s and `variance`'s have since the inference-speed plan: a workgroup of 64 a group adds up both sums in trees in workgroup memory, then writes the group's gradient.
- **Offsets of neighbouring dimensions merged** (`offsetExpression()`, `webgpu/wgsl/indexing.js`): an element's offset through steps took a division and a remainder a dimension; dimensions that the data walks as one are one now. A layer normalization's statistics, read at (i / 301056u) * 3136u + ((i / 5376u) % 56u) * 56u + ((i / 96u) % 56u) by every element of its gradient, are read at (i / 96u), and its group's first element at g * 96u. Every kernel that reads through steps gains as much where it has such dimensions (the element-wise kernels' broadcasts, the reductions), with the same offsets (a test evaluates both at every index of shapes drawn from a seed).
- **The depthwise convolutions** (`shaders/depthwise-conv.js`, the kernels `conv2d.depthwise`, `conv2dBias.depthwise` and `conv2dTranspose.depthwise`): the forward ones and the transposed ones at a stride of 1 ran on the direct kernel of any grouped convolution, an invocation a result, which reads every tap's input and weight: 98 values a result of a 7 × 7 kernel. Now an invocation takes a channel and a run of up to 8 neighbouring positions along a row, and reads each kernel row's inputs under the run once, and the row's taps: 147 values for 8 results. A run within the image reads without tests; one at its edges tests each column, and the padding adds nothing, as in the direct kernel (multiplied, a zero of the padding times an infinite weight would be NaN: a case feeds infinite weights). 40 registers on `"cuda"`, no spills. ConvNeXt-Tiny's, one at a time by the clock (`large-products-clock.mjs convnext-tiny --precision bfloat16 --cases conv2d`), in ms:

    | Case (batch 64, bfloat16) | `"vulkan"` before, after | `"cuda"` before, after | PyTorch's |
    | --- | ---: | ---: | ---: |
    | conv2d [64, 56, 56, 96] × [7, 7, 1, 96] | 1.082, 0.247 | 1.387, 0.345 | 0.187 |
    | its conv2dTranspose | 1.006, 0.250 | 1.786, 0.350 | 2.591 |
    | conv2d [64, 28, 28, 192] × [7, 7, 1, 192] | 0.513, 0.133 | 0.662, 0.195 | 0.115 |
    | its conv2dTranspose | 0.479, 0.131 | 0.855, 0.193 | 0.740 |
    | conv2d [64, 14, 14, 384] × [7, 7, 1, 384], nine | 0.242, 0.064 | 0.313, 0.111 | 0.062 |
    | its conv2dTranspose, nine | 0.227, 0.065 | 0.395, 0.109 | 0.384 |
    | the step's depthwise convolutions with their kernel gradients | 22.3, 11.9 | 35.0, 19.2 | 20.5 |

    The kernel gradients (`depthwise.js`, 6.6 ms of the 11.9 on `"vulkan"`, 11.8 of the 19.2 on `"cuda"`, cuDNN's 2.7) are now the larger part. The same WGSL takes 1.4 to 1.9 times as long on `"cuda"` as on `"vulkan"`, at the same clocks: as `normalizeGrad`'s and the reductions' did, a gap of `"cuda"`'s own. MobileNet-V3-small and EfficientNet-B0 (`zoo.mjs`, before and after the same hour, each backend in its own process): EfficientNet-B0's bfloat16 step from 62.9 ms to 58.1 on `"cuda"` and from 54.2 to 50.6 on `"vulkan"`, its prediction from 15.4 ms to 10.9 and from 10.9 to 9.5; MobileNet-V3-small's predictions from 7.7 ms to 6.4 on `"cuda"` and from 6.2 to 5.1 on `"vulkan"` (bfloat16), its steps within their spread (below).
- **MobileNet-V3-small's step and the GPU's power states**: timed alone on 2026-12-26, its step took 47 to 51 ms on `"cuda"`, where the release's baseline had 39.7 in float32 and 33.1 in bfloat16, and 54.1 at the commit that baseline was measured at (b9abfb4f), the same code: during its steps the GPU was in P3, 800 to 1,200 MHz, for 70 of 77 busy samples (nvidia-smi every 100 ms), where ConvNeXt's held about 2,000 MHz. A network of short kernels is compared before and after in the same conditions, or kernel by kernel with the GPU at its clocks; the release's baseline timed the networks one after another in one process.
- **Tests**: `tests/unit/backends/gpu-shaders-edge-cases.test.js` (the one pass, the offsets, erf's shader without a branch and its polynomials within 2 units in the last place); the GPU cases' composite ops take a layer normalization's gradient (`tests/cases/webgpu/kernels.js`). The `gpu`, `vulkan` and `cuda` categories pass on the RTX 3090 (1,127 tests, 23 skipped as before), the `vulkan` category on lavapipe (449, 37 skipped).
- **What is left of ConvNeXt's step** on `"vulkan"`, by `zoo-kernels-clock.mjs` after the erf: products 38.4 ms (23.4 of them finished, from 45.5), the depthwise convolutions 20.1, the generated element-wise kernels 12.1, `normalizeGrad` 11.4 before its one pass, reductions 11.3. On `"cuda"` the depthwise convolutions take 1.3 to 1.9 times `"vulkan"`'s: a kernel of their own comes next ([Part 3, item 3](#part-3-the-bfloat16-networks-work-beside-their-products)).

## Decisions (proposed)

1. **The CPU's results stay bit for bit**, and the GPUs' agree with them within float32's precision (within bfloat16's where a precision plan asks for it): the template keeps float32's arithmetic, fused multiply-adds in another order. No Winograd and no TF32, which change the arithmetic and are the owner's ([open questions](#open-questions)).
2. **Results the same from run to run**: no atomic additions of floats.
3. **The kernels stay WGSL that `"webgpu"`, `"vulkan"` and `"cuda"` share**: a path for one backend alone (two stages where `"webgpu"`'s 16 KB do not hold them) only where the shared one has been measured and does not reach.
4. **Measured beside PyTorch the same hour**, and every kernel against the one it replaces, back to back, each GPU backend in a process of its own, twice before a change is called a regression.
5. **Lavapipe before the RTX 3090** for every new kernel, and the zoo as the safety net: its tests on every backend before each commit that changes a kernel.
6. **Commits go to `dev`** (the owner, 2026-12-26), which is merged into `main` once its checks pass and the owner says so.

## Open questions

These are the owner's; this plan does not decide them:

1. **Winograd for 3 × 3 convolutions** ([faster than PyTorch's open question 3](done/2026-12-16-faster-than-pytorch.md#open-questions)): what cuDNN runs for the U-Nets' layers, with fewer multiplications and less exact results. Part 2 measures how far the implicit products get without it.
2. **TF32 as an option of `compile`** ([faster than PyTorch's open question 1](done/2026-12-16-faster-than-pytorch.md#open-questions)): PyTorch's float32 benchmarks keep it off, so it changes no comparison, but users could ask for it.
3. **EfficientNet's and MobileNet's element-wise work**: 519 to 613 small dispatches, 36 to 46% of their GPU time (squeeze-and-excitation, swish), fused into the convolutions' stores. A plan of its own, which would serve `"webgpu"` most, where each dispatch costs its host about 3 µs.

## Risks

- **cuBLAS and cuDNN are tuned per GPU** by people who know the hardware's undocumented details, and there is no profiler of the GPU's counters here (Nsight Compute): a kernel's limit is inferred from its SASS and its times. Two stages may gain less than the gap.
- **Two compilers**: NVIDIA's Vulkan compiler and `ptxas` treat the same WGSL differently; each change is measured on both, and may be kept on one.
- **Registers**: a block of 8 × 8 in two stages must stay within 128 registers for two workgroups a multiprocessor; past it, the change is measured with one.
- **A fault resets the owner's display**: lavapipe first, and no retries on the GPU.
