# Plan: the gaps to PyTorch left on the desktop

**Date:** 2026-12-26

**Status:** proposed, and started: the owner said on 2026-12-26 to go on with the plans, committing to `dev` alone; the [decisions](#decisions-proposed) stand as proposed until the owner changes them. Nothing done yet.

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

- **Beside PyTorch, the same hour**: `zoo/zoo.mjs` (each network's step and prediction, and PyTorch's own), `large/large-products.mjs` (GPT-2's and ResNet-50's products and convolutions one at a time, beside cuBLAS and cuDNN), `zoo/zoo-kernels.mjs` (a zoo network's step by kernel, timed by the device), `large/large-profile.mjs` and `large_profile_reference.py`.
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

1. **The U-Nets' convolutions one at a time** beside cuDNN's, so that each layer's gap is known (a benchmark of their own, added beside the others: benchmarks are added, not changed).
2. **Workgroups shaped for few columns**: where N is 16 or 32, a workgroup of 32 × 8 or 64 × 4 invocations, so that each still computes a block of vec4s, or another block that the measurement names.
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
