# Plan: float32 products and attention at PyTorch's pace

**Status:** in progress: the owner asked on 2026-12-21 for this plan and for its start, with the ideas recommended to them ([what is next](done/2026-12-21-zoo-gaps-and-float32.md#step-10-measured-again-what-was-found-2026-12-21)), each step committed and pushed; the [decisions](#decisions-proposed) stand as proposed until changed. Step 1 done (2026-12-21, [what was found](#step-1-measured-what-was-found-2026-12-21)): GPT-2's float32 products take 1.29 to 1.33 times cuBLAS's time, its weights' gradients 1.7 to 1.9 on blocks of 4 × 4 where blocks of 8 × 8 come within 1.2; the zoo's transformers are 70 to 80% products, their attention its decomposition; attention at 1,024 tokens is 100 ms of GPT-2's step at 2.4 to 4.3 TFLOPS. Step 2 done (2026-12-21, [what was found](#step-2-blocks-of-8--8-what-was-found-2026-12-21)): blocks of 8 × 8 for long sums with fewer tiles, and in 128 registers on `"cuda"` (two workgroups a multiprocessor): GPT-2's float32 products 201.8 ms to 186.8 on `"cuda"`, 195.6 to 191.0 on `"vulkan"` (cuBLAS 151.3); a layout of fewer reads of workgroup memory measured and not kept, two stages not built. Step 3 done (2026-12-21, [what was found](#step-3-blocks-of-8--4-what-was-found-2026-12-21)), by its rule: blocks of 8 × 4, in one pass and in the matrix products' split ones: GPT-2's float32 products 176.0 ms on `"cuda"` and 183.5 on `"vulkan"` (cuBLAS 151.3; 201.8 and 194.8 at the start), what is left the blocks' own pace. Step 4 done (2026-12-21, [what was found](#step-4-attentions-forward-pass-by-tiles-what-was-found-2026-12-21)): float32 attention by tiles on `"vulkan"` and `"cuda"` (`attention-tiles.js`), 2.4 to 2.6 times faster at 1,024 tokens (11 to 13 TFLOPS); GPT-2's float32 step 289.9 ms on `"cuda"`, its prediction 75.0, PyTorch's 205.7 and 66.4. Next: step 5, attention's gradient by tiles.
**Date:** 2026-12-21
**Related:** [faster than PyTorch](2026-12-16-faster-than-pytorch.md) (its goal table's float32 rows, of which GPT-2 small's is the one left), [the zoo's gaps and float32](done/2026-12-21-zoo-gaps-and-float32.md) (its step 6 measured this gap and named its two fixes; its step 7 made the convolutions' loads cheap, which this plan's template serves too), [the model zoo](done/2026-12-20-model-zoo.md) (the transformers whose float32 steps wait on the same kernels).

## Goal

The owner's first priority before the release is the desktop backends as close to PyTorch as they can be, the second the web's (`"webgpu"`). After [the zoo's gaps](done/2026-12-21-zoo-gaps-and-float32.md), ResNet-50 trains faster than PyTorch in both precisions and GPT-2 small in bfloat16 within 1%, but float32's transformers do not: GPT-2 small's float32 step takes 1.6 times PyTorch's, and the zoo's transformers 1.14 to 1.31 times. Their time is two kernels': the tiled product (`src/backend/webgpu/shaders/tiled.js`), at about 40% of the RTX 3090's float32 peak where cuBLAS reaches 55 to 70%, and attention's float32 kernels, which give an invocation each row. Both are WGSL that `"webgpu"`, `"vulkan"` and `"cuda"` share, so making them faster serves both priorities.

**Done when** GPT-2 small's float32 training step on `"cuda"` takes at most 1.2 times PyTorch's (TF32 off, the same hour), its products one at a time at most 1.15 times cuBLAS's, and the zoo's transformers in float32 at PyTorch's pace or faster; or each part has been measured and its outcome recorded here. The zoo's tests pass on every backend throughout.

## Where it stands

Measured on 2026-12-21 ([the zoo's gaps](done/2026-12-21-zoo-gaps-and-float32.md), steps 6, 7 and 10), on the RTX 3090:

| | `"cuda"` | `"vulkan"` | PyTorch (TF32 off) |
| --- | ---: | ---: | ---: |
| GPT-2 small, batch 4 of 1,024 tokens, a float32 training step | 327.6 ms | 312.2 ms (`large.mjs`) | 207.2 ms (fused AdamW), 214.0 |
| its prediction | 89.5 ms | | 67.0 ms |
| its products one at a time (`large-products.mjs`) | 205.9 to 208.5 ms | 199.5 ms | 153 ms (cuBLAS) |
| its attention (`large-profile.mjs`) | the gradient 88 ms, the forward 19 ms | | |
| the zoo's transformers, a float32 step, times PyTorch's | BERT-base 1.31, DeiT-tiny 1.26, GPT-2 small (128 tokens) 1.17, SmolLM-135M 1.14, the translator 0.92 | | |

**The products' kernel**, from the SASS that `ptxas` makes of it (Triton's `ptxas` and `cuobjdump` in WSL; step 7 of the zoo's gaps), at GPT-2's shapes:

- **Blocks of 8 × 8** (each invocation 64 results; the products of 768 × 3072 and the vocabulary's): 130 registers, so one workgroup of 256 invocations fits a multiprocessor, where 128 would let two. A step of 16 along the sum issues 1,288 instructions for its 1,024 multiply-adds (80%), but between its two barriers nothing hides the loads of the next tile.
- **Blocks of 4 × 4** (the products of 768 × 768): 57 registers, four workgroups a multiprocessor, but 400 instructions for 256 multiply-adds (64%), and the reads of workgroup memory near its limit: each multiply-add's operands come from workgroup memory twice as often as in a block of 8 × 8.
- **Loads a step ahead in registers** (the zoo's gaps, step 6) changed nothing on either backend; `ptxas` had moved such loads down to their stores in the matrix units' template, which is why that template loads the next tile at the end of the step before on `"cuda"` (`docs/architecture/vulkan.md`).

**Attention in float32** (`shaders/attention.js`, `attention-grad.js`) follows FlashAttention's memory: no score of every pair is stored, the softmax kept online. But each invocation takes one row of one head and walks the other sequence's tile in workgroup memory alone, so each value read from there is used once, where the products use each 4 to 8 times: attention's gradient reaches about 2 TFLOPS.

## How to measure, and what misleads

- **Beside PyTorch, the same hour**: `large-clock.mjs --precision none` beside `large_reference.py --precision float32` (with and without `--guide`); the zoo's `zoo.mjs` runs both.
- **One kernel against the one it replaces, back to back**: `large-products.mjs` (the products one at a time, beside cuBLAS), `large-profile.mjs` (a step's dispatches by kernel), `kernels/large-kernels.mjs` and a worktree of the commit before for an old kernel.
- **GPT-2's float32 training on `"vulkan"` loses its device** in `large-clock.mjs` and `large-profile.mjs` on this machine since 2026-12-21 (NVIDIA's driver, [the zoo's gaps, step 10](done/2026-12-21-zoo-gaps-and-float32.md#step-10-measured-again-what-was-found-2026-12-21)): measure `"vulkan"` with `large.mjs` and `large-products.mjs`, which run, and never retry a lost device on the RTX 3090 (each resets the display); a kernel that may fault is checked on lavapipe in WSL first.
- **The SASS** tells registers, spills and the instructions of a step, not where time goes; a kernel is kept for its time, measured.

## Part 1: the product template

1. **Blocks of 8 × 8 in at most 128 registers**, so that two workgroups share a multiprocessor: the indices that the loads work out each step (55 `LEA` and 48 `IMAD` a step) made cheaper (a pointer advanced along the sum, offsets in 32 bits); on `"cuda"`, `ptxas` told how many workgroups to fit (`.minnctapersm`, `.maxntid`), which only that backend has (a path of its own only as [decision 3](#decisions-proposed) allows).
2. **The next tile in workgroup memory while this one is summed** (two stages): where workgroup memory allows (`"vulkan"` and `"cuda"` have 48 KB; `"webgpu"` 16 KB, where a block of 4 × 4 fits two stages and one of 8 × 8 does not), one barrier a step instead of two.
3. **Fewer reads of workgroup memory a multiply-add**: the invocations of a subgroup arranged so that more of their reads are the same values (4 × 8 rather than 2 × 16), and blocks of 8 × 8 chosen for more products once they pay.
4. **Measured at every product of GPT-2 small and the zoo's transformers**, both backends, beside cuBLAS; and at the convolutions of ResNet-50, which use the same template, so that they keep their pace.

## Part 2: attention in float32 by tiles

FlashAttention-2's division of the work: a workgroup takes a block of queries of one head, loads the keys and values a tile at a time into workgroup memory, and works out the tile's scores as a small product, each invocation a block of them in registers; the softmax online, each row's largest score and sum carried across the tiles; the result accumulated as the product of the weights and the values' tile.

1. **The forward pass** (`attention`, with its causal and padding masks, and `attentionDropout`'s draws).
2. **The gradient**: the scores worked out again from the statistics of the forward pass (as today); a workgroup per block of keys accumulating their gradients and the values' over the blocks of queries, and the queries' gradient in a pass of its own, so that no sum is shared by two workgroups (no atomic additions of floats, [decision 2](#decisions-proposed)).
3. **Measured** at GPT-2's 1,024 tokens and the zoo's 128 to 256, against today's kernels, which stay where they are faster (few tokens).

## Steps

Each step is committed and pushed when it is done, with its findings here; the zoo's tests run on every backend before each commit that changes a kernel.

1. **Measured**: the float32 products of GPT-2 small and the zoo's transformers one at a time beside cuBLAS, their blocks and SASS (registers, spills, a step's instructions), and attention's kernels at 128 to 1,024 tokens. **Done when** each kernel's limit is named and each part knows what to try first.
2. **Part 1, items 1 and 2**: blocks of 8 × 8 in 128 registers, two stages of workgroup memory. **Done when** the products one at a time are measured against today's, each change kept or recorded.
3. **Part 1, items 3 and 4**: fewer reads of workgroup memory, the choice of blocks. **Done when** GPT-2's products one at a time take at most 1.15 times cuBLAS's on `"cuda"`, or the template's limit is measured and recorded.
4. **Part 2, item 1**: attention's forward pass by tiles. **Done when** it is measured against today's at 128 to 1,024 tokens and kept where faster.
5. **Part 2, items 2 and 3**: attention's gradient by tiles. **Done when** GPT-2's attention gradient at 1,024 tokens takes at most half of today's 88 ms, or likewise.
6. **Measured again**: GPT-2 small and the zoo's transformers beside PyTorch, [faster than PyTorch](2026-12-16-faster-than-pytorch.md)'s goal table and `tests/bench/README.md` brought up to date. **Done when** they are.

### Step 1: measured, what was found (2026-12-21)

- **GPT-2 small's float32 products one at a time** (`large-products.mjs gpt2 --precisions float32`, beside cuBLAS the same hour): 194.8 ms on `"vulkan"`, 201.8 on `"cuda"`, cuBLAS's 151.3 (15.6, 15.0 and 20.1 TFLOPS). Where the template takes blocks of 8 × 8 (the forward products of 768 × 3,072: tiles enough for four times the device's parallel workgroups), it is within 1.03 to 1.2 times cuBLAS's time, though one workgroup fits a multiprocessor (130 registers). Blocks of 4 × 4 take 1.2 to 1.4 times, and the weights' gradients, sums over the 4,096 tokens into 768 × 3,072 results (24 calls a step), 1.7 to 1.9 times: 144 tiles of 8 × 8 are too few for the rule, so they run as 576 of 4 × 4 at 14 TFLOPS, where cuBLAS reaches 25. Those 24 calls alone are 33 ms a step on `"vulkan"` against cuBLAS's 18.5; the vocabulary's weight gradient 18.0 against 11.9.
- **The zoo's transformers** (`zoo-kernels.mjs`, float32): their steps are 70 to 80% products (BERT-base's 144 of 183 ms of GPU on `"cuda"`), and none runs attention's own kernels: at their 128 to 256 tokens the compiler takes attention's decomposition, products and a softmax. So Part 1 alone decides them.
- **Attention by its length** (a scratch script: attention and its gradient, causal, batch 4, 12 heads of 64, repeated in one run, timed by the device): with its gradient 0.49, 0.70 and 1.86 ms at 128, 256 and 512 tokens on `"cuda"` as the decomposition (0.30, 0.56 and 1.62 on `"vulkan"`); at 1,024 tokens the row kernels, 1.50 ms forward and 6.84 its gradient (4.3 and 2.4 TFLOPS; `"vulkan"` 1.25 and 5.80), about what the decomposition would take there: 100 ms of GPT-2's float32 step over its 12 layers.
- **What to try first**: in Part 1, the weights' gradients and the other products of few tiles on blocks of 8 × 8, the sum cut into chunks where the tiles are too few (the rule that keeps them off 8 × 8 was measured when that block took a multiprocessor alone), and the block of 8 × 8 in 128 registers; in Part 2, tiles for 512 tokens and more, where attention at 10 to 15 TFLOPS would take about 75 ms less of GPT-2's step. Products at cuBLAS's pace would take about 50 ms less: together about PyTorch's 207.

### Step 2: blocks of 8 × 8, what was found (2026-12-21)

- **Blocks of 8 × 8 for long sums with as few tiles as 4 × 4 take** (`blockingOf()` of `tiled.js`): from a sum of 2,048 terms the template takes 8 × 8 as soon as its tiles make the device's parallel workgroups, where it asked for four times as many. GPT-2's float32 products one at a time from 195.6 ms to 190.9 on `"vulkan"` and from 201.8 to 191.3 on `"cuda"` (the MLP's weights' gradients 18% less on both); taken for every sum it made ResNet-50's convolutions, sums of 64 to 4,608 terms, 2 to 5% slower, so shorter sums keep the old rule (ResNet-50 as it was).
- **Two workgroups a multiprocessor for blocks of 8 × 8 on `"cuda"`**: a pass may ask for an occupancy (`tiledProduct()` asks for 2 with blocks of 8 × 8), which the kernel helpers of `"vulkan"` give to the device's pipeline, and `"cuda"` writes into the kernel's entry (`.minnctapersm`), so that `ptxas` keeps it in 128 registers (130 before, no spills either way). Those products took 9 to 12% less time, all of GPT-2's 191.3 ms to 186.8; asked of every kernel, it made the products of 4 × 4 and the split ones 7 to 19% slower. `"vulkan"` has no such say (its compiler chooses), nor `"webgpu"`.
- **Measured and not kept**: each subgroup of 32 invocations on 8 columns of 4 rows rather than 16 of 2, so that a step's reads of workgroup memory are one transaction for B where they were two: `"cuda"` as it was, `"vulkan"` 3 to 4% slower. Workgroup memory's reads are not what the blocks of 4 × 4 wait on.
- **Not built**: two stages of workgroup memory (item 2). They need the next tile's values held in registers while one is summed, which measured without effect (the zoo's gaps, step 6), and would take a block of 8 × 8 past 128 registers on `"cuda"` again.
- **Where the products stand**: 186.8 ms on `"cuda"` and 191.0 on `"vulkan"` against cuBLAS's 151.3 (1.23 and 1.26 times). Blocks of 8 × 8 are within 1.0 to 1.1 times cuBLAS's on `"cuda"` (the MLP's weights' gradients 0.995 to 1.019 ms against 0.771, still 1.3 times); the rest is the 192 products of 768 columns a step on blocks of 4 × 4 (0.32 to 0.37 ms against 0.26), and the vocabulary's three (55 to 58 ms against 48).

### Step 3: blocks of 8 × 4, what was found (2026-12-21)

- **Blocks of 8 × 4** (two vec4s of A and one of B a step, 32 multiply-adds; `blocks.js`, the template's rules of blocks moved there from `tiled.js`): offered between 8 × 8 and 4 × 4 where M has 128 rows and N 64 columns, by the rule of 8 × 8 (four times the parallel workgroups in tiles over sums under 2,048 terms). 64 registers, four workgroups a multiprocessor; a step 726 instructions for 512 multiply-adds (70%, between 4 × 4's 64% and 8 × 8's 80%). GPT-2's 96 products of 4,096 × 768 × 768 a step from 0.319 and 0.332 ms to 0.264 and 0.274 on `"vulkan"`, cuBLAS's 0.258 and 0.265, and from 0.342 and 0.357 to 0.304 and 0.319 on `"cuda"`; ResNet-50's convolutions 1 to 2% faster.
- **Split products of 8 × 4** (`splitting()`, never 8 × 8 there): GPT-2's 48 split weights' gradients of 768 × 768 from 0.336 to 0.278 ms on `"vulkan"` and from 0.369 to 0.309 on `"cuda"`, cuBLAS's 0.265; the vocabulary's split product 23.9 to 19.5 ms on `"cuda"`, but 22.6 to 23.4 on `"vulkan"`. ResNet-50's split convolutions took 3 to 4% longer so: only the matrix products split so (`largeSplits` of `productShaders()`).
- **Where the products stand**: GPT-2's float32 products one at a time 176.0 ms on `"cuda"` and 183.5 on `"vulkan"`, cuBLAS's 151.3 (1.16 and 1.21 times; 201.8 and 194.8 before this plan); ResNet-50's convolutions 31.4 and 28.5 ms (31.8 and 28.8). By its rule, the template's limit measured: what is left is its blocks' own pace, about 55% of the RTX 3090's peak where cuBLAS reaches 65 to 74% (its weights' gradients of 3,072 rows or columns 0.99 to 1.01 ms against 0.77; the vocabulary's weight gradient 16.4 against 11.9), which one stage of workgroup memory with two barriers a step, and indices worked out for each load, hold; a kernel built as cuBLAS's (two stages, the loads' addresses advanced rather than worked out) is a plan of its own.

### Step 4: attention's forward pass by tiles, what was found (2026-12-21)

- **Why the row kernel is slow**: each invocation holds a step's query and result, 64 numbers each, so it takes about 140 registers and few run at once; each pair of step and position is a chain (a dot product, an exp, 64 multiply-adds onto the result) that nothing hides, and each value read from workgroup memory is used once.
- **The kernel** (`src/backend/vulkan/kernels/attention-tiles.js`, `"vulkan"` and `"cuda"`): FlashAttention-2's division with SIMT products. A workgroup of 128 invocations takes 64 steps of one head, their queries in workgroup memory, and walks over the positions 32 at a time; each invocation works out 4 × 4 scores from vec4s and holds 4 steps × 8 numbers of the results, its rows and columns 16 and 8 apart so that a subgroup's reads fall on different banks; the 8 invocations of a step reduce its largest score and sum by `subgroupShuffleXor`; the weights go through workgroup memory. 136 registers on `"cuda"`, 43 KB of workgroup memory (which the Vulkan target now gives as `sharedPerBlock`), so two workgroups a multiprocessor. It takes float32 keys of a multiple of 4 numbers up to 64 and values of 32 or 64 where the device has subgroups of 32 and the memory; the row kernel stays the general one (`attentionDropout`, `"webgpu"`, lavapipe).
- **Correct on the first run**: Vulkan cases against the interpreter, within 2^-16 of the largest value (`tests/cases/vulkan/attention.js`: keys of 4 to 64, values of 32 and 64, lengths not of the kernel's blocks, more steps than positions, the causal mask, masks that broadcast, a step that sees nothing), on `"vulkan"` and `"cuda"`.
- **Measured** (the scratch script of step 1, batch 4, 12 heads of 64, causal): at 1,024 tokens 1.50 ms to 0.57 a call on `"cuda"` (11.2 TFLOPS) and 1.25 to 0.52 on `"vulkan"` (12.5); at 2,048 tokens 12.5 and 14.5 TFLOPS. GPT-2 small's float32 training step on `"cuda"` 289.9 ms (327.6 at this plan's start, with steps 2 and 3's products), its prediction 75.0 (89.5), PyTorch's 205.7 and 66.4.
- **Left as it is**: up to 512 tokens a head of 64 numbers is attention's decomposition (`fusesWell()`), which also chooses the gradient's form; it can let shorter sequences through once the gradient has tiles too (step 5), and only for the backends that have them.

## Decisions (proposed)

1. **The CPU's results stay bit for bit**, and the GPUs' agree with them within float32's precision: the products and attention keep float32's arithmetic, in another order.
2. **Results the same from run to run**: no atomic additions of floats.
3. **The kernels are WGSL that `"webgpu"`, `"vulkan"` and `"cuda"` share**: a path for one backend alone (a hint to `ptxas`, two stages where `"webgpu"`'s 16 KB do not allow them) only where the shared one has been measured and does not reach.
4. **Measured beside PyTorch the same hour**, and every kernel against the one it replaces, back to back.
5. **The zoo is the safety net**: its tests on every backend before each commit that changes a kernel, beside the conformance sweep and the GPU cases.

## Open questions

These were put to the owner on 2026-12-21 and stay theirs; this plan does not decide them:

1. **A recurrent cell as one op** (its decomposition the reference, a fused kernel on the GPUs): the LSTM and the GRU take about 5 times PyTorch's time, a dozen small dispatches each time step ([the zoo's gaps, open question 2](done/2026-12-21-zoo-gaps-and-float32.md#open-questions)).
2. **Winograd for 3 × 3 convolutions** ([faster than PyTorch's open question 3](2026-12-16-faster-than-pytorch.md#open-questions)): less exact, what cuDNN runs; the U-Nets' float32 steps wait on those convolutions (1.6 times PyTorch's).
3. **TF32 as an option of `compile`** ([faster than PyTorch's open question 1](2026-12-16-faster-than-pytorch.md#open-questions)): PyTorch's float32 benchmarks keep it off, so it changes no comparison, but users could ask for it.
4. **The release**: whether "close to PyTorch" is close enough for 0.1.0 with GPT-2's float32 step where it is, or the release waits for this plan.

## Risks

- **Matching cuBLAS is a known hard problem**: its kernels are tuned per GPU by people who know the hardware's undocumented details, and without a profiler of the GPU's counters (Nsight Compute is not here) a step's limit is inferred from the SASS and from times. The realistic outcome may be GPT-2's float32 step at 1.1 to 1.2 times PyTorch's.
- **Two compilers**: NVIDIA's Vulkan compiler and `ptxas` treat the same WGSL differently (step 7 of the zoo's gaps found a choice faster on one and slower on the other); each change is measured on both.
- **`"webgpu"`'s limits** (16 KB of workgroup memory, 256 invocations, no say over registers) may keep it on today's template while the desktop backends move on.
