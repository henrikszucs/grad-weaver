# Plan: The kernels the zoo found slow, and float32 (depthwise convolutions, sums by index, recurrent layers, float32 products)

**Status:** done (2026-12-21): every step, its findings below; the open questions stay the owner's. The owner asked on 2026-12-21 for this plan and for its start, after the [model zoo](2026-12-20-model-zoo.md), each step committed and pushed; the [decisions](#decisions-proposed) stood as proposed. Step 1 done (2026-12-21, [what was found](#step-1-measured-what-was-found-2026-12-21)): the large networks in float32 beside PyTorch (GPT-2 small 1.5 to 1.6 times its time, ResNet-50 1.07 to 1.32), the zoo's slowest networks kernel by kernel (one kernel each for the depthwise convolutions and the sums by index, 52 to 94% of their steps; copies for the recurrent layers), the regression confirmed (`"cuda"` 8 to 18% slower on the convolutional benchmarks than at the release). Step 2 done (2026-12-21, [what was found](#step-2-the-regression-what-was-found-2026-12-21)): the regression bisected to two commits, `f284723e`, whose multiply-high divisions by constants made the tiled float32 convolutions slower on `"cuda"` (divisions by powers of two stay shifts and masks, the others are `ptxas`'s again), and `51978cd9`, whose max pooling gradient took two passes and scratch memory where windows are apart (one pass there now); the convolutional benchmarks take the release's time again (`mnist-cnn` 0.98 ms a step to 0.85 on `"cuda"`, the release's 0.83 to 0.86). Step 3 done (2026-12-21, [what was found](#step-3-depthwise-convolutions-what-was-found-2026-12-21)): a depthwise convolution's kernel gradient as partial sums over chunks of the positions; ConvNeXt-Tiny, EfficientNet-B0 and MobileNetV3-Small train at PyTorch's pace in float32 (0.86 to 1.11 times its speed, from 0.23 to 0.30), and in bfloat16 at 0.81 to 0.97 (ConvNeXt 0.50 to 0.64, from 0.14), what is left other kernels'. Step 4 done (2026-12-21, [what was found](#step-4-sums-by-index-what-was-found-2026-12-21)): the lists of `indexAdd` and `scatterAdd` by a stable radix sort, the same lists and sums; the graph networks' steps 7.0 ms of GPU to 1.39 (the GCN) and 19.9 to 2.88 (the GAT), level with PyTorch's whole steps, GPT-2's embedding gradient under 0.1 ms; by the clock their steps wait on their 15.5 MB sample, sent each step, or read back and sent again when kept on the GPU: a part of its own (Part 8, step 9). Step 5 done (2026-12-21, [what was found](#step-5-recurrent-layers-what-was-found-2026-12-21)), by its rule: the recurrent layers wait on a dozen small dispatches a time step; a concat joins 7 inputs a dispatch, the LSTM's and GRU's steps 15 to 30% faster (5.7 ms on `"cuda"`, cuDNN's 1.46); the rest asks for a recurrent cell as an op, the owner's to decide (open question 2). Step 6 done (2026-12-21, [what was found](#step-6-float32-products-and-attention-what-was-found-2026-12-21)), by its rule: GPT-2's float32 step waits on its products (1.3 to 1.4 times cuBLAS's time) and, at 1,024 tokens, attention's gradient (88 ms, 2 TFLOPS); loading the products' next step ahead and the gradient as its decomposition were measured and not kept; their fixes are steps of their own (a GPU profiler's; FlashAttention-2's division of the gradient). Step 7 done (2026-12-21, [what was found](#step-7-float32-convolutions-what-was-found-2026-12-21)): the tiled kernels' loads unfolded indices with divisions by constants that both NVIDIA compilers made slow, and checked bounds that most sizes do not need; a 1 × 1 convolution of stride 1 reads its image as a matrix, the others divide once a level, and the checks are left out where the tiles end with the sizes: ResNet-50's float32 step 43.4 ms on `"cuda"` and 42.8 on `"vulkan"` (49.0 and 47.5), PyTorch's 44.3, and GPT-2's float32 products 2 to 5% faster. Step 8 done (2026-12-21, [what was found](#step-8-gpt-2-small-in-bfloat16-what-was-found-2026-12-21)), by its rule: GPT-2's bfloat16 step was 87.7 ms on `"cuda"` beside PyTorch's 85.6; long sums on the matrix units split into chunks and `logSumExp` reading its groups once made it 86.1, 0.6% behind (`"vulkan"` 89.8); what is left is small and spread (the 768 × 768 weights' gradients, the optimizer, the dispatches). Step 9 done (2026-12-21, [what was found](#step-9-a-steps-large-inputs-what-was-found-2026-12-21)): a batch of one sample on the host is its values, not a copy, and a fed input's `reshape` runs on the device where all that reads it does, so a sample kept there is not read back; the graph networks train as fast as PyTorch or faster on the desktop backends (the GCN 1.35 ms a step on `"cuda"`, PyTorch's 1.50; the GAT 2.04, PyTorch's 3.92), from about six times its time. Step 10 done (2026-12-21, [what was found](#step-10-measured-again-what-was-found-2026-12-21)): the zoo and the large networks measured beside PyTorch again; the graph networks and the depthwise ones train at its pace or faster, ResNet-50 faster in both precisions, GPT-2 in bfloat16 within 1%; what is left is the 3 × 3 convolutions (Winograd, [faster than PyTorch's open question 3](2026-12-16-faster-than-pytorch.md#open-questions)), the float32 products and attention's gradient, and the recurrent layers' dispatches ([open question 2](#open-questions)).
**Date:** 2026-12-21
**Related:** [faster than PyTorch](2026-12-16-faster-than-pytorch.md) (the goal table; this plan is its next work, as [closing the gap](2026-12-17-closing-the-gap.md) and [the rest of the gap](2026-12-17-rest-of-the-gap.md) were), [the model zoo](2026-12-20-model-zoo.md) (the networks, their benchmark, the speed findings of its steps), [hardening the backends](2026-12-18-hardening-the-backends.md) (step 8: the regression of the convolutional benchmarks on `"cuda"`), `tests/bench/README.md`.

## Goal

The owner's first priority before the release is the desktop backends as close to PyTorch as they can be (`"vulkan"` and `"cuda"`), the second the web's (`"webgpu"`). The model zoo trained twenty published architectures beside PyTorch's own and timed each: in bfloat16 eleven of them train as fast as PyTorch or faster, but some families are several times slower in both precisions, and float32 is slower nearly everywhere. Those families are what a user porting a model meets first. The kernels they wait on are WGSL that `"webgpu"`, `"vulkan"` and `"cuda"` share, so making them faster serves both priorities at once.

**Done when** each part below has its training steps at PyTorch's speed or faster on `"cuda"` and `"vulkan"` (the zoo's benchmark and `large-clock.mjs` beside PyTorch the same hour), or has been measured and its outcome recorded here; and the zoo's tests still pass on every backend.

## Where it stands

**The zoo's benchmark** (`tests/bench/zoo/zoo.mjs`, the baselines of 2026-12-20 and 2026-12-21): a training step on the faster of `"cuda"` and `"vulkan"`, as a multiple of PyTorch's on CUDA (TF32 off in float32; autocast in bfloat16). Above 1, GradWeaver is slower:

| Network | float32 | bfloat16 | What its time waits on |
| --- | ---: | ---: | --- |
| GAT, GCN (Cora) | 6.2, 6.1 | 5.9, 5.2 | sums by index (`indexAdd.listed`: 89% of the GCN's step on `"cuda"`) |
| LSTM, GRU (200 steps) | 5.9, 5.2 | 4.0, 4.6 | the unrolled recurrent layers: many small kernels a step |
| ConvNeXt-Tiny | 4.4 | 7.3 | depthwise convolutions' kernel gradient (78% of its step) |
| EfficientNet-B0, MobileNetV3-Small | 3.5, 3.3 | 3.1, 2.3 | depthwise convolutions |
| DDPM's U-Net, the U-Net | 2.0, 1.8 | 1.0, 0.8 | float32 convolutions (8 TFLOPS on few channels) |
| BERT-base, DeiT-tiny | 1.33, 1.32 | 1.01, 1.32 | float32 products and attention; DeiT's attention of few tokens |
| GPT-2 small, SmolLM-135M, the translator | 1.17 to 1.18 | 0.59 to 0.69 | float32 products and attention |
| ResNet-18, the TCN, DQN, the MLP, the two towers | 0.08 to 1.13 | 0.09 to 1.03 | at PyTorch's speed or faster |

**The large networks in float32** (the [goal table](2026-12-16-faster-than-pytorch.md#goal)), by the clock the same hour, 2026-12-21 (`large-clock.mjs --precision none`; `large_reference.py --precision float32`, TF32 off, with and without `--guide`):

| | `"cuda"` | `"vulkan"` | PyTorch | PyTorch, its guide's settings |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16: a training step | 57.7 ms | 47.1 ms | 43.8 ms | 213.5 ms (channels last in float32) |
| its prediction | 16.8 ms | 14.5 ms | 14.5 ms | 23.9 ms |
| GPT-2 small, batch 4 of 1,024 tokens: a training step | 335.2 ms | 320.9 ms | 214.9 ms | 207.8 ms (AdamW fused) |
| its prediction | 92.0 ms | 839.8 ms (a slow phase of NVIDIA's driver) | 67.1 ms | 66.9 ms |

So GPT-2 small trains 1.5 to 1.6 times slower than PyTorch in float32, ResNet-50 1.07 times on `"vulkan"` and 1.32 on `"cuda"`, whose convolutions are slower than `"vulkan"`'s from the same kernels (see the regression below). GradWeaver's float32 products reach about half of what cuBLAS's do (step 1 of faster than PyTorch), its attention takes 2.2 times PyTorch's time. Mixed precision closed that gap on the matrix units; float32 keeps float32's arithmetic ([decision 2](2026-12-16-faster-than-pytorch.md#decisions)), so its kernels themselves must get faster.

**A regression.** Since the release was prepared (2026-12-16, `02b3a889`), the convolutional benchmarks on `"cuda"` got slower: `mnist-cnn` 0.81 ms a step to 1.01, `cifar10-cnn` 1.33 to 1.47 (`compare.mjs --devices gpu`, the hardening plan's step 8). The commit before the hardening (`65bea3ea`) is as slow, so the speed work of 2026-12-16 and 2026-12-17 brought it.

## How to measure, and what misleads

- **Beside PyTorch, the same hour.** The same commit measured 6 to 12% slower on 2026-12-20 than on the evening of 2026-12-17: only runs side by side compare (`zoo.mjs` runs both; `large-clock.mjs` beside `large_reference.py`).
- **The zoo's benchmark** times a training step as one `fit()` of many batches, the next loaded while one runs, as PyTorch's side is timed (`timing.mjs`), after 8 seconds of warm-up.
- **NVIDIA's Vulkan driver** stalls once a few seconds into a process and slows long kernels 8 to 25 times for seconds in long runs (the hardening plan's open question 7): a run that caught it is repeated, and GPT-2's runs on `"vulkan"` are short.
- **An old commit** is measured from a worktree of its own with its own `dist/`, back to back with the new one, alternating.

## Part 1: depthwise convolutions

A depthwise convolution (`groups` equal to the channels: MobileNet, EfficientNet, ConvNeXt) runs today on the kernels of any grouped convolution (`conv2d.direct`, `conv2dTranspose.direct`, `conv2dKernelGradient.direct` of `shaders/conv.js`): the tiled and split kernels take one group only. The kernel's gradient gives each of the kernel's elements (7 × 7 × 96 in ConvNeXt's first stage) one invocation, which adds over every position of the batch alone: a few thousand invocations, each with tens of thousands of terms. PyTorch's cuDNN has kernels of its own for depthwise convolutions.

1. **The kernel's gradient with split sums**: the positions divided among workgroups, each adding its part of every tap of a few channels (channels last: neighbouring invocations read neighbouring channels), and the parts added up, by the last workgroup to finish as split sums are on `"vulkan"` and `"cuda"` (the rest of the gap's step 1), in a second pass on `"webgpu"`.
2. **The forward and the input's gradient** with a tile of the image read once into workgroup memory for all of a channel's taps, where each output reads its taps from memory today.
3. **Measured kernel by kernel** at the shapes of ConvNeXt-Tiny, EfficientNet-B0 and MobileNetV3 (`tests/bench/kernels/depthwise.mjs` has the CPU's), beside PyTorch's.

## Part 2: sums by index

`indexAdd` and `scatterAdd` (a graph's messages summed at their nodes; an embedding's gradient) add along lists of each row's positions (`indexAddListedPasses`, `scatterAddListedPasses` of `shaders/gather.js` and `pick.js`). The lists are made by a pass where each row's invocation reads every index: rows times indices reads, 36 million for Cora's 2,708 nodes and 13,264 edges, each invocation reading all of them in turn.

1. **The lists in time linear in the indices**: the positions sorted by their row on the GPU, by a stable radix sort whose digits are as wide as the rows need (Cora's take two passes of eight bits), each row's slice then added in the order of its positions: the order of today's lists, so the same results. No atomic additions of floats ([decision 2](#decisions-proposed)).
2. **Measured** at the GCN's and GAT's shapes and at GPT-2's embedding gradient (50,257 rows, 4,096 indices), beside PyTorch's `index_add_` (deterministic) and the kernels of today.

A sort on the GPU is also what `sort` and `topK` need (the zoo's [open question 2](2026-12-20-model-zoo.md#open-questions)); this part builds it for the lists only ([open question 1](#open-questions)).

## Part 3: recurrent layers

A recurrent layer is unrolled when its graph is built (`src/layers/recurrent/recurrent.js`): the input's part of every gate is already one product for all steps, but each step adds its state's product, its gates' element-wise work and the slices and joins between them, forward and backward. The LSTM's 200 steps take 6.75 ms on `"cuda"` in float32 where cuDNN's take 1.15: 34 µs a step, about what a dozen small kernels cost.

1. **Measured first**: a step's kernels, their count and GPU time, and the gaps between them, on `"cuda"` and `"vulkan"`.
2. **Then what the measurement names**: the gates' element-wise work fused into the store of the state's product (the template's epilogues on `"vulkan"` and `"cuda"`), the slices of the projected input read in place, the weights' gradients of all steps in one product after the loop; a cell as one kernel if those do not reach cuDNN's pace ([open question 2](#open-questions)).

## Part 4: float32 products and attention

GPT-2 small's float32 products reach 16.5 TFLOPS, cuBLAS's 24.2 (68% of the RTX 3090's 35.6); its attention takes 2.2 times PyTorch's (step 1 of faster than PyTorch). The transformers of the zoo are 1.17 to 1.33 times PyTorch in float32.

1. **The template of products in float32** (faster than PyTorch's step 5 left it for 16-bit operands): a tile of results per invocation held in registers, operands read as vectors, workgroup memory in two stages so that loads overlap the sums, the following element-wise work in the store, as cuBLAS's SIMT kernels and CUTLASS's are built. On `"webgpu"` too, where WGSL allows it.
2. **Attention in float32 by tiles**: FlashAttention-2's division of the work (a block of queries a workgroup, the keys in tiles through workgroup memory, the softmax online), where an invocation takes one row of a head today; the backward pass recomputing the scores.

## Part 5: float32 convolutions

ResNet-50's float32 step is 1.2 to 1.5 times PyTorch's, the U-Nets' 1.8 to 2.0; on the first layers' few channels the convolutions reach 8 TFLOPS. The convolutions on the template of Part 4 (as the 16-bit ones are on the matrix units' template), and the layers of few channels measured apart: a kernel of their own, or their channels padded to a multiple of 4.

## Part 6: the regression on `"cuda"`

`mnist-cnn` and `cifar10-cnn` back to the release's speed on `"cuda"`: the commits between `02b3a889` and `65bea3ea` bisected (old commits measured back to back with the new one), then the cause fixed or, where it buys more elsewhere, its cost recorded.

## Part 7: GPT-2 small in bfloat16

Level with PyTorch on the evening of 2026-12-17 (81.5 ms against 81.4 to 81.6), and measured 6 to 12% slower on 2026-12-20, with the GPU slower that day too. Measured beside PyTorch again, then what remains of its gap: attention's forward pass (0.21 ms a call against PyTorch's) and its dropout (faster than PyTorch's steps 5 to 8 named them).

## Part 8: a step's large inputs (added by step 4)

The graph networks' steps by the clock are their one sample's, the whole graph (Cora's features: 15.5 MB) each step, where PyTorch's side keeps its batch on the GPU ([step 4](#step-4-sums-by-index-what-was-found-2026-12-21)):

1. **A batch of one sample, from the host**: stacked by a copy of the sample (`src/data/stack.js`, 2.5 ms a step for Cora), where its values could be taken as they are; then sent.
2. **A sample kept on the GPU** (a dataset's `cacheMemory`): an input whose first work shares its memory (a `reshape` that drops the batch of one) is placed on the host, as for an input fed from the host, so that the step reads the input back (15.5 MB) and sends it again: 5.6 ms a step where its kernels take 1.4.

## Steps

Each step is committed and pushed when it is done, with its findings here; the zoo's tests run on every backend before each commit that changes a kernel.

1. **Measured**: the large networks in float32 beside PyTorch the same hour; the zoo's slowest networks kernel by kernel on `"cuda"` (depthwise, graphs, recurrent); the regression confirmed back to back with `02b3a889`. **Done when** the numbers are in [Where it stands](#where-it-stands) and each part knows its kernels.
2. **Part 6**, the regression. **Done when** `mnist-cnn` and `cifar10-cnn` on `"cuda"` take the release's time again, measured back to back, or the cause is named and its trade recorded.
3. **Part 1**, depthwise convolutions. **Done when** ConvNeXt-Tiny, EfficientNet-B0 and MobileNetV3-Small train at PyTorch's speed or faster in both precisions, or their kernels are measured and the rest recorded.
4. **Part 2**, sums by index. **Done when** the GCN and the GAT train at PyTorch's speed or faster, or likewise.
5. **Part 3**, recurrent layers. **Done when** the LSTM and the GRU train within twice cuDNN's time, or likewise.
6. **Part 4**, float32 products and attention. **Done when** GPT-2 small's float32 step is under PyTorch's (TF32 off), or likewise.
7. **Part 5**, float32 convolutions. **Done when** ResNet-50's float32 step is under PyTorch's, or likewise.
8. **Part 7**, GPT-2 small in bfloat16. **Done when** its step is under PyTorch's the same hour, or likewise.
9. **Part 8**, a step's large inputs. **Done when** the graph networks, their sample kept on the GPU, train within 1.2 times their kernels' time, and a batch of one sample from the host is sent without a copy; or likewise.
10. **Measured again**: the zoo's benchmark and the large networks beside PyTorch; [faster than PyTorch](2026-12-16-faster-than-pytorch.md)'s goal table, the README's numbers and `tests/bench/README.md` brought up to date. **Done when** they are.

### Step 1: measured, what was found (2026-12-21)

The large networks in float32 are in [Where it stands](#where-it-stands). The zoo's slowest networks, kernel by kernel, by a benchmark of this step (`tests/bench/zoo/zoo-kernels.mjs`: a step's dispatches each timed by the device on `"cuda"`, grouped by kernel), each at its benchmark's batch:

| Network | float32: the step's GPU time, the kernel that waits most | bfloat16 |
| --- | --- | --- |
| ConvNeXt-Tiny, batch 64 | 993 ms; `conv2dKernelGradient.direct` 774 (78%), 18 dispatches of 43 ms | 580 ms; the same 432 (75%) |
| EfficientNet-B0, batch 64 | 294 ms; the same 201 (68%), 16 dispatches; element-wise work (`generated`, 519 dispatches) 33 (11%) | 187 ms; 113 (61%); element-wise 37 (20%) |
| MobileNetV3-Small, batch 128 | 112 ms; the same 72 (64%), 11 dispatches; element-wise 13 (11%) | 66 ms; 34 (52%); element-wise 13 (20%) |
| GCN, Cora | 7.00 ms; `indexAdd.listed` 6.36 (91%) | 7.05 ms; 6.36 (90%) |
| GAT, Cora | 19.9 ms; `indexAdd.listed` 18.6 (94%) | 20.0 ms; 18.7 (93%) |
| LSTM, 200 steps, batch 32 | `concat.copy` 1,000 dispatches and `slice.copy` 999: 57% of the dispatches' time; the products 25% | the copies 61% |
| GRU, likewise | `concat.copy` and `slice.copy` 1,402 each: 67% | 60% |
| The U-Net, batch 16 | 42.8 ms; the tiled convolutions 32 (75%: kernel gradient 12.1, forward 10.5, input gradient 9.4) | 16.1 ms, on the matrix units |
| DDPM's U-Net, batch 64 | 271 ms; the tiled convolutions 202 (75%: kernel gradient 72, forward with its bias 68, input gradient 61) | 103 ms |

What it says for each part:

- **Part 1** comes down to one kernel: the depthwise convolutions' kernel gradient is 52 to 78% of these networks' steps, their forward pass and input gradient 1 to 2%. Without it, ConvNeXt's float32 step would be about PyTorch's (226 ms), EfficientNet's and MobileNet's within 1.1 times. Their many small element-wise kernels (squeeze-and-excitation, swish) come next, 11 to 20%.
- **Part 2** too: `indexAdd.listed` is 90 to 94% of the graph networks' steps, the rest of them under 1 ms. Without it both would train faster than PyTorch.
- **Part 3** is copies more than arithmetic: five slices and joins a time step, and the products a quarter of the time. `"cuda"`'s events overstate small kernels (these dispatches add up to 36 ms where the step takes 6.75 by the clock), so the shares are indicative; `"vulkan"`'s timestamps measure them in step 5.
- **Part 5**: the float32 convolutions are three quarters of the U-Nets' steps, in about equal parts forward, input gradient and kernel gradient.
- **Part 6, the regression, confirmed** (`train.mjs mnist-cnn cifar10-cnn --runs 5`, the release's commit `02b3a889` from a worktree of its own with its `dist/`, and this one, alternating, twice): `mnist-cnn` on `"cuda"` 0.85 and 0.82 ms a step at the release, 0.98 and 0.98 now (18% slower); `cifar10-cnn` 1.35 and 1.36, now 1.47 and 1.46 (8%); on `"vulkan"` 2 to 3% (0.83 to 0.85, 1.33 to 1.36). The planned peak memory of a step grew too, 70.8 MB to 75.6 and 107.2 to 113.9. Mostly `"cuda"`'s, so most likely a kernel the work of 2026-12-16 and 2026-12-17 made, which `"cuda"` runs slower than `"vulkan"`, or a launch more a step; step 2 bisects.

### Step 2: the regression, what was found (2026-12-21)

- **Bisected** (`git bisect run` over the 56 commits between the release and the hardening, `mnist-cnn` on `"cuda"`, good under 0.91 ms): `f284723e`, "divisions by constants as shifts, masks and multiplies" in the writer of PTX, took it from 0.87 ms to 0.97. Its parent and the commits before it take 0.87, where the release took 0.82 to 0.85: a part of the rest is the planned memory's (above), not measured further.
- **The kernels it slowed** (`webgpu-profile.mjs mnist-cnn --train --backend cuda`, the commit and its parent): the tiled convolutions of float32, whose loops divide indices by the image's width and the channels: the input's gradient 0.194 ms a step to 0.240, the kernel's 0.170 to 0.200, the forward pass with its bias 0.117 to 0.157. The commit had measured ResNet-50's bfloat16 `conv2d` alone, 5.4 ms to 3.5.
- **Three ways measured** (alternating, twice each; `mnist-cnn`'s tiled convolutions, and ResNet-50's bfloat16 ones by `large-clock.mjs --kernels`): (A) the commit's, a shift or a mask by a power of two and Granlund and Montgomery's multiply-high of five instructions by any other constant: 0.241 to 0.247, 0.200, 0.158 to 0.163 ms, ResNet-50's 3.22 to 3.42, 3.22 to 3.41 and 3.74 to 3.91; (B) a power of two as (A), any other constant left to `ptxas` as an immediate: 0.184 to 0.189, 0.163 to 0.165, 0.110 to 0.121, ResNet-50's 3.42, 3.48 and 3.79 to 3.80, its step's GPU time the least of the three (25.5 ms against 26.7 to 27.5); (C) libdivide's choice, a multiply-high of two instructions where its magic number fits 32 bits (72% of the divisors to 20,000, checked exact), (A)'s five elsewhere: between the two, and one of ResNet-50's runs 5.92 ms in the kernel gradient. So `ptxas` divides by an immediate that is no power of two better than either sequence written here (it was the power of two, `% 256`, that it had made a general division): (B) it is.
- **With (B), against the release** (`train.mjs`, alternating, twice): `mnist-cnn` on `"cuda"` 0.88 and 0.87 ms a step (the release's commit 0.83 and 0.82; before the fix 0.98), `cifar10-cnn` 1.43 and 1.42 (1.37 and 1.36; 1.47); on `"vulkan"` 0.85 (0.83) and 1.36 to 1.37 (1.33). The zoo passes on every backend (95 of 95). What is left, 4 to 6% on `"cuda"` and 2 to 3% on `"vulkan"`, came before `f284723e`, with the planned memory's 7%: bisected next.
- **The rest, bisected by the planned memory** (exact, where times are not; each step's time printed beside it): `51978cd9`, max pooling and its gradient as kernels of their own (for ResNet-50, whose pooling took 3.5 ms of a step as its decomposition), took `mnist-cnn` from 70.8 MB and 0.83 ms to 75.4 MB and 0.88. Its gradient keeps each window's share in scratch memory in a pass of its own, then adds each element's: what overlapping windows need (ResNet-50's 3 × 3 of stride 2), but `mnist-cnn`'s 2 × 2 of stride 2 put each element in one window at most. There `maxPoolGrad` now takes one pass without scratch memory, each element working out its window's share with the same arithmetic, so the same values; a conformance case of windows apart, padded, on the edge values, runs on every backend.
- **Done** (`train.mjs`, the release's commit beside it, alternating, twice): `mnist-cnn` 0.85 ms a step on `"cuda"` (the release 0.83 to 0.86), 0.82 on `"vulkan"` (0.82 to 0.84); `cifar10-cnn` 1.39 (1.38) and 1.32 (1.34); the planned memory 71.0 MB (70.8). The zoo's networks of max pooling (ResNet-18, the U-Net) pass on every backend.

### Step 3: depthwise convolutions, what was found (2026-12-21)

- **The kernel gradient as partial sums** (`src/backend/webgpu/shaders/depthwise.js`, `conv2dKernelGradient.depthwise`, chosen where each group has one input channel and the taps are at most 64): a workgroup takes a block of up to 32 neighbouring output channels and a chunk of the positions, its invocations each a channel and a lane of the chunk, with a sum of each tap held in registers (the taps' loop unrolled: 49 of ConvNeXt's 7 × 7); the chunks are as many as make 4 times the device's parallel workgroups, at least 32 positions a lane; a second pass adds each kernel element's partial sums in a fixed order. In two passes on every backend: the one pass of split sums would save a dispatch of microseconds. A case of its own, on `"webgpu"`, `"vulkan"` and `"cuda"`, forces it at strides, dilations, pads, multipliers, 7 × 7 taps, channels in two blocks and many positions, in float32 and float16, beside the device's choice.
- **The steps' GPU time** (`zoo-kernels.mjs`, `"cuda"`): ConvNeXt-Tiny 993 ms to 237 in float32 and 580 to 163 in bfloat16, EfficientNet-B0 294 to 92 and 187 to 78, MobileNetV3-Small 112 to 40 and 66 to 38. The kernel itself takes 4.7 ms of EfficientNet's bfloat16 step, where it took 113.
- **Beside PyTorch** (`zoo.mjs`, the same hour; `tests/bench/baselines/2026-12-21-zoo-depthwise.json`, the table in `tests/bench/README.md`): in float32 the three train at PyTorch's pace, 0.86 to 1.11 times its speed on `"cuda"`, `"vulkan"` and `"webgpu"` (from 0.23 to 0.30); in bfloat16 EfficientNet and MobileNet at 0.81 to 0.97 on `"cuda"` and `"vulkan"` (from 0.32 and 0.43), ConvNeXt at 0.50 and 0.64 (from 0.14). The zoo's tests of the three pass on every backend.
- **What is left is other kernels'**: ConvNeXt's layer normalizations' gradient (`normalizeGrad.groups`, 29 ms of its bfloat16 step's GPU time) and its MLP's products; EfficientNet's and MobileNet's element-wise work, 519 to 613 small dispatches, 36 to 46% of their GPU time (squeeze-and-excitation, swish), for fusion. Recorded here; the products are Part 4's, the rest for a step of its own if this plan's goal asks for it.

### Step 4: sums by index, what was found (2026-12-21)

- **The lists by a radix sort** (`src/backend/webgpu/shaders/index-lists.js`, which `scatterAdd.listed` and `indexAdd.listed` share): the rows' first positions cleared; a digit of 8 bits at a time, each block of 256 positions counts its digits and ranks its positions by reading the block's digits from workgroup memory (no atomics), the counts are added up into offsets by one workgroup, and the positions placed, stably; then a pass links each position to the next of its row. The lists are those the pass of an invocation per row made, so the sums are added in the same order, bit for bit: the cases that compare the listed kernels with the direct ones (300 rows, two digits; 700 positions, three blocks; bad indices; a row named often) pass on `"webgpu"`, `"vulkan"` and `"cuda"`, as does the conformance sweep, and the zoo passes on every backend (95 of 95).
- **The kernels' time** (`zoo-kernels.mjs`, `"cuda"`): `indexAdd.listed` in the GCN's step 6.36 ms to 0.53, in the GAT's 18.6 to 1.44; the steps' GPU time 7.0 ms to 1.39 and 19.9 to 2.88, where PyTorch's whole steps take 1.28 and 2.65. GPT-2's embedding gradient (`scatterAdd` of 4,096 rows of 768 into 50,257; `large-kernels.mjs`, `"webgpu"`) from 0.6 ms to under the benchmark's resolution, and of 16,384 rows from 1.6 to 0.10.
- **By the clock** (`zoo.mjs`, the same hour), the steps' time is their data's: the GCN 7.5 ms a step on `"cuda"` (PyTorch's 1.28), the GAT 7.8 (2.65); their predictions 0.54 to 1.67 times PyTorch's speed. A step's one sample is the whole graph, Cora's features 15.5 MB, which the benchmark loads and sends each step and PyTorch keeps on the GPU. Of the host's time a step, the stacking copy of the one sample took 2.5 ms (a CPU profile), the sending most of the rest. Kept on the GPU by the dataset's `cacheMemory`, the step still took 5.6 ms: the device's reads and writes, wrapped, show the step reading its 15.5 MB of features back and sending them again, since the `reshape` that drops the batch of one is placed on the host, as for an input fed from there. Neither is the sums': recorded as [Part 8](#part-8-a-steps-large-inputs-added-by-step-4), a step of its own (step 9).

### Step 5: recurrent layers, what was found (2026-12-21)

- **Measured on `"vulkan"`** (its timestamps; `zoo-kernels.mjs`): the LSTM's training step is 3,424 dispatches and 5.06 ms of GPU, 3,222 of the dispatches under 5 µs; by the clock 11.2 ms. Its joins were 1,000 of them: `concat` made a dispatch of each input (200 time steps joined, 200 dispatches), binding two buffers at a time. The slices along the steps were 999 more, the products of each time step 600, its element-wise work 816. So the recurrent layers wait on the count of dispatches, about a dozen a time step, not on copies of whole tensors.
- **A concat joins 7 inputs a dispatch** (`concatPasses()` of `shaders/shape.js`): with the result, the 8 storage buffers any WebGPU device's shader stage has; an invocation finds its input by the elements before it, an empty input left out. A conformance case of 16 inputs, empty ones among them, runs on every backend. The LSTM's step 3,424 dispatches to 2,653 (GPU 5.06 ms to 4.27), the GRU's 4,040 to 3,068 (5.03 to 3.93).
- **Beside PyTorch** (`zoo.mjs`, `tests/bench/baselines/2026-12-21-zoo-recurrent.json`): the LSTM's float32 step 5.70 ms on `"cuda"` (6.75 before), 8.14 on `"vulkan"` (11.18), 12.5 on `"webgpu"` (15.7), the GRU's alike; cuDNN's 1.46. Still 4 to 6 times on the desktop backends.
- **What is left is a dozen dispatches a time step.** Halving cuDNN's distance asks for a time step in one or two dispatches: a recurrent cell as an op, its decomposition the reference and a fused kernel on the GPUs ([open question 2](#open-questions)), which is a new op, the owner's to decide; or slices that share their memory (a value that is a part of another's buffer, which the runtime's plans do not have: only a `reshape` shares memory today). Recorded here.
- **Found beside it**: the WGSL compiler of `"vulkan"` and `"cuda"` took a division by a constant 0 (`j / 0u`), which WGSL forbids and Dawn refused (a concat's empty input, before it was left out).

### Step 6: float32 products and attention, what was found (2026-12-21)

- **Where GPT-2 small's float32 step goes** (`large-profile.mjs gpt2 --backend cuda`; the run on `"vulkan"` fell into a slow phase of NVIDIA's driver, 5 s a step, and was set aside): 340 ms of GPU, of it the products 199 ms (15.3 TFLOPS, 43% of the peak), attention 107 (its gradient, `attentionGrad.rows`, 88; its forward 19), the rest 34. PyTorch's step takes 215 ms.
- **The products one at a time** (`large-products.mjs gpt2`): together 202 ms on `"vulkan"` and 212 on `"cuda"` (14 to 15 TFLOPS), PyTorch's 153 (19.9); the widest gaps the MLP's weight gradients, 1.38 ms against 0.78 (12 of each), the others 1.1 to 1.4 times.
- **The products' loads a step ahead, measured and not kept**: each invocation loading the next step's values into registers while the step is summed (the same workgroup memory, which `"webgpu"`'s 16 KB keep from doubling) left every case's TFLOPS as it was (all of them 200.6 ms on `"vulkan"`, 219.1 on `"cuda"`): the compilers start the loads early already, or the products wait on something else, their workgroup memory's reads or their loops' instructions, which a profiler of the GPU's counters (Nsight Compute) would tell. So the products' kernel is for a step that measures with one.
- **The attention gradient as its decomposition** (products on the tiled kernel, the softmax's gradient between), measured by declining the row kernel: GPT-2's step 340 ms to 318 at its 1,024 tokens, the zoo's transformers (128 to 256 tokens: BERT, DeiT, GPT-2's and SmolLM's windows, the translator) within 1% either way, the forward as its decomposition slower (a prediction 94 ms to 105). Not kept: the compiler keeps a composite op only for a kernel of all its shapes, so a size where the decomposition pays cannot be chosen alone, and the decomposition holds the scores of a layer (200 MB at GPT-2's size, gigabytes at larger batches) where the row kernel holds a few statistics.
- **So, by its rule, measured and recorded**: the float32 gap is the products' (1.3 to 1.4 times cuBLAS's time) and, from a context of about 1,000 tokens, the attention gradient's (2 TFLOPS: an invocation a row, each value read from workgroup memory used about once, where the products use each 4 to 8 times). Their fixes are a step each of their own: the products' kernel with a GPU profiler, and attention's gradient divided as FlashAttention-2 divides it (a block of keys a workgroup, the scores of a block of queries in registers, without atomic additions: the query's gradient in a pass of its own).

### Step 7: float32 convolutions, what was found (2026-12-21)

- **Where ResNet-50's float32 step went** (batch 16, the same hour; `large-profile.mjs`, `large_profile_reference.py`): on `"vulkan"` 44.4 ms of GPU, PyTorch's 43.7, of which the convolutions 31.8 against 27.7 and the rest (normalization, element-wise work, the optimizer) 12.5 against 15.0. One at a time (`large-products.mjs`) the step's convolutions took 34.2 ms on `"vulkan"`, 37.3 on `"cuda"`, 27.5 in PyTorch: the 3 × 3 ones of stride 1 13.2 ms against cuDNN's 7.0 (Winograd, and gradient engines of its own: 20 to 31 nominal TFLOPS), the 1 × 1 ones level with PyTorch's on `"vulkan"` and their kernel gradients 1.4 times as long on `"cuda"`, from the same kernels.
- **What the loads cost** (`ptxas -v` and the SASS of `cuobjdump`, Triton's in WSL, beside a bound: every image read made a plain one, wrong values from the same tiles): a step of 16 along the sum issued 446 to 575 instructions for its 256 multiply-adds, most of them unfolding indices. `ptxas` divides by a constant that is no power of two through a reciprocal it works out at run time, at times inside the loop (the 1 × 1 kernel gradient's of 14, 196 and 1 at every step), and NVIDIA's Vulkan compiler paid about as much: the divisors made powers of two, the reads the same, took the step's convolutions from 32.9 ms to 30.4 on `"vulkan"`, the bound 29.4.
- **Kept, each measured on both backends** (the step's convolutions one at a time):
  1. A 1 × 1 convolution of stride 1 without padding (98 of the step's 161) reads its image as the matrix it is: 37.3 ms to 34.5 on `"cuda"`, 34.2 to 32.8 on `"vulkan"`.
  2. The others unfold indices with one division a level, the remainder by a multiplication (the compilers had divided again for each), work out what a row of the product needs once a tile (the template's `rowA`; alone no faster, both compilers had hoisted it), read the image's padding as 0 without a branch, and the kernel gradient reads its image at one position a step (four before: 0.2 ms faster on `"cuda"`, as much slower on `"vulkan"`): 32.8 to 31.6 on `"vulkan"`, 34.5 to 33.9 on `"cuda"`.
  3. The template's loads and stores check no bounds where the tiles end where every dimension ends, as most networks' sizes have it: 31.6 to 29.1 on `"vulkan"`, 33.9 to 32.0 on `"cuda"`; GPT-2's float32 products one at a time from 203.3 ms to 199.5 on `"vulkan"` and from 216.4 and 220.2 to 205.9 and 208.5 on `"cuda"`, alternating with the commit before. Checked along the dimensions that need it alone, its products of the vocabulary (50,257 columns, blocks of 8 × 8) took 15% longer on `"vulkan"`, so a product with a dimension that its tiles pass checks every bound, as before.
- **`"webgpu"`** (`webgpu-profile.mjs cifar10-cnn --train`, its timestamps, alternating with the commit before): a training step's GPU time 1.29 and 1.31 ms to 1.24 and 1.25, each convolution's kernel as fast or faster.
- **By the clock** (`large-clock.mjs --precision none` beside `large_reference.py --precision float32`, the same hour): ResNet-50's float32 training step 43.4 ms on `"cuda"` and 42.8 on `"vulkan"` (49.0 and 47.5 before), PyTorch's 44.3 to 44.5; a prediction 12.6 ms on both (13.4 and 14.4), PyTorch's 14.7. Done by its rule.
- **The zoo's networks of convolutions** (`zoo.mjs`, float32, `tests/bench/baselines/2026-12-21-zoo-convolutions.json`): ResNet-18 trains in 0.68 to 0.74 times PyTorch's time, the TCN in 0.29 to 0.33; the U-Net and DDPM's U-Net in 1.6 to 1.7 times (1.8 and 2.0 in [Where it stands](#where-it-stands)), three quarters of their GPU time in the tiled 3 × 3 convolutions.
- **What is left**: the 3 × 3 convolutions, 10.6 ms on `"vulkan"` and 11.7 on `"cuda"` against cuDNN's 7.0 (Winograd is [faster than PyTorch's open question 3](2026-12-16-faster-than-pytorch.md#open-questions), the owner's), and the template's own pace, 14 TFLOPS with the loads made trivial, which the products' step of its own ([step 6](#step-6-float32-products-and-attention-what-was-found-2026-12-21)) would raise.

### Step 8: GPT-2 small in bfloat16, what was found (2026-12-21)

- **Beside PyTorch the same hour** (`large-clock.mjs gpt2` beside `large_reference.py --precision bf16 --guide`, batch 4 of 1,024 tokens): a training step 87.7 ms on `"cuda"` and 91.2 on `"vulkan"`, PyTorch's 85.6 (93.4 without its guide's fused AdamW); a prediction 25.0 and 27.2 ms, PyTorch's 24.5.
- **Where the step goes** (`large-profile.mjs --backend cuda`, its dispatches by layer; `large_profile_reference.py`): attention (its gradient 6.9 ms, its forward 1.9), the normalizations and the optimizer level with PyTorch's or faster. The products one at a time (`large-products.mjs --precision bfloat16`): 61.0 ms on `"cuda"` against 52.6, most of it one product, the scores' gradient into the last layer's input, a sum of 50,257 terms in one pass: 13.8 ms against cuBLAS's 5.8 (in the step, where its operand is transposed first, 6.0 ms). The 48 weights' gradients of 768 × 768 took 0.096 ms each against 0.073 (1.2 ms a step); the attention's projections and the MLP's second product 1.6 and 1.5 ms a step less than PyTorch's; the rest level.
- **Kept**:
  1. A sum of more than 8,192 terms on the matrix units is split into chunks of at most as many, as the float32 products' are (`LONGEST` of `kernels/matrix-passes.js`): that product 13.8 ms to 8.2 alone on `"cuda"` (10.7 to 8.3 on `"vulkan"`), 6.0 to 5.2 in the step.
  2. `logSumExp` of long groups reads each group once, an online sum of the exps as FlashAttention's softmax keeps it, NaN and +Infinity kept beside it: GPT-2's loss took 2.1 ms of the step in two walks over its 823 MB of float32 scores, and takes 1.1. A conformance case has long rows of each kind (finite values whose exps overflow unshifted, with -Infinity among them; with +Infinity; with NaN; -Infinity alone).
- **By the clock**, the same hour: a training step 86.1 ms on `"cuda"` and 89.8 on `"vulkan"`, PyTorch's 85.6: 0.6% behind on `"cuda"`, 4.9% on `"vulkan"`, whose 1,133 dispatches wait on barriers where `"cuda"` launches one graph; a prediction 25.0 and 27.0 ms, PyTorch's 24.5.
- **What is left**, measured and recorded by the step's rule: the 768 × 768 weights' gradients (the matrix units' template: tiles of 64 × 128 make 72 of them, split in 3, at 50 TFLOPS against cuBLAS's 66), the optimizer (4.9 ms in 65 dispatches, fused AdamW's 4.2 in one) and the 300 dispatches more than PyTorch's 830.

### Step 9: a step's large inputs, what was found (2026-12-21)

- **Two causes, both the inputs'** (the graph networks' one sample, all of Cora: 15.5 MB of features): a batch of one sample from the host was stacked by a copy of it (`src/data/stack.js`, 2.5 ms a step), and the `reshape` that drops the batch of one ran on the host, as placement keeps whatever shares an input's memory where the input is, and it takes every fed input for one on the host: a sample kept on the GPU was read back for it and sent again.
- **Kept**: a batch of one sample on the host is the sample's values as they are, which nothing changes (a test that the batch holds the sample's array, and that its dispose leaves it, epoch after epoch); and placement sends a fed input's `reshape` to the device where everything that reads it runs there and it is not fetched (`passthroughsOfInputs()` of `src/core/compiler/placement.js`, with a test): the input is then sent as its value would have been, and one fed on the device stays there.
- **Measured** (a scratch script beside `zoo.mjs`, alternating with the commit before): the GCN's step 7.5 ms to 1.36 on `"cuda"` with its sample made on the host each step, 7.5 to 1.32 kept on the GPU; the GAT's 7.9 to 2.04 and 8.1 to 2.07; on `"vulkan"` 5.8 to 1.50 and 1.54, 6.0 to 2.43 and 2.47.
- **Beside PyTorch the same hour** (`zoo.mjs gcn gat`, `tests/bench/baselines/2026-12-21-zoo-graphs.json`): in float32 the GCN 1.35 ms a step on `"cuda"` (PyTorch's 1.50), 1.50 on `"vulkan"`, 2.35 on `"webgpu"`; the GAT 2.04, 2.44 and 2.67 (PyTorch's 3.92): from about six times PyTorch's time to as fast or faster, but the GCN on `"webgpu"`. In bfloat16 1.23 and 1.99 ms on `"cuda"` (PyTorch's 1.64 and 3.03).
- **By the rule**: on `"cuda"` the steps are within their kernels' time (the GCN's 1.26 ms of GPU, `zoo-kernels.mjs`; the GAT's 2.94), and a batch of one sample from the host is sent without a copy. On `"vulkan"` the steps take 2 to 3 times their kernels' 0.54 and 1.28 ms: of their 73 and 195 dispatches, 62 and 160 run under 5 µs, and the barriers between them are the rest, the backend's own cost a dispatch, not the inputs'.

### Step 10: measured again, what was found (2026-12-21)

- **The zoo's benchmark** (`zoo.mjs --backends cuda,vulkan,webgpu`, every network in both precisions beside PyTorch the same hour, `tests/bench/baselines/2026-12-21-zoo-gaps.json`): a training step on the faster of `"cuda"` and `"vulkan"`, as a multiple of PyTorch's (above 1, GradWeaver is slower), beside [where it stood](#where-it-stands):

  | Network | float32 | bfloat16 | Before (float32; bfloat16) |
  | --- | ---: | ---: | --- |
  | GAT, GCN (Cora) | 0.76, 0.89 | 0.68, 0.78 | 6.2, 6.1; 5.9, 5.2 |
  | LSTM, GRU (200 steps) | 5.0, 5.0 | 4.4, 5.3 | 5.9, 5.2; 4.0, 4.6 |
  | ConvNeXt-Tiny | 0.88 | 1.53 | 4.4; 7.3 |
  | EfficientNet-B0, MobileNetV3-Small | 0.98, 1.09 | 1.10, 1.02 | 3.5, 3.3; 3.1, 2.3 |
  | DDPM's U-Net, the U-Net | 1.59, 1.61 | 1.01, 0.84 | 2.0, 1.8; 1.0, 0.8 |
  | BERT-base, DeiT-tiny | 1.31, 1.26 | 1.00, 1.32 | 1.33, 1.32; 1.01, 1.32 |
  | GPT-2 small, SmolLM-135M, the translator | 1.17, 1.14, 0.92 | 0.63, 0.64, 0.42 | 1.17 to 1.18; 0.59 to 0.69 |
  | ResNet-18, the TCN, DQN, the MLP, the two towers | 0.68, 0.25, 0.19, 0.94, 0.85 | 0.32, 0.14, 0.15, 0.79, 0.61 | 0.08 to 1.13; 0.09 to 1.03 |

  So the families of Parts 1 and 2 train at PyTorch's pace or faster but ConvNeXt in bfloat16 (1.5 times, its other kernels'); the U-Nets and the transformers in float32 wait on the 3 × 3 convolutions and the products (what Parts 4 and 5 left); the recurrent layers on their many small dispatches ([open question 2](#open-questions)).
- **The large networks** (`large-clock.mjs` beside `large_reference.py`, the same hour; [faster than PyTorch](2026-12-16-faster-than-pytorch.md)'s goal table brought up to date): ResNet-50's float32 step 42.7 ms on `"cuda"` and 42.2 on `"vulkan"`, PyTorch's 43.6; its bfloat16 step 21.0 and 20.8, PyTorch's 25.5 (its guide's settings); its predictions 12.4 and 12.3 ms (14.4), in bfloat16 5.4 and 5.6 (6.5). GPT-2 small's bfloat16 step 85.3 and 88.8, PyTorch's 84.5; its float32 step 327.6 on `"cuda"`, PyTorch's 207.2.
- **GPT-2's float32 training on `"vulkan"` lost its device** on the RTX 3090 that afternoon (`VK_ERROR_DEVICE_LOST`): in `large-clock.mjs` 36 to 44 s into each run, about where its prediction's shaders are new, and in `large-profile.mjs`, at every commit back to step 1's, whose run had measured 320.9 ms that morning. `large.mjs` trains it at batches 1, 2 and 4 (312 ms a step at 4), a barrier before every command did not keep the device (no race between dispatches), and lavapipe in WSL runs the same fit and prediction to their end without a fault. So NVIDIA's driver, not a kernel: a dispatch past Windows' limit in one of its slow phases or a new shader's first run ([hardening's open question 7](2026-12-18-hardening-the-backends.md#open-questions)). Not run again on the RTX 3090, where each lost device resets the display.
- **The README** holds no numbers of these networks; the goal table and `tests/bench/README.md` hold them.

## Decisions (proposed)

1. **The CPU's results stay bit for bit**: the compiled step and the interpreter agree, and a layer whose graph changes (Part 3) gives the values it gave; a GPU's agree within float32's precision.
2. **Results the same from run to run**: no atomic additions of floats (as the rest of the gap's decision 2); integer atomics, whose sums are exact, may count.
3. **The kernels are WGSL that `"webgpu"`, `"vulkan"` and `"cuda"` share**, as [faster than PyTorch's decision 1](2026-12-16-faster-than-pytorch.md#decisions) has it: a path for one backend alone only where the shared one has been measured and does not reach.
4. **Measured beside PyTorch the same hour**, and every change of a kernel against the kernel it replaces, back to back.
5. **The zoo is the safety net**: its tests on every backend before each commit that changes a kernel, beside the conformance sweep and the GPU cases.

## Open questions

1. **`sort` and `topK` as ops** on the radix sort of Part 2: here, or in a plan of their own with beam search? **Answered** by step 10 of [porting PyTorch models](2026-12-25-porting-pytorch-models.md#steps) (2026-12-26): `argSort`, `sort`, `argTopK` and `topK` are ops, a bitonic sort on the GPUs; beam search came after, in [a plan of its own](2026-12-30-beam-search.md) (done 2026-12-30).
2. **A recurrent cell as one op** (its decomposition the reference, a fused kernel on the GPUs), or a whole sequence in one dispatch where its state fits a workgroup, if Part 3's fusions do not reach cuDNN's pace. **Answered** by [recurrent layers as one op](2026-12-23-recurrent-layers-as-one-op.md) (done 2026-12-24): an LSTM's and a GRU's whole sequence as one op on the GPUs.
3. **TF32 as an option** ([faster than PyTorch's open question 1](2026-12-16-faster-than-pytorch.md#open-questions)): the float32 rows here keep float32's arithmetic, as PyTorch's do with TF32 off.

## Risks

- **Float32 products are where libraries spend years**: Part 4 may stop short of cuBLAS; its condition then is the measurement and what is left, recorded.
- **A shared kernel tuned for one GPU** may lose elsewhere: `"webgpu"` in browsers and lavapipe run it too, so each change is measured on `"webgpu"` here and checked on lavapipe.
