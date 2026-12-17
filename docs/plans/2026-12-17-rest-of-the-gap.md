# Plan: The rest of the gap to PyTorch (fewer kernels, attention in registers, GPT-2's products)

**Status:** in progress: the owner asked on 2026-12-17 for what is left summarised in a plan that another session can continue, and the same day to go on with the recommendation, Part 1's item 1. Done: step 1 (2026-12-17, [what was found](#step-1-split-sums-in-one-pass-what-was-found-2026-12-17)): split sums in one pass on `"vulkan"` (on `"cuda"` the variance's), ResNet-50's bfloat16 step 21.67 ms to 21.14 on `"vulkan"`, 21.36 to 21.15 on `"cuda"`; the products' added pass measured and left. Step 2 (2026-12-17): the optimizer in one kernel measured, worth about 0.07 ms, not built; small units merged across shapes tried and not kept. Step 3 (2026-12-17): a batch normalization's mean and variance in one kernel, ResNet-50's step 21.18 ms to 20.55 on `"cuda"` and 21.26 to 20.44 on `"vulkan"`, under Part 1's 21 ms. Next: step 4, Part 3's measurements of GPT-2's products. It continues [closing the gap](done/2026-12-17-closing-the-gap.md), finished the same day, whose record holds every change, its measurement and what did not work; and [faster than PyTorch](2026-12-16-faster-than-pytorch.md), whose goal and decisions stand. The first step of each part is a measurement.
**Date:** 2026-12-17
**Related:** [closing the gap](done/2026-12-17-closing-the-gap.md) (what was done, what did not work, with numbers), [faster than PyTorch](2026-12-16-faster-than-pytorch.md) (the goal table), [8-bit products](2026-12-17-int8-products.md) (stopped after its measurement; what would reopen it), [the CUDA backend](2026-12-15-cuda-backend.md), [the Vulkan backend](2026-12-15-vulkan-backend.md), `tests/bench/README.md`.

## Goal

A training step of ResNet-50 and of GPT-2 small in bfloat16 faster than PyTorch's on the RTX 3090, on `"cuda"` and `"vulkan"`, as [faster than PyTorch](2026-12-16-faster-than-pytorch.md) states it; the predictions are faster already and must stay so. **Done when** both steps are under PyTorch's by `tests/bench/large/large-clock.mjs`, or each part below has been measured and its outcome recorded here.

## Where it stands

By the clock (`node tests/bench/large/large-clock.mjs`, 2026-12-17; PyTorch 2.14.1 eager, bfloat16 by autocast with its tuning guide's settings, `large_reference.py --precision bf16 --guide`):

| Workload, bfloat16 | `"cuda"` | `"vulkan"` | PyTorch | Ours slower by |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16, a training step | 22.6 ms | 22.8 | 19.9 | 14% |
| ResNet-50, a prediction | 5.35 | 5.66 | 6.4 (an evaluation) | faster |
| GPT-2 small, batch 4 × 1,024, a training step | 90.3 | 91.9 | 81.5 | 11% |
| GPT-2 small, a prediction | 25.9 | 27.3 | 26.5 (an evaluation) | faster on `"cuda"` |

Where the GPU's time goes (ours: `large-profile.mjs --backend vulkan --precision bfloat16`, Vulkan's timestamps; PyTorch's: `large_profile_reference.py --precision bf16 --guide`, whose sums run 8% over its clock):

- **ResNet-50**: 19.4 ms of GPU over 1,045 kernels (convolutions 8.4, element-wise work 7.4, reductions 3.7) against PyTorch's 19.5 over 872 (convolutions 8.6, batch normalization and element-wise work 9.2, the optimizer 0.8). The GPU's time is level: **the gap is the time between kernels**, some 3.4 ms (22.8 ms by the clock, 19.4 of GPU). Of the 1,045 kernels, 572 take under 5 µs: 210 element-wise ones of a layer's channels and the optimizer's, 204 second passes of batch normalization's statistics (`reduceWidened`), 101 second passes of the reductions of work (`reduceSum.ofFused`), 34 of the kernels' gradients' split sums (`large-clock.mjs --kernels`).
- **GPT-2 small**: 89.7 ms over 1,125 kernels (products with the work they finish 56.7, element-wise work 14.9, attention 11.0, reductions and normalization about 7) against PyTorch's 87.8 over 830 (products 48.8, element-wise work 13.2, attention 8.9, reductions 5.3, the optimizer 4.1, normalization 3.3). **The gap is the products and attention**: attention's forward 1.96 ms, its gradient's three passes 1.18 (statistics), 2.45 (the query's gradient) and 5.08 (the key's and the value's) against PyTorch's one kernel of 7.13; the products run at 65 to 80 TFLOPS alone at GPT-2's shapes but slower in the model.

## What closing the gap did (2026-12-17), in brief

Each with its files; [its record](done/2026-12-17-closing-the-gap.md) has the numbers.

- A bfloat16 batch normalization's statistics read its 16 bits (`reduceWidened`, `ops/rewrites.js`), and its gradient works x̂ out again (`graph.recompute()`).
- Products finished by the element-wise work after them (`core/compiler/epilogues.js`, `backend/vulkan/kernels/finished-products.js`), and element-wise work before a reshape (`core/compiler/program/reshapes.js`): GPT-2 95.6 to 90.0 ms.
- Reductions that read through the element-wise work before them, between two fusions (`core/compiler/prologues.js`, `backend/vulkan/kernels/reduction-prologues.js`), recomputed work joining any group of the backward pass (`fusion.js`), and fusion passing over `dim`.
- Small fused units of one shape merged (`core/compiler/siblings.js`): ResNet-50 1,377 kernels to 1,072.
- Convolutions: a tile of 128 × 64 for results at most 64 wide (`tileShapeOf()`, `matrix-template.js`), strided transposes by phases (`conv-phases-matrices.js`), images of 3 channels on the matrix units (`conv-words.js`), fewer split sums (`matrix-passes.js`): ResNet-50 25.1 to 22.6 ms, its convolutions level with PyTorch's.
- Measured and not kept: 8-bit integer products (2.0 to 2.5 times bfloat16 alone, 1.35 to 1.95 with their quantization), stages filled by `cp.async` (7 to 20% slower), Q, K and V as one product (about 1.5 ms, less the copies it needs), FlashAttention-2's two passes (27 million float atomics a layer), a CUDA graph with dependencies (Vulkan's side by side is no faster).

## How to measure, and what misleads

- **The plans' numbers**: `node tests/bench/large/large-clock.mjs [resnet50|gpt2] --backends cuda` (a step: one `fit()` of 40 batches, the next loaded while one runs; a prediction: input and outputs on the device, waited for each time). `--kernels`: a step's dispatches by kernel, how many under 5 µs.
- **By kind and kernel**: `node tests/bench/large/large-profile.mjs gpt2 --backend vulkan --precision bfloat16 --top 20`. Vulkan's timestamps are true for small kernels; `"cuda"`'s events overstate them (ResNet-50's step 43 ms of "GPU" where it takes 28 by the clock).
- **One product or convolution at a time, beside PyTorch's**: `node tests/bench/large/large-products.mjs resnet50 --backends cuda --precision bfloat16 --precisions bf16` (`--json` for a file to rank cases by their gap times their count).
- **PyTorch**: `.venvs/pytorch/Scripts/python.exe tests/bench/large/large_reference.py --networks gpt2 --precision bf16 --guide` and `large_profile_reference.py` (by aten op and kernel). In Git Bash, `python` and `python3` are Windows Store stubs that hang.
- **A change's effect**: the same run with the change and without, back to back (the GPU drifts by half a millisecond over a day). A temporary switch read from an environment variable, never committed, was how each was measured; remove it before the commit.
- **Pitfalls**: NVIDIA's Vulkan driver stalls the GPU a few seconds into a process (warm up 8 s; repeat a run several times slower than the others). Nothing else may use the GPU: not the `browser` test category (its browsers use the RTX 3090), and a stopped background test run leaves its browsers running (end their process tree). A product timed alone runs faster than in the model. A bfloat16 constant of 1 + 1/1024 is 1 (which merged `large-products.mjs`'s repetitions until `--precision` scaled them by 1/64). A prediction not waited for times its queueing only. Nsight Compute now needs an administrator for the GPU's counters (`ERR_NVGPUCTRPERM`: the NVIDIA Control Panel's "allow access to the GPU performance counters to all users"), and runs at the base clock unless given `--clock-control none`; without it, measure variants instead (a 64-channel convolution beside a 128-channel one found the half-empty tile).

## Part 1: fewer kernels (ResNet-50's gap)

The 3.4 ms between ResNet-50's kernels is most of what is left of it: PyTorch's 872 kernels against our 1,045, of which 572 take under 5 µs.

1. **Split sums in one pass**: the last workgroup to finish adds the partial sums up, where a second dispatch does it today (about 340 of the 572: `reduceWidened` and `reduceSum.ofFused`'s second passes, the products' added passes). It needs, in the WGSL compiler (`src/backend/vulkan/wgsl/`) and the PTX writer (`src/backend/cuda/ptx/`): atomics on storage buffers (`atomic<u32>` is a type of the compiler, but no built-in compiles it: `atomicAdd`, `atomicLoad`, `atomicStore`, as SPIR-V's `OpAtomicIAdd` and the like, as PTX's `atom.global`); a fence of device scope (SPIR-V's `OpMemoryBarrier` of `Device` scope; the PTX writer writes every `OpMemoryBarrier` as `membar.cta`, `ptx/memory.js`, where device scope needs `fence.acq_rel.gpu`); and the partial sums loaded past the multiprocessor's L1 cache (SPIR-V's `Coherent` decoration or `Volatile` access; PTX's `ld.global.cg`). WebGPU has no fence of device scope: its kernels keep their two passes (a flag of the target). Where: `backend/webgpu/shaders/reduce-split.js` (with its prologue), the variance's and the mean's group passes (`groups.js`, `moments.js`), and `matrix-passes.js`'s added pass. A test of the compiler's atomics and fence in `tests/cases/vulkan/compiler.js`, run on both backends.
2. **The optimizer's updates in one kernel**: PyTorch's fused optimizers take every variable in one kernel. `siblings.js` merges only units of one shape (a layer's channels); the rest is a kernel per variable. One kernel over variables of different shapes needs its workgroups each to take a range of one variable, and more buffers than the push constants hold (30 addresses, `MAX_BINDINGS`): a table of addresses in a buffer that the kernel reads. Moving every update to the end of the step lengthens each gradient's life (the plan's peak memory, `plan().peakMemory`, measured with it).
3. **A batch normalization's mean and variance in one pass** (technique 4 of the done plan, an op of two results; the program, fusion, placement and the memory planner take one result an instruction today): or a variance from the sum and the sum of squares in float32, within float32's precision on a GPU (the CPU keeps the interpreter's arithmetic bit for bit). Halves `reduceWidened`'s 266 passes.

**Done when** ResNet-50's step is under 21 ms on `"cuda"`, or each of these is measured and recorded.

### Step 1: split sums in one pass, what was found (2026-12-17)

Done on `"vulkan"` for the split reductions and the variance, on `"cuda"` for the variance (its sums measured not to pay there); WebGPU keeps its passes; the products' added pass stays. ResNet-50's step 21.67 ms to 21.14 on `"vulkan"` and 21.36 to 21.15 on `"cuda"`: Part 1's 21 ms on `"cuda"` is not reached by this item alone.

- **The most it could save**, measured first: a switch, not committed, that dropped every second pass (the results wrong, the time right) took ResNet-50's bfloat16 step from 1,045 dispatches to 728, and from 21.40 ms to 20.30 on `"cuda"`, 21.77 to 20.07 on `"vulkan"`.
- **Built**: in the compiler, `atomicLoad`, `atomicStore` and `atomicAdd` of storage buffers and workgroup memory, relaxed, and its own `deviceFence()`, an `OpMemoryBarrier` of the device's scope, refused without the target's `deviceFence` (`src/backend/vulkan/wgsl/atomics.js`); in the writer of PTX, `ld`, `st` and `atom` `.relaxed.gpu` and `fence.acq_rel.gpu` (before compute capability 7.0 volatile ones and `membar.gl`), which read past the L1 cache, and neither predicated nor speculated (`src/backend/cuda/ptx/atomics.js`); the one pass (`src/backend/webgpu/shaders/last-workgroup.js`) for `reduce-split.js` (the reductions through work before them too) and the variance's moments (`moments.js`), the counters a constant of the kernel's own that it writes (`written`, `kernels/helpers.js`), set back to 0 by the last workgroup. The partial sums are added in a fixed order, so the results are the same from run to run (decision 2). The plan's `Coherent` loads were not needed: the partial sums are atomics, at the device's scope.
- **One level was slower where a block has many chunks** (`tests/bench/kernels/split-sums.mjs`, ResNet-50's batch normalizations one at a time): 64 channels in 256 chunks took 55 µs where three passes took 43 on `"vulkan"`, 61 against 42 on `"cuda"`, each invocation of the last workgroup reading 64 chunks in turn, each read waiting for the L2 cache; with many channels (few chunks) one pass won by up to 20 µs. In two levels, each group of 4 × a result's invocations of chunks merged by the last of its workgroups as the others still run, then the groups by the last of them: 39 µs. 8 chunks an invocation a level were no better than 4.
- **A fence of every invocation before the count** cost about 0.5 µs a kernel on `"cuda"`. As CUDA's grid synchronization (of its cooperative groups) orders it: a barrier of storage memory after the stores, then the first invocation fences and counts, and, where it is the last, fences again before the barrier after which the others read. The nine variances then 219 µs to 169 on `"vulkan"`, 212 to 177 on `"cuda"`; the nine means 164 to 146, and 124 to 124 on `"cuda"`, where a launch in a CUDA graph costs about 1 µs, a dispatch on `"vulkan"` about 2: the dispatches `"cuda"` saves are worth less.
- **The step**, by the clock (`large-clock.mjs`), one pass and two alternated three times by a switch, not committed (the GPU drifts by 0.3 ms between runs): ResNet-50's 21.64, 21.72 and 21.66 ms against 21.18, 21.13 and 21.11 on `"vulkan"`, 21.37, 21.31 and 21.39 against 21.14, 21.21 and 21.11 on `"cuda"`; GPT-2's 87.88, 88.46 and 88.20 against 87.87, 87.97 and 88.01 on `"vulkan"`, but 85.54, 85.65 and 85.68 against 85.78, 85.87 and 85.96 on `"cuda"`, slower in each round. There the sums of one pass took longer on the GPU than their two passes (`large-clock.mjs --kernels`, `"cuda"`'s events: `reduceSum.split` 2.35 ms to 2.49, `reduceSum.ofFused` 1.41 to 1.63; GPT-2's bias gradients of 768 columns one at a time 18.8 µs to 20.3), and the launches they save, in a CUDA graph, cost about 1 µs. So `"cuda"`'s target takes one pass only where it saves two dispatches (its `onePassSaves`: the variance's). Its steps then, all in two passes, all in one, and the variance alone in one, two rounds: ResNet-50 21.19 and 21.29, 21.15 and 21.15, 21.18 and 21.07 ms; GPT-2 85.09 and 85.62, 85.67 and 85.69, 85.54 and 85.60, all within the drift. On `"vulkan"` ResNet-50's step 1,045 dispatches to 784, of which under 5 µs 581 to 263 (`"vulkan"`'s timestamps); `reduceWidened` 266 dispatches in 1.32 ms of GPU to 107 in 1.29, `reduceSum.ofFused` 172 in 1.89 to 86 in 1.95.
- **The products' added pass stays** (`matrix-passes.js`): the same switch dropping it alone (56 dispatches) gave ResNet-50's step 21.09 ms on `"cuda"` and 20.96 on `"vulkan"` beside 21.1 and 21.1 with it, within the drift; and a tile's last workgroup would read every part of the tile alone (the first layer's kernel gradient, 2.6 MB in 80 parts, about 25 µs for one multiprocessor). Not built.
- **Tests**: `tests/cases/vulkan/split-sums.js` (on both backends): the compiler's atomics and fence over 4,096 workgroups in three dispatches that share their partial sums and count; sums, means, the largest, integers and variances of columns and rows in one level and two, against the interpreter, twice on inputs a step changes (without the counters set back, the second run fails); the compiler's and the writer's instructions in `tests/unit/backends/vulkan-wgsl.test.js` and `cuda-ptx.test.js`, and `spirv-val` over the one-pass kernels (CI's).

### Step 2: the optimizer in one kernel, what was found (2026-12-17)

Measured, and not built: the optimizer's dispatches are a small part of what is left between the kernels.

- **Where the small kernels are**: of ResNet-50's bfloat16 step's 784 dispatches on `"vulkan"`, 349 are generated, 215 of them under 5 µs: 54 casts of the convolutions' float32 weights to bfloat16, 65 divisions of batch normalization's gradient's sums by their count (`div(reduceSum(...), count)` of `xGradient()`, whose sums are the scale's and the offset's gradients too, which a `reduceMean` would read again), about 50 kernels of its running averages and about 47 of the optimizer's (SGD with momentum). GPT-2's (AdamW): 67 dispatches of the optimizer, 4.0 ms of GPU, level with PyTorch's 4.1; about 150 casts of weights.
- **The most it could save**: a switch, not committed, skipping the generated units without the batch dimension of at most 65,536 values each (175 of ResNet-50's dispatches; the GPU's time unchanged, 19.6 ms) took ResNet-50's step 21.18 ms to 20.93 on `"cuda"` and 21.13 to 20.53 on `"vulkan"`, GPT-2's 85.3 to 84.9 and 87.6 to 86.4. The optimizer's 47 of those 175 are worth about 0.07 ms on `"cuda"`: not a table of addresses in the compiler and the writer of PTX.
- **Tried instead, not kept**: small units of any shape merged into one kernel, a range of its invocations each (siblings across shapes; up into an earlier one's place where nothing between computes what the later reads, down as before). Of every size: ResNet-50's step 77 dispatches fewer, GPT-2's 183, and neither faster (21.07 ms against 21.08 on `"cuda"`, 21.11 against 21.04 on `"vulkan"`; GPT-2 85.57 against 85.36): the casts of large weights moved to the step's start, away from their products, which then read them from the GPU's memory where they had been in its L2 cache (a 768 × 3,072 weight is 4.7 MB in bfloat16, the RTX 3090's L2 6 MB), and large updates gathered at the step's end. Of at most 65,536 values: 34 dispatches fewer (the binding limit holds about five updates a kernel, and the divisions' readers follow them at once), the steps within the drift in three rounds (ResNet-50 21.04 ms against 21.09 on `"cuda"`, 21.10 against 21.12 on `"vulkan"`; GPT-2 85.45 against 85.56, 87.67 against 87.73).

### Step 3: a batch normalization's statistics in one pass, what was found (2026-12-17)

Done on `"vulkan"` and `"cuda"`, without an op of two results: the program, fusion, placement and the memory planner already take a fused unit of several, and the mean and the variance join into one.

- **Built**: `src/core/compiler/statistics.js` joins a mean and a variance of one value over the same axes and kept dimensions (`reduceMean` and `variance`, or a bfloat16 model's `reduceWidened` of each) into one unit of two results, in the place of the first of the two: the program ordered ResNet-50's variances before their means, and both read only x. Its kernel (`src/backend/vulkan/kernels/statistics.js`) is the variance's moments in one pass (`momentsOnePass()`, of two results), each group's Welford mean written too; at batch sizes whose groups are smaller than a workgroup's the plan runs the two apart (`unitsAt()`).
- **Not the sum of squares**: Welford's moments keep the variance's accuracy where the mean of the squares less the square of the mean would cancel (a case of values near 1,000 checks it); the mean is Welford's, within float32's precision of a sum divided by the count.
- **Measured**: ResNet-50's step 784 dispatches to 731, its GPU time 19.7 ms to 19.4 (`"vulkan"`'s timestamps). By the clock, three rounds alternated by a switch, not committed: 21.16, 21.24 and 21.14 ms against 20.55, 20.54 and 20.55 on `"cuda"`; 21.34, 21.33 and 21.10 against 20.44, 20.45 and 20.43 on `"vulkan"`. GPT-2, without batch normalizations, unchanged (85.51 against 85.49 ms on `"cuda"`). Part 1's 21 ms on `"cuda"` is reached.
- **Tests**: `tests/unit/compiler/statistics.test.js` (the join, in either order, and what stays apart); `tests/cases/vulkan/split-sums.js` on both backends (means and variances of float32 and bfloat16, of columns and rows, against the interpreter).

## Part 2: attention's work on each score in registers (GPT-2's attention)

Attention's kernels (`src/backend/vulkan/kernels/attention-*.js`) store each subgroup's scores into workgroup memory, where two invocations a step find the weights (an exponential each) and the scores' gradients, then load them back as matrices; the query's pass and the key's and value's pass each do it. By its products the key's and value's pass runs at about 31 TFLOPS, the query's at 47. FlashAttention keeps that work in the matrix units' registers.

1. **Element-wise work on subgroup matrices** in the WGSL compiler: a built-in that applies a function to each component of a matrix of sums with its row and column (exp(s - m), a mask, a scale), and one that turns a matrix of sums into a left operand of 16 bits (the weights P from the scores S) without workgroup memory. On `"cuda"` the fragments of `mma.sync` hold known rows and columns of each lane (`src/backend/cuda/ptx/matrices.js`), so both are register moves and arithmetic; on `"vulkan"`, `SPV_NV_cooperative_matrix2`'s per-element operations where the driver has them, else workgroup memory as today.
2. **Attention's forward and gradient on them**: rows' largest scores and sums kept in registers (shuffles across the lanes of a row), the weights never stored.

**Done when** GPT-2's attention gradient is under PyTorch's 7.13 ms on `"cuda"` (by its kernels' times), or the compiler's part is measured not to pay.

## Part 3: GPT-2's products in the model (open question 1 of the done plan)

GPT-2's products run at 65 to 80 TFLOPS alone (`large-products.mjs --precision bfloat16`) and about 57 in the model, which is about 5 ms of the step. Unknown why. Measure before building: the GPU's clocks and power through a step (`nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv -lms 50`) against a loop of one product alone; one product on the model's real activations against its benchmark data; each product's time in the model (the profile's dispatches in order) against alone; the scores' product (4,096 × 768 × 50,257, forward and two gradients) against PyTorch's (cutlass's 128 × 256 tiles, 16.6 ms of its 48.8). Then fix what the measurements name.

**Done when** the cause is measured and recorded here, and fixed where it can be.

## Steps

The owner chooses the order; within each part, its numbered order.

1. **Part 1, item 1**: the compiler's atomics and device fence, then the split sums in one pass. **Done when** the second passes are gone on `"vulkan"` and `"cuda"` (WebGPU unchanged), with ResNet-50's step measured. *Done 2026-12-17* ([what was found](#step-1-split-sums-in-one-pass-what-was-found-2026-12-17)): on `"cuda"` the variance's alone, where the sums' were measured not to pay; the products' added pass measured and left.
2. **Part 1, item 2**: the optimizer in one kernel. **Done when** measured. *Done 2026-12-17* ([what was found](#step-2-the-optimizer-in-one-kernel-what-was-found-2026-12-17)): measured, worth about 0.07 ms on `"cuda"`, not built; small units merged across shapes tried and not kept.
3. **Part 1, item 3**: the statistics in one pass. **Done when** measured. *Done 2026-12-17* ([what was found](#step-3-a-batch-normalizations-statistics-in-one-pass-what-was-found-2026-12-17)): ResNet-50's step 21.18 ms to 20.55 on `"cuda"`, 21.26 to 20.44 on `"vulkan"`.
4. **Part 3**: the measurements, then what they name.
5. **Part 2**: the compiler's element-wise work on subgroup matrices, then attention on it.
6. **Measured again** beside PyTorch; the goal table of [faster than PyTorch](2026-12-16-faster-than-pytorch.md) brought up to date.

## Where the code is

- Compiler passes of a device's step, in order (`core/runtime/executable/sides.js`, `#fuseOnDevice()`): fusion (`core/compiler/fusion.js`), copies for reductions and a second fusion (`prologues.js`), products finished (`epilogues.js`), siblings merged (`siblings.js`); element-wise work before reshapes as the program is built (`core/compiler/program/reshapes.js`). A plan runs a joined unit apart at a batch size its kernel does not take (`unitsAt()`, `core/runtime/executable/units.js`).
- The matrix units' kernels (`backend/vulkan/kernels/`, registered for `"cuda"` too, which writes their SPIR-V as PTX): `matrix-template.js` (the template, its tiles' shapes), `matrix-passes.js` (split sums), `matrix-results.js` (the store, its finish and rows), `matrix-product.js`, `conv-matrices.js`, `conv-phases-matrices.js`, `conv-words.js`, `finished-products.js`, `reduction-prologues.js`, `attention-*.js`.
- Split sums in one pass: `backend/webgpu/shaders/last-workgroup.js` (the count, the levels), with `reduce-split.js` and `moments.js`; the compiler's atomics `backend/vulkan/wgsl/atomics.js`, the writer's `backend/cuda/ptx/atomics.js`.
- Tests: `tests/cases/vulkan/` (`finished.js`, `fused-reductions.js`, `split-sums.js`, `convolutions.js`, `matrices.js`, `attention.js`, `compiler.js`), run by `tests/vulkan/` and `tests/cuda/`; `tests/unit/compiler/` (`epilogues`, `prologues`, `siblings`, `reshapes`); `npm test vulkan cuda` runs both GPU categories in about a minute.

## Decisions (proposed)

1. **The CPU's results stay bit for bit**, a GPU's within float32's precision; a joined kernel does the arithmetic of its parts apart.
2. **Results the same from run to run**: no atomic additions of floats (FlashAttention-2's query gradient), unless the owner decides speed is worth it.
3. **A `"cuda"` path of its own where Vulkan cannot say it** (as decision 2 of faster than PyTorch), measured before it is kept: `cp.async` was built and did not pay.
4. **`large-clock.mjs` is the plans' measure**; benchmarks are added, not changed.

## Open questions

1. Nsight Compute's counters: the owner may allow them for every user again, which makes Part 2 and Part 3 faster to measure.
2. Whether results that differ from run to run in their last bits are acceptable for speed (decision 2).
3. Whether an op of two results (Part 1, item 3) is worth its reach into the program, fusion and the memory planner, beside a variance from sums of squares.

## Risks

- Part 1's atomics and fences are memory-model work in two compilers: a fence too weak passes the tests (small sizes, one workgroup) and fails at scale. Test with many workgroups and long sums, and on both backends.
- Part 2 changes how subgroup matrices are held on `"cuda"`: the matrix cases (`tests/cases/vulkan/matrices.js`) and attention's (`attention.js`) are the net.
- Each part's gain is an estimate from the measurements above; the done plan's record shows several that did not pay (stages, the Q, K and V join), which is why each starts with a measurement.
