# Plan: Closing the gap to PyTorch, and the benchmarks by kind

**Status:** proposed; the owner asked for it on 2026-12-17 ("PyTorch is clearly faster: summarise what did not work, plan the next techniques, restructure the benchmarks to be better categorized and faster to run"). It continues [the faster-than-PyTorch plan](2026-12-16-faster-than-pytorch.md) (its steps 2, 5 to 8), whose measuring tools and decisions it keeps. Done: step 1 (2026-12-17: the benchmarks in folders by kind, their catalog and runner), step 2 (2026-12-17: a bfloat16 batch normalization's statistics read its 16 bits, its gradient works x̂ out again from them; ResNet-50's step 29.1 to 27.7 ms on `"cuda"`), step 3's epilogues and element-wise work before reshapes (2026-12-17: a product finished by the element-wise work after it; GPT-2's step 95.6 to 90.0 ms on `"cuda"`). [8-bit products](2026-12-17-int8-products.md) stopped after its measurement (2026-12-17: 1.35 to 1.95 times as fast as bfloat16 with their quantization, 2.5 asked), and names what of this plan would reopen it. Next: step 5 (reductions through element-wise work: ResNet-50's batch normalizations' gradients), then step 4.
**Date:** 2026-12-17
**Related:** [faster than PyTorch](2026-12-16-faster-than-pytorch.md) (the goal, decision 6: a 16-bit layer's products, convolutions and attention calculate in that dtype), [the CUDA backend](2026-12-15-cuda-backend.md), [the Vulkan backend](2026-12-15-vulkan-backend.md), `tests/bench/README.md`, [8-bit products](2026-12-17-int8-products.md) (narrower arithmetic than bfloat16: a second lever, which builds on techniques 1, 2 and 5 here).

## Where it stands

`"cuda"` and `"vulkan"` are level since 2026-12-17 (`"cuda"` faster on both training steps). Against PyTorch 2.14.1 eager, bfloat16 by autocast with its tuning guide's settings (channels last, `cudnn.benchmark`, fused optimizer), on the RTX 3090, by the clock (ours: one `fit()` of 20 to 40 batches, the next loaded while one runs):

| Workload, bfloat16 | `"cuda"` | `"vulkan"` | PyTorch | Ours slower by |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50, batch 16, a training step | 27 to 29 ms | 28 to 29 | 19.9 | 40% |
| ResNet-50, a prediction | 6.0 | 6.0 | 6.4 (an evaluation) | faster |
| GPT-2 small, batch 4 × 1,024, a training step | 95.7 | 99 | 81.5 | 17% |
| GPT-2 small, a prediction | 27.9 | 29.1 | 26.5 (an evaluation) | 5% |

Where the GPU's time goes, by kind (ours: `"vulkan"`'s timestamps, `large-profile.mjs`; PyTorch's: `torch.profiler`, `large_profile_reference.py --precision bf16 --guide`, whose sums run 8% over its clock):

| | ResNet-50 ours | PyTorch | GPT-2 ours | PyTorch |
| --- | ---: | ---: | ---: | ---: |
| Products, convolutions | 10.9 | 8.6 | 52.6 | 48.0 |
| Attention | | | 10.9 | 9.3 |
| Normalization, its sums and element-wise work | 14.0 | 9.2 | 30.9 | 21.9 |
| The optimizer | in the above (2 to 3) | 0.8 (one kernel) | in the above (4.2) | 4.3 |
| The step's GPU time | 24.9 | 19.5 | 94.4 | 87.8 |
| Kernels a step | 1,466 | 872 | 1,399 | 830 |
| The step by the clock | 28 | 19.9 | 95.7 | 81.5 |

So the gap is three things: more kernels, each with its time before the next (ResNet-50's CUDA graph keeps the GPU busy 97% of the step, 28.2 of 29.0 ms, while its kernels' own times add up to about 24: 845 of its 1,466 kernels take under 5 µs); batch normalization and the work around it made of more passes than cuDNN's two a direction; and the products and convolutions some 10 to 25% behind cuBLAS's and cuDNN's in the model.

## What did not work

Measured and dropped (or kept for one backend only), so that it is not tried again without a new reason. Times are of the RTX 3090; "ms" of one kernel unless said.

| What was tried | For | Measured | Why, or the lesson |
| --- | --- | --- | --- |
| Tiles of 128 × 128, subgroups of 64 × 64 | products' template | 71 TFLOPS at 4,096³ against 72 | the tile of 64 × 128 kept |
| 8 subgroups of 64 × 32; tiles of 64 along the sum | products' template | 67 and 64 TFLOPS | as above |
| Workgroup lines unpadded | products' template | 2.15 ms against 1.94 at 4,096³ | bank conflicts of the matrix loads |
| The next tile loaded at the end of the iteration before | products on `"vulkan"` | `qkv dX` 0.21 → 0.51 | NVIDIA's Vulkan compiler keeps loads apart itself; `"cuda"` only, where `ptxas` sinks them |
| Loads moved in the WGSL | products on `"cuda"` | no change | the `SEL` that chose a checked load's value follows the load wherever it goes; unconditional loads from a clamped index fixed it |
| `.maxntid` | PTX of the products | 0.280 ms against `.reqntid`'s 0.278 | `.reqntid` kept |
| `.minnctapersm 3` | PTX of a transposed product | 0.269 against 0.278 | faster there, not adopted: a block count fit for every kernel needs its occupancy, and forcing it spills others |
| `.reqntid`, `.minnctapersm`, `nounroll` | PTX of the convolutions (2026-12-16) | 0.290 against 0.291 | no effect there; `.reqntid` later helped the products |
| Every branch as predicated instructions | the PTX writer | slower | partial definitions; speculation of small branches kept, guarded loads became `selp`-addressed loads |
| Hoisting loop-invariant code | the PTX writer | more registers in `conv2d`, slower | removed: `ptxas` hoists what pays |
| Every division and remainder by 1 folded | the PTX writer | `conv2d` 0.29 → 0.34 | only a signed one folded (`conv2dTranspose` 0.36 → 0.25) |
| `RoundingModeRTE` | Vulkan's float controls | divisions and square roots 8 times slower on NVIDIA | GPUs round to nearest anyway |
| Subgroup barriers for workgroup ones | attention's gradient | 0.99 ms a call, no faster | the barriers were not the cost |
| One `exp` without the division by the sum | attention's gradient | no faster | the division was not the cost (kept: simpler) |
| A block's loads first | attention on `"cuda"` | 226 → 214 µs | the cause was the reads of workgroup memory under conditions, one register for all |
| A tree of `max` for softmax's largest | attention's forward pass | 224 to 228 µs either way | `ptxas` schedules the chain as well |
| Samples given on the device | ResNet-50's training data | 28.0 ms against 27.1 | each sample is uploaded alone |
| Samples cached (`cacheMemory`) | ResNet-50's training data | 29.9 ms | the step is bound by the GPU, not by the host |
| The recording sent every 64 dispatches | `"vulkan"`'s steps | ResNet-50 63 → 59 ms, GPT-2 no change | GPT-2's kernels already hide the recording |
| bfloat16 held in 16 bits alone | memory | 48.7 ms against 48.6 | nothing reads it narrower until the kernels do |
| Element-wise ops worked out again for their gradient, on the CPU | `"js"`, `"wasm"` | shakespeare's step 10% slower | `tanh` costs more than the memory it saves: the GPUs only |
| 1,024 workgroups for the batch normalizations' sums | `"vulkan"` | no faster, 45 MB more of partial sums | |
| Large dispatches side by side | `"vulkan"`'s barriers | ResNet-50 4% slower | two kernels that fill the GPU only compete for memory |
| A reduction reading bfloat16 through its cast, alone | batch normalization's statistics | 25.14 ms of GPU against 24.9 | the forward kernel then wrote x̂ out for the gradient, as many bytes as the copy: the gradient must work it out again from the 16 bits (step 2) |

And how measuring misled, which cost more than any of these: `"cuda"`'s profile times each kernel with events, which overstates small kernels (ResNet-50's step 43 ms of "GPU" where it takes 28 by the clock); Nsight Compute locks the GPU's base clock unless told `--clock-control none` (an element-wise kernel 84 µs there, 74 at full clock); NVIDIA's Vulkan driver stalls the GPU a few seconds after new shaders (a run that catches it is several times slower: warm up past it, repeat); PyTorch's profiler adds 8% to its kernels; and a single product timed alone runs faster than the same product inside a model (GPT-2's 47.9 ms against 52.6, of which 1.4 ms is the model's three products of Q, K and V where the alone-benchmark timed one).

## The techniques next

Ranked by what they are measured to leave on the table, with a guess of each one's share. Each keeps the CPU's results bit for bit (a new op is composite, with its decomposition as the reference; a new fusion is exact) and the GPUs within float32 precision.

1. **Reductions that read their input through element-wise work** (prologue fusion). Today a reduction reads a materialized value, so `reduceSum(g * x̂)` writes g · x̂ out and reads it back, and so does every sum of a gradient over a batch: batch normalization's backward sums (1.9 ms of ResNet-50), the loss, layer normalization's. A reduction kernel (`reduceSum`, `reduceMean`, `variance`, `logSumExp`) takes a fused group's expression as its load. ResNet-50 about 2 ms, GPT-2 about 1. Large: fusion.js, the GPU emitters, the reduction shaders.
2. **16-bit inputs read through their casts**, in the kernels that are not element-wise. A precision plan casts a layer's bfloat16 input to float32; where a reduction or normalization reads it, the float32 copy is written out (1.4 ms of ResNet-50's batch normalizations, 0.6 of GPT-2's layer normalizations, the loss's copy of 823 MB). The kernels load the 16-bit value and widen it as they read (the split reductions do already); a backend rewrite gives them the cast's input. ResNet-50 about 2 ms, GPT-2 about 1.5.
3. **Fewer kernels.** One-pass split reductions: the last workgroup to finish adds the partial sums up (an atomic counter and a device-scope fence, which the WGSL compiler of `"vulkan"` and `"cuda"` can say), where a second dispatch does it today (366 of ResNet-50's dispatches). Small independent element-wise groups of the same step in one dispatch (an optimizer's updates over many variables, as PyTorch's `multi_tensor_apply`: its SGD is one kernel of 0.76 ms; the running averages of 53 batch normalizations). ResNet-50 2 to 3 ms, GPT-2 about 1.
4. **Ops of two results** in a program (mean and variance in one pass: batch normalization reads its input twice today, 0.9 ms; attention giving its log-sum-exp to its gradient, whose first pass works it out again, 1.2 ms of GPT-2). The program, fusion, placement and planner take one result an instruction today.
5. **Products that finish the layer's work as they store** (a dense layer's bias and activation in the product's store, as cuBLASLt's epilogues are: GPT-2's `fc` and its GELU, a pass of [4096, 3072] less each way), and **products of one input joined** (Q, K and V as one product of 768 × 2,304: 1.4 ms). GPT-2 about 3 ms.
6. **Convolutions as deep as cuDNN's**: its implicit products take tiles of 128 × 64 × 32 in 4 to 5 stages; ours 64 × 128 × 32 in 2. On `"cuda"`, stages filled by `cp.async` (an extension of the WGSL compiler that the PTX writer alone takes, as decision 2 of the earlier plan allows); on `"vulkan"` 3 stages in workgroup memory. ResNet-50 about 2 ms (its transposed convolutions 3.8 ms, kernel gradients 3.5).
7. **Attention's gradient in two passes**: the query's gradient added up by atomics in the keys' pass (FlashAttention-2), with technique 4's log-sum-exp. GPT-2 1.5 ms (8.9 ms against 7.2).
8. **A CUDA graph with the step's real dependencies**, so that small independent kernels run side by side (the graph is a chain captured from one stream today). Unsure: `"vulkan"`, which does run them side by side, is no faster on ResNet-50.

Narrower arithmetic than bfloat16 (8-bit integers on the matrix units, FP8 and NVFP4 on newer GPUs) is [a plan of its own](2026-12-17-int8-products.md): PyTorch's numbers here are bfloat16's, and its quantizing passes pay only as far as techniques 1, 2 and 5 let them into the products' kernels. Together, if each gives what is guessed: ResNet-50 28 → 19 to 21 ms, GPT-2 95.7 → 85 to 88. Not all of it: GPT-2's products inside the model are the largest single part left, and why they run 10% slower there than alone (the joined Q, K and V aside) is open (data that toggles more bits draws more power at the same clock?).

## The benchmarks, by kind

`tests/bench/` holds 78 files in one folder: 40 scripts, their browser pages, shared helpers, Python references and baselines, which the README lists in the order they were added. Running "the GPU benchmarks" means reading it; a large network's tool takes minutes, its warm-ups included. The restructure, which changes no measurement (AGENTS.md: a benchmark is added, not changed, so that timings compare):

- **A folder per kind**: `training/` (the benchmarks' training speed, against the other frameworks, optimizers, accuracy), `inference/` (prediction, generation, quantized files), `large/` (the large networks: steps, profiles, single products and convolutions, PyTorch's side), `kernels/` (single kernels and ops at given shapes), `browser/` (what runs in a browser, with its pages), `memory/` (`"wasm"` beyond one memory), `distributed/`, and `shared/` (the workloads, the networks, the references' runners, the browser's server). `baselines/` stays.
- **A catalog** (`tests/bench/catalog.js`, as `tests/categories.js` is for the tests): each benchmark's name, kind, what it needs (a build, a GPU, browsers, Python), roughly how long it takes, and its quick arguments.
- **A runner**: `npm run bench -- --list` (the catalog, with what this machine lacks); `npm run bench -- large`, `npm run bench -- kernels/matrix-products` (a kind or one benchmark, built once first where one needs `dist/`); `--quick`, each with its catalog's quick arguments (fewer runs and sizes, for a check that a change did not break or slow a benchmark grossly: never a baseline). Without arguments, `npm run bench` stays the training benchmark it is.
- **Paths**: every reference (AGENTS.md's commands, the READMEs, the plans and architecture documents, comments in `src/`) moves with its file.

## Steps

1. **The benchmarks by kind.** **Done when** every benchmark is in the folder of its kind, `npm run bench -- --list` lists them, a kind runs with `--quick` in minutes, and no reference names an old path. *Done (2026-12-17):* 69 files moved into `training/`, `inference/`, `large/`, `kernels/`, `browser/`, `memory/`, `distributed/` and `shared/`, their relative imports, page addresses, the browser server's root and the Python references' search path rewritten with them (231 references, each checked to resolve), and the 56 documents, comments and tests that named an old path; `catalog.js` lists the 35 entry points, `run.mjs` runs them (`npm run bench` without a name is still the training benchmark), and `tests/unit/tools/bench-catalog.test.js` checks the catalog against the folders. A benchmark of each kind ran from its new place (`generation`, `long-rows`, `browser-kernels` in Chromium, `large-profile`, the Python references).
2. **Batch normalization's statistics** (techniques 2 and 4 for `variance` and `reduceMean`): one pass over the 16-bit input. **Done when** ResNet-50's casts of its normalizations' inputs and its separate means are gone, with the step measured. *Done (2026-12-17), technique 2 without 4:* the rewrite `reduce-widened` makes a `reduceSum`, `reduceMean` or `variance` of a cast from bfloat16 to float32 a `reduceWidened`, whose kernel is the reduction's own passes reading the 16 bits (the variance's group passes take a first input of another dtype); alone it gained nothing (25.14 ms of GPU against 24.9: the forward kernel, which now had the cast inside, wrote x̂ out in float32 for the gradient, as many bytes as the copy). So `normalizeWith`'s gradient marks its x̂ as worked out again (`graph.recompute()`), and recomputed work reads a cast through a recomputed copy of it, the narrower value kept anyway; the per-channel parts stay outside (marked, they made 106 kernels more). ResNet-50's bfloat16 step: 24.9 ms of GPU to 23.8 on `"vulkan"`, 1,466 kernels to 1,413; by the clock 29.1 to 27.7 ms on `"cuda"`, 29.0 to 27.6 on `"vulkan"` (PyTorch's 19.9). The two passes of the statistics stay (technique 4: an op of two results).
3. **Product epilogues and joined products** (technique 5): first of the three left, by the owner's choice (2026-12-17): GPT-2's largest item, contained in the products' template, and what [8-bit products](2026-12-17-int8-products.md) need to apply their scales. *Epilogues done (2026-12-17):* after fusion, `src/core/compiler/epilogues.js` joins a product with the one fused unit that alone reads its result, where the device's generator can finish it (`canFinish()`; `"vulkan"` and `"cuda"`: `src/backend/vulkan/kernels/finished-products.js`), and the plan runs them apart at a batch size whose kernel does not take it (a split sum). The template's store calls a function made from the group's members on each value rounded to the product's dtype, inputs and outputs of the result's shape 8 values at a time. By the clock (`fit()` of 30 batches), GPT-2 small's bfloat16 step took 95.6 ms on `"cuda"` and takes 91.5; on `"vulkan"` 97.3 and 93.8; ResNet-50's is unchanged (27.8 ms: its convolutions are read by batch normalization's statistics, reductions). Per kernel on `"cuda"`: `fc` with its bias and GELU 0.259 + 0.123 ms to 0.313, `fc2` with its residual 0.278 + 0.046 to 0.291, a product of 768 with its bias 0.081 + 0.025 to 0.084. Found on the way, and done the same day: a reshape ended a fused group, so Q, K and V each went product, float32 [batch, 1,024, 768], reshape to heads, and a pass that cast that to bfloat16. `buildProgram()` now adds an element-wise op whose inputs of the result's size all come through reshapes from one shape before the reshape (`src/core/compiler/program/reshapes.js`; exact, a reshape keeps the values in their order; not where the op reads a value of its own shape too, which kept an optimizer's update one kernel), and each of Q, K and V is one finished product writing its bfloat16 heads. GPT-2's step 91.5 to 90.8 ms on `"cuda"`, 93.8 to 93.0 on `"vulkan"`; and 90.0 once the rule left alone an op whose reshaped values a reduction made (counted as moved, an optimizer's learning-rate product took a kernel of its own per variable). Q, K and V as one product, measured before building it (GPU time a layer on `"cuda"`, three products of 768 against one of 2,304): forward 0.236 ms against 0.229, the input's gradient 0.237 against 0.210, the weights' 0.328 against 0.238 (on `"vulkan"` 0.240/0.211, 0.235/0.219, 0.342/0.253): about 1.5 ms a step, most of it the weights' gradients, three products of [768, 768] whose sums are split, each with a second pass that adds the parts. Joining would cost a concatenation of the weights, slices of the result where the finished products now write the heads, and attention's gradient laid out anew (its three gradients one after another per sample, not side by side per token), copies that take much of the 1.5 ms. *Deferred:* step 4's split sums in one pass take the larger part of it from every split product (ResNet-50's kernel gradients too); the join is measured again after it.
4. **Fewer kernels** (technique 3): ResNet-50's largest item left. *Measured (2026-12-17), and found on the way:* ResNet-50's bfloat16 step is 1,413 dispatches on `"vulkan"`, 848 of them under 5 µs: 501 element-wise kernels of a batch normalization's channels and the optimizer's (106 means, 106 running averages, 99 updates of a channel's parameters: 0.1 ms of GPU together, the rest is their gaps) and 336 second passes of split sums; the gaps of the whole step are about 3.7 ms (27.6 ms by the clock, 24.1 of GPU), so merging these takes at most 1 to 1.5 ms. Larger: the batch normalizations' backward kernels write the masked gradient, x̂ and their product in float32 for two reductions and the last kernel to read back (3.8 ms of element-wise kernels, 1.9 of reductions, 1.9 for the last kernel), which is technique 1's. And a value that only `dim` reads (its shape) was an output of its fused group: every batch normalization's forward kernel wrote its normalized values in float32 because the gradient counts its samples from them. Fusion now passes over `dim` (`fusion.js`); ResNet-50's step 27.6 to 27.1 ms on `"cuda"`, 27.6 to 26.9 on `"vulkan"`. *Order:* step 5 comes first now, by these numbers: the products finished by their work (step 3) built the join it needs (a reduction with the group that makes its input, as a product with the group that reads its result), so it no longer reaches further than that did.
5. **Reductions through element-wise work** (technique 1): last of the three, since it reaches into fusion, placement and the memory planner, which every backend uses.
6. **Convolutions' stages** (technique 6).
7. **Attention's gradient in two passes** (technique 7).
8. **The step's graph with its dependencies** (technique 8), measured against the chain.
9. **Measured again** beside PyTorch, and the earlier plan's goal table brought up to date.

## Decisions (proposed)

1. **The CPU's results stay bit for bit**: what is new is composite with its decomposition as the reference, or an exact rewrite; work done twice on a GPU (technique 1) is the same arithmetic.
2. **A `"cuda"` kernel of its own where Vulkan cannot say it** (`cp.async`), as decision 2 of the earlier plan allows; the shared WGSL first where it can.
3. **Benchmarks: folders by kind, measurements unchanged**; `--quick` results are never a baseline.

## Open questions

1. Why GPT-2's products run 10% slower inside the model than alone (power drawn by the data's bits, the cache, the order): measure the same product on a model's real activations.
2. Whether a graph with dependencies helps `"cuda"` where side by side did not help `"vulkan"`.

## Risks

- Prologue fusion and two-result ops reach into fusion, placement and the memory planner, which every backend uses: the conformance sweep and `compareWithInterpreter` are the net, and each lands alone.
- The restructure touches some 50 files of references: a check that every path a document names exists keeps it honest.
