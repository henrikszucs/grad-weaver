# Plan: Inference speed (predict() on WebGPU and on the CPU)

**Status:** done (2026-12-13): every step done or measured, and what was left recorded under [Results](#results) with its reason (Safari, which needs a Mac to measure; GELU's tanh, a decision for the owner; the rest measured as not worth it). Decided 2026-12-13 (see [Decisions](#decisions)): float32 sums as an opt-in compile option, no relaxed SIMD, overlapping predictions by default. Done: steps 1, 2 (measured; (b) found done, (d) the reads' nudges in browsers), 3, 5 in part, 6, 7 with decision 1, 8 and 9; step 4 measured, unchanged; step 10 found to be the WebKit port's.
**Date:** 2026-12-12
**Related:** `tests/bench/inference/inference.mjs` (the comparison this plan is measured by), `tests/bench/training/compare.mjs` and its baselines (training, which shares every kernel), [the WebAssembly backend plan](2026-11-30-webassembly-backend.md) (the CPU kernels' design), [webgpu.md](../../architecture/webgpu.md) and [cpu-backends.md](../../architecture/cpu-backends.md).

## Goal

`model.predict()` should be as fast as the inference engines people compare it with, on the same machine:

1. **On a GPU, within 1.5× of ONNX Runtime's CUDA provider** at batch 1 and at the benchmarks' batch sizes. Today it is 2 to 5 times slower, though GradWeaver *trains* as fast as PyTorch or faster (`compare.mjs`).
2. **On the CPU, within 2× of ONNX Runtime's CPU provider on the same number of threads**, wherever the [decisions](#decisions) leave room. Today `"wasm"` is 4 to 17 times slower.
3. **Nothing about correctness changes:** the compiled step agrees with the interpreter bit for bit on the CPU, `"js"` and `"wasm"` agree for any number of threads, and a GPU agrees within float32 precision. A kernel that is faster is added beside the one it replaces (kernel selection prefers it by cost), and the old one stays registered and tested, as the code already does.

Most of what follows also speeds up training: the same products, convolutions and attention kernels run in `fit()`.

## What was measured

On the development machine (i7-12700KF, RTX 3090, D3D12 driver 32.0.16.2101, Node 26.13, Dawn through the `webgpu` package 0.6.2), with `tests/bench/inference/inference.mjs` at commit `7db5612`. A call is a whole prediction: the batch from host memory, the model, the scores back in host memory. Milliseconds per call; the GPU rows are from runs of GradWeaver and ONNX Runtime alone (see [Measuring](#step-1-measure-it-right) for why).

| Benchmark | Batch | GradWeaver (WebGPU) | PyTorch (CUDA) | ONNX Runtime (CUDA) |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 1 | 0.17 | 0.09 | 0.06 |
| `mnist-cnn` | 1 | 0.32 to 0.35 | 0.23 | 0.13 to 0.14 |
| `cifar10` | 1 | 0.31 to 0.52 | 0.13 | 0.07 to 0.16 |
| `shakespeare` | 1 | 0.48 to 0.50 | 0.68 | 0.36 |
| `mnist-cnn` | 128 | 0.48 to 0.53 | 0.36 | 0.27 to 0.29 |
| `cifar10` | 128 | 0.47 to 0.57 | 0.26 | 0.20 |
| `cifar10-cnn` | 128 | 0.81 to 1.20 | 0.66 | 0.44 |
| `shakespeare` | 64 | 1.83 to 1.88 | 0.82 | 0.60 |

| Benchmark | Batch | GradWeaver `"wasm"`, 8 threads | GradWeaver `"wasm"`, 1 thread | ONNX Runtime CPU, 12 threads | ONNX Runtime CPU, 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cifar10` | 1 | 0.60 to 0.63 | 0.55 | 0.035 | 0.10 |
| `shakespeare` | 1 | 2.08 | 2.29 | 0.23 | 0.27 |
| `cifar10` | 128 | 4.6 to 4.8 | 33.2 | 0.59 | 2.96 |
| `cifar10-cnn` | 128 | 21.4 | | 2.04 | 14.3 |
| `shakespeare` | 64 | 21.6 to 22.2 | 140.7 | 4.96 | 15.5 |

What the numbers come from, as far as measured:

- **A fixed cost per call on the GPU.** A model of one Dense layer of one unit takes 0.12 to 0.16 ms per call. Dawn's own floor, measured with nothing of GradWeaver (write 16 bytes, one dispatch, copy 4 bytes back, map), is 0.084 ms; ONNX Runtime's whole `mnist` call is 0.06 ms. So about 0.035 to 0.07 ms per call is GradWeaver's, and 0.084 ms is WebGPU's round trip on D3D12, which CUDA does not pay. A CPU profile of that loop is mostly inside Dawn's submit and map; of GradWeaver's own code, the error scopes (two pushed and popped per call), the read path (`device/reads.js`) and the plan's run (`device-run.js`) show.
- **Each call is already one submit, one upload and one read** for the dense networks and the Transformer (`writeBuffer` 1, `submit` 1, `mapAsync` 1, no buffer or bind group created per call). The convolutional networks at batch 128 submit **twice**: a `write()` in the middle of a step flushes what was recorded (`device/index.js`, `write()`).
- **Kernels beyond the fixed cost.** `cifar10` at batch 1 is three dispatches and 0.31 ms, of which about 0.15 ms is beyond the one-layer model's: its 3072 × 512 product of a single row runs on the tiled product, whose blocks of 4 × 4 results waste most of their rows on one sample. At batch 128 the dense networks spend 0.3 ms and `cifar10-cnn` about 1 ms beyond the fixed cost, where cuBLAS and cuDNN need a fraction. Which kernel takes what is not known: WebGPU has no per-kernel timing in the library yet.
- **The Transformer** is 40 dispatches a call; at batch 64 it takes three times ONNX Runtime's time.
- **On the CPU, a batch of one runs on one thread:** `cifar10` at batch 1 takes 0.55 ms on one thread and 0.63 on eight. Its products split the work by rows of the result, and a batch of one has one. On one thread the product itself is five times slower than ONNX Runtime's (about 2.9 against 15.6 billion multiply-adds a second): it is a matrix times a vector, which blocks of 4 rows by 8 columns serve badly.
- **On the CPU at large batches, the products sum in float64** (`f64x2` lanes, [cpu-backends.md](../../architecture/cpu-backends.md)), which is what keeps `"wasm"` bit for bit equal to `"js"` and the interpreter, and halves the SIMD width; WebAssembly's SIMD is 128 bits wide where ONNX Runtime uses AVX2 or AVX-VNNI. That accounts for part of the 4× to 10× there, by design.
- **In browsers** (2026-12-13; Playwright's Firefox 162 and WebKit 27.2, Microsoft Edge 159 in place of Chromium, on the same machine; `predict()` of the same models, untrained, 3 passes of 50 calls), the fixed cost is not Dawn's but GradWeaver's own:

    | Per call, ms | Edge | Firefox (with a window: headless has no adapter on Windows) | WebKit (no WebGPU on Windows) |
    | --- | ---: | ---: | ---: |
    | WebGPU, a one-unit model | 1.38 | 1.58 | |
    | WebGL 2, a one-unit model | 0.33 | 5.9 | 30.3 |
    | WebGL 1, a one-unit model | 0.26 | 0.58 | 0.27 |
    | `"wasm"`, `cifar10` at batch 1, 1 thread / 8 | 0.57 / 0.64 | 0.58 / 0.75 | 0.56 / 15.1 |
    | `"wasm"`, `cifar10` at batch 128, 1 thread / 8 | 33.5 / 5.1 | 33.5 / 5.1 | 34.1 / 30.3 |

    A bare WebGPU round trip (write, one dispatch, copy, map) takes 0.18 ms in Edge un-nudged, 1.07 when nudged by a 1 ms timer as `device/nudges.js` did; in Firefox 100.9 ms un-nudged, 1.70 by the timer, 0.30 nudged in every task. WebGL 2's read waits on a fence, which WebKit signals after about 30 ms and Firefox after 6; WebGL 1 reads at once. In WebKit, the CPU backends' threads cost about 15 ms a call (and `shakespeare` at batch 64 takes 334 ms on 8 threads, 129 on 1). Every engine validates relaxed SIMD; Firefox has no `subgroups`, Chrome has; Firefox's `timestamp-query` needs no flag, Chrome's rounds to 100 µs without its developer features. Safari itself (macOS 26, with WebGPU) needs a Mac to measure.
- **The first full run overstated GradWeaver's GPU times** (1.27 ms for `mnist-cnn` at batch 1, against 0.32 to 0.35 when run alone): GradWeaver runs in the process that loaded every dataset, the others in fresh ones. Times also vary from run to run by up to 1.5× at these sizes (GPU clocks at light load).

## The steps

Each step is measured with `inference.mjs` before and after, and its gain recorded here, as the other plans record theirs. A step that gains nothing measurable is reverted, not kept.

### Step 1: Measure it right

Before anything is optimized, the measurements have to be trusted and attributable.

- **(a) GradWeaver in a process of its own** in `inference.mjs`, as the other frameworks run, so that the loaded datasets and their garbage do not land in its timings; and the GPU warmed (calls until two passes in a row agree within 5%) before the timed passes, for every framework alike. `inference.mjs` has no baselines yet, so it can still change; afterwards its first results go into `tests/bench/baselines/2026-12-xx-inference-gpu.json` and `-cpu.json`, and from then on it stays as it is.
- **(b) GPU time per kernel of a step**, through WebGPU's `timestamp-query` (Dawn has it; Chrome behind a flag): a development tool, `tests/bench/kernels/webgpu-profile.mjs`, like `browser-profile.mjs` for WebGL, that runs a model's prediction step and prints each dispatch's op, kernel and GPU time. Every later GPU step starts from what it shows.
- **(c) CPU time per node** of a step on `"js"` and `"wasm"`, in the same tool's CPU mode: the interpreter of a plan, timing each node.
- **(d) In browsers:** a new benchmark, `tests/bench/browser/browser-inference.mjs`, that times `predict()` as `inference.mjs` does, on each backend of Chromium (or Edge), Firefox and WebKit (Firefox with a window where headless has no WebGPU adapter).

Done (2026-12-13). (a) GradWeaver runs in `inference.mjs --worker`, and every framework (`inference_reference.py`, `inference-tfjs.mjs` too) warms up until two passes agree within 5%, at most 10. (b) and (c) are `tests/bench/kernels/webgpu-profile.mjs`: the device's `timing` (set by the tool; `device/commands.js` gives each dispatch a pass of its own with timestamp writes, `device-plan.js` labels each step), and on a CPU backend each step's time on the host (`host-plan.js`). (d) as planned. The baselines, at commit 25ea956 (after step 2 (d) and step 9, before the kernels): `tests/bench/baselines/2026-12-13-inference-gpu.json` and `-cpu.json` (30 calls a pass). What the profiles show, per call (Dawn's timestamps come in steps of about 2 µs):

- `cifar10` at batch 1: 0.17 ms of GPU time in a call of 0.49; the 3072 × 512 product of one row takes 0.131 of it, on the tiled kernel (step 3). At batch 128: 0.13 ms of GPU time in 0.67, the split kernel.
- `mnist-cnn` at batch 1: the 3136 × 64 product of one row 0.103 of 0.125 ms. At batch 128: the second convolution 0.142, the first 0.042, of 0.242 ms (step 4).
- `shakespeare` at batch 64: 40 dispatches, 0.68 ms of GPU time in 2.1: products 0.34 (13 dispatches), LayerNormalization 0.18 (15 dispatches: three each), fused element-wise groups 0.11, attention only 0.05 (step 5: the normalizations and products, not attention).
- On `"wasm"` with 8 threads, `shakespeare` at batch 64 (22 ms): products 8.8 ms, the fused GELU after each block's first product 7.4 (two groups of 1 M elements, 3.4 ms each: tanh), attention 5.2. The GELU is not in the steps above; it goes into step 7.

### Step 2: The GPU's fixed cost per call

Target: the one-layer model from 0.12 to 0.16 ms down to 0.10 ms or less (Dawn's floor is 0.084).

- **(a) Error scopes.** Every call pushes and pops two. A scope only catches validation and memory errors of the work recorded under it; a plan that has run once without one records the same work again. Keep the scopes for a plan's first run (and its first run at each batch size), and run later ones without, relying on the device's `uncapturederror` and on the read's own failure to report what is left (a lost device, an out-of-memory). The rule that a step's error reaches its caller must hold; a test that provokes an out-of-memory on a later run checks it.
- **(b) One submit per step.** Find the `write()` that splits the convolutional networks' steps at batch 128 (`submit` 2 in the counts) and record it before the step's commands, or as a copy from a buffer written ahead. The queue orders a write before later submits anyway.

    Found (2026-12-13): there is none. Counted on the queue's prototype over 20 calls after 3, every benchmark's prediction makes 1 submit of work, 1 `writeBuffer`, 1 `mapAsync` and 2 error scopes, at batch 1 and 128; the second submit of the first counts was a nudge (an empty submit), which the counts did not tell apart. The plan's constants are written once, at the first call.
- **(c) The input's upload.** Measure `writeBuffer` of a batch against a staging buffer mapped at creation, kept in a ring; keep the faster.

    Measured (2026-12-13), and nothing changed: (a) without error scopes the one-unit model took 0.130 to 0.137 ms against 0.149 to 0.164, and the others no less, which is not worth an error that reaches no caller; (c) `writeBuffer` with its read back took 0.064, 0.072 and 0.195 ms for 16 bytes, 12 KB and 1.5 MB, a buffer mapped at creation and copied 0.085, 0.084 and 0.241. A CPU profile of the one-unit model's calls in Node is mostly Dawn's own calls (the submit and finish 24% alone), GradWeaver's plan run about 3%.
- **(d) The read.** Done (2026-12-13) for browsers: the nudges (`nudges.js`) waited on a 1 ms timer, which browsers stretch, and that timer was most of a prediction's time there. Now a wait looks in every task for its first 4 ms (`gpu/tasks.js`: a `MessageChannel`, or `setImmediate()` in Node, where a channel held Dawn's answers back: 0.9 ms a call) and nudges at most every 0.1 ms (in every task slowed Chrome to 0.9 ms for `cifar10` at batch 1; every 0.5 ms or more to 0.7 to 1.3). Per call, before → after, batch 1 (and the benchmark's):

    | | Edge | Firefox | Node (Dawn) |
    | --- | --- | --- | --- |
    | one unit | 1.38 → 0.26 | 1.60 → 0.42 | 0.16 → 0.15 |
    | `cifar10` | 1.53 → 0.44 (2.09 → 0.94) | 1.62 → 0.73 (2.26 → 1.74) | 0.33 → 0.35 (0.42 → 0.47) |
    | `mnist-cnn` | 1.42 → 0.35 (1.47 → 0.69) | 1.65 → 0.72 (3.29 → 1.03) | 0.27 → 0.27 (0.48 → 0.50) |
    | `shakespeare` | 1.41 → 0.52 (2.90 → 1.95) | 1.77 → 0.76 (4.11 → 2.81) | 0.47 → 0.52 (1.88 → 1.85) |

    Node's are within its run-to-run variation. What remains of Dawn's floor in Node is (a) to (c).

### Step 3: GPU products of few rows

Target: `cifar10` at batch 1 within 1.5× of ONNX Runtime, and the products of `mnist` and `california-housing` with it.

A kernel for `matmul`, `dense` and `quantizedMatmul` with at most 4 rows (a matrix times a vector, per sample): one workgroup per block of output columns, each invocation summing a run of the shared dimension with `vec4` loads of the weights, the workgroup's partial sums added in workgroup memory. Registered beside the tiled and split kernels; kernel selection takes it by cost for few rows. It also serves generation's decoding pass, whose products are one row each (`generation.mjs` measures that).

Done (2026-12-13): `webgpu.<op>.rows` for matmul, dense, quantizedMatmul and matmulTransposed (`shaders/rows-product.js`, `supports`: at most 4 rows a product, cost 0.25). A workgroup of 256 takes 8 to 64 neighbouring columns (as few as leave 256 workgroups), each column's sums split among its other invocations, which read B a row at a time (neighbouring invocations neighbouring values) and sum all rows of A at once; a tree in workgroup memory adds them. Without `vec4` loads: the loads come from the family's `loadB()`, which reads through transposes and narrow dtypes. GPU time per call (`webgpu-profile.mjs`), before → after: `cifar10` at batch 1 0.166 → 0.044 ms (its first product 0.131 → 0.035), `mnist-cnn` at batch 1 0.125 → 0.039 (its first product 0.103 → 0.024). A call of either is now mostly the fixed cost (step 2).

### Step 4: GPU kernels at large batches

Target: `cifar10`, `mnist-cnn` and `cifar10-cnn` at batch 128 within 1.5× of ONNX Runtime. What to change comes from step 1 (b); the candidates:

- **The tiled product's loads and blocks:** `vec4` loads from workgroup memory, and blocks of 8 × 4 or 8 × 8 results per invocation for products large enough to fill the GPU with them.
- **The convolutions as products** (`conv-tiled.js`) likewise, and the layout of the unfolded image.
- **Max pooling fused into the convolution before it** (`conv2dBias` with relu, then `maxPool`), as a rewrite rule: the pooled result is written, the full one never is. Training needs the full result for the pooling's gradient, so the rule applies where nothing reads it but the pooling (the prediction step); a rewrite that is exact (a maximum of the same values), so the CPU's bit-for-bit rule is untouched.

These kernels are training's too, so `compare.mjs` is run with every change of them, against `tests/bench/baselines/2026-11-30-gpu.json`.

Done in part (2026-12-13). Blocks of 8 rows gained about 10% on one convolution and were not kept. What was kept: a block of 4 × 4 takes neighbouring rows and columns, held in workgroup memory as `vec4`s, so that a step reads one `vec4` of A and one of B for its 16 multiply-adds instead of 8 values (`tiled.js`). GPU time at batch 128: `cifar10-cnn` 0.428 → 0.350 ms (its second convolution 0.177 → 0.133), `mnist-cnn` 0.229 → 0.179, `cifar10` 0.096 → 0.085; training steps (`compare.mjs`, the same build with and without): `cifar10-cnn` 1.76 to 1.84 → 1.57 to 1.59 ms, `mnist-cnn` 0.96 → 0.90. Max pooling fused into the convolution before it is left: the three poolings of `cifar10-cnn` take 0.033 ms, about 4% of a call.

### Step 5: Attention at inference

Target: `shakespeare` at batch 64 within 1.5× of ONNX Runtime, at batch 1 level with it.

From step 1 (b): whether the time is in `attention.rows` (an invocation per step of a head, walking the positions a tile at a time) or in the 40 dispatches around it. Candidates: LayerNormalization folded into the product after it (a rewrite of `normalize` then `dense`), the query, key and value projections as one product, and for long rows a split of the positions over a workgroup.

Done in part (2026-12-13). Attention took only 0.05 ms of the 0.68 of GPU time at batch 64; LayerNormalization took 0.18 in 15 dispatches. `variance` and `normalize` of groups of at most 256 now run in one pass, a workgroup of 64 per group (`smallGroupPass()` of `shaders/normalize.js`): 30 dispatches a call, LayerNormalization 0.050 → 0.004 ms at batch 1 and 0.18 → 0.052 at batch 64. And the scores at batch 64 are 1 MB, which a call copied three times on the host, 0.2 ms each in Node: a value read back in the run is now handed to its result as it is (`device-run.js`), and the call went from 1.88 to 1.58 ms. What remains at batch 64: the products, 0.35 ms in 13 dispatches (the query, key and value projections as one product is left for later: a rewrite of three `dense` nodes into one and three slices), the copy out of the mapped buffer and `data()`'s own (0.2 ms each), and the fixed cost.

### Step 6: CPU products of few rows

Target: `cifar10` at batch 1 on 8 threads from 0.6 ms to 0.1 ms or less.

- **(a) A kernel for products of at most 4 rows** in `"wasm"`, SIMD across output columns (`x[k]` times a run of 4 or 8 columns of row k of the weights, which are contiguous), each output's sum in float64 and in the order of k, as the rows kernel sums it. Since every output keeps its order of additions, it is bit for bit the existing kernel's, and `"js"` gets the same loop.
- **(b) The work split by output columns** across the pool's threads when there are fewer rows than threads. Each output's sum stays on one thread, in its order, so the results stay the same for any number of threads, as the rule requires. `THREAD_WORK` stays the threshold.

Done (2026-12-13), (b): a product of fewer rows than 4 per thread is a job of its own kind (`wasm.productColumns`, `"js"`'s `productColumns`), whose units are runs of columns of each row, a multiple of 8 wide, about 4 per thread (`columnChunks()` of `cpu/products.js`). (a) was not needed: a row left over already runs as blocks of 1 row by 8 columns, x[k] times 8 neighbouring columns of row k of the weights. `cifar10` at batch 1 on 8 threads, `"wasm"`: 0.64 → 0.21 ms; `"js"`: 0.72. The remaining 0.1 ms to the target is the threads' wake-up and the float64 sums (step 7).

### Step 7: CPU kernels at large batches

Target: depends on decision 1. Without it, a measured gain on `cifar10` and `cifar10-cnn` at batch 128 from blocking and packing alone (the WebAssembly plan's measurements say where the products stand against their ceiling); with it, within 2× of ONNX Runtime on 8 threads.

- Packing the weights once per plan into the order the blocks read them (they do not change between predictions), so the inner loop reads contiguously.
- For `shakespeare`: the CPU attention kernels against `cpu-attention.mjs`'s measurements, and the products around them through step 6.

Done with decision 1 (2026-12-13): the compile option `accumulate` ("float64", the default, or "float32"). It is an attribute of the products (`ACCUMULATE` of `ops/definitions/linalg.js`: matmul, matmulTransposed, dense), which a new model's graph gives every product made in it (Graph's `accumulate`, set by `model/build/` from the option), the gradients' too, which the decompositions and the rewrite to matmulTransposed pass on, and which a saved model keeps (`model/build/sums.js`; `import()` with the option replaces it). The reference then rounds each product and each addition to float32, for every float dtype but float64; `"js"` does the same (`multiplySingle()`), and `"wasm"` has a module variant that sums four columns to an `f32x4` in blocks of 4 x 16 (`SINGLE_BLOCKS`), bit for bit the reference's on any number of threads (`tests/unit/backends/float32-sums.test.js`). GPUs sum in float32 already and ignore it. `cifar10` on `"wasm"`, per call:

| | float64 sums | float32 sums |
| --- | ---: | ---: |
| batch 1, 1 thread | 0.58 | 0.22 |
| batch 1, 8 threads | 0.23 | 0.15 |
| batch 128, 1 thread | 35.5 | 12.2 |
| batch 128, 8 threads | 5.6 | 2.36 |

Against ONNX Runtime (2.99 ms on 1 thread, 0.59 on 12, at batch 128) that is 4× on one thread, short of the 2× target: packing the weights into the order the blocks read them is what remains (and the convolutions, which keep float64 sums, are not in this option yet).

The forward convolutions followed (2026-12-13): conv2d and conv2dBias have the attribute too (their gradients' ops, conv2dTranspose and conv2dKernelGradient, sum in float64); `"js"` sums one element at a time for any groups (`conv-single.js`), `"wasm"`'s convolution module has the `single` variant (one group). `cifar10-cnn` on `"wasm"` at batch 128: 152 → 60 ms on 1 thread, 27 → 9.4 on 8; at batch 1, 1.22 → 0.50 and 0.59 → 0.29 (ONNX Runtime: 14.3 ms on 1 thread, 2.04 on 12, at batch 128). The fused GELU of `shakespeare` on the CPU (step 1) is not done either.

### Step 8: Predictions in flight (decision 3: yes)

Today the model's queue runs one `predict()` at a time, each waiting for its read. A server that predicts batches in a stream could overlap the next batch's upload and the GPU's work with the last one's read: `predict()` calls that do not wait for each other, their reads resolving in order. It changes no result, only how calls overlap; whether the API should allow it is decision 3.

Done (2026-12-13). The queue already let predictions run beside each other on replicas; now also on one resource with memory of its own (`beside` of `runner.js`: a WebGPU or WebGL resource). The device's turns keep the calls' order, and a prediction's turn ends at its submit, as consecutive training steps' do (`turnEndOf()`), so the next call is recorded and sent while the results of the one before come back; a call that would change the model (`fit()`) still runs alone. In Node, per call with 8 in flight against one by one: `cifar10` at batch 1 0.29 against 0.39 ms, at batch 128 0.47 against 0.79, `mnist-cnn` at batch 128 0.37 against 0.83, the results the same bit for bit (a case of `tests/cases/webgpu/training.js`).

### Step 9: WebGL reads that wait alone

Target: a prediction on WebGL 2 in Firefox and WebKit as fast as on WebGL 1 there (0.6 and 0.3 ms for a one-unit model, against 5.9 and 30.3).

Done (2026-12-13). A bare test (draw, read into a pixel buffer, fence, flushed) showed that polling the fence is slow in every engine, Chrome's too: 0.9 ms in Chrome and 4.6 in Firefox, where reading the pixel buffer at once (which waits for the GPU) took 0.16 and 0.6, with no warning in either console. Now a read waits one task (`nextTask()`) after its submit; where the device recorded nothing meanwhile, the read waits alone and its pixel buffer is read at once; where it did (a training step's next step), the fence is polled as before. Per call, before → after, batch 1 (and the benchmark's): in Firefox, one unit 5.93 → 0.89, `cifar10` 5.98 → 0.59 (7.11 → 2.10), `mnist-cnn` 5.77 → 0.67 (6.08 → 1.97), `shakespeare` 6.20 → 1.08 (8.21 → 4.71); in Edge, one unit 0.33 → 0.28, `cifar10` 0.90 → 0.35 (1.30 → 0.75). Training on WebGL 2 in Edge (`browser.mjs`) is unchanged within its variation: `mnist-cnn` 3.39 ms a step before, 3.04 to 4.06 after. WebKit stays at 30 ms: see step 10.

### Step 10: Threads in WebKit

Target: 8 threads no slower than 1 in WebKit at any batch.

Found (2026-12-13): it is not GradWeaver's. In Playwright's WebKit on Windows every turn of the event loop to a following task is slow: `setTimeout(0)` takes 15 ms (the Windows timer's resolution), a message through a `MessageChannel` 30 ms, a `postMessage` to the window 15 ms, against 0.005 to 0.01 ms in Chrome and Firefox. Every wait that needs a task pays it there: a page waits for its threads in `Atomics.waitAsync` (15 ms a job), WebGL 2's read waits a task (30 ms). Safari on macOS has its own event loop and needs a Mac to measure; nothing is changed for the Windows port. Step 6 (b) is still measured in WebKit, where a job on threads costs a turn of the event loop.

## Decisions

Decided by the owner on 2026-12-13: 1 yes, as recommended; 2 no; 3 yes.

1. **Float32 sums on the CPU, as an option.** The CPU's products sum in float64 so that the compiled step equals the interpreter bit for bit; that halves `"wasm"`'s SIMD width and is part of why it trails ONNX Runtime by 4 to 10 times at large batches. An option (for example a compile option `accumulate: "float32"`, default `"float64"`) would let a model trade that equality for speed, the interpreter then summing in float32 too so that the rule still holds for that model. *Recommended:* yes, as an opt-in compile option, with the default unchanged, decided before step 7.
2. **Relaxed SIMD.** WebAssembly's relaxed SIMD has fused multiply-adds, which round once instead of twice: faster, and not bit for bit `"js"`'s. *Recommended:* no, while `"js"` and `"wasm"` must agree; revisit only together with decision 1, where the interpreter could not use it either.
3. **Overlapping predictions (step 8).** *Recommended:* yes, as the default behavior of `predict()` calls made without waiting for each other, since results do not change; but only after steps 2 to 5, which make a single call fast.

## Order and size

Step 2 (d) first, done; then steps 9 and 10, the other browser-only costs. Then step 1: (a) and (b) are a session together, (c) a part of one, and (d), a browser inference benchmark beside `inference.mjs` (`browser.mjs` only trains, and only in Chromium), so that every later step is measured in browsers too. Then steps 2 and 3 (a session each; they give the largest gain at batch 1, where GradWeaver trails most), step 6 (a session), step 4 and step 5 (a session or two each, sized by what step 1 shows), step 7 after decision 1, step 8 last. The README's benchmark tables and the website's pages that quote speeds change with the steps that move them.

## Results

Measured on 2026-12-13 with `inference.mjs` (GradWeaver and ONNX Runtime, each in a process of its own, warmed until two passes agree), against the baselines at commit 25ea956 (`tests/bench/baselines/2026-12-13-inference-gpu.json`, `-cpu.json`; the CPU's recorded again with the machine otherwise idle, after a first recording that ran beside tests). Milliseconds per call on WebGPU in Node:

| Benchmark | Batch | Before | After | ONNX Runtime (CUDA) |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 1 | 0.182 | 0.138 | 0.130 |
| `mnist-cnn` | 1 | 0.408 | 0.253 | 0.127 |
| `cifar10` | 1 | 0.404 | 0.191 | 0.065 |
| `cifar100` | 1 | 0.337 | 0.209 | 0.072 |
| `shakespeare` | 1 | 0.491 | 0.455 | 0.368 |
| `mnist-cnn` | 128 | 0.487 | 0.461 | 0.273 |
| `cifar10` | 128 | 0.435 | 0.417 | 0.201 |
| `cifar10-cnn` | 128 | 0.797 | 0.794 | 0.435 |
| `shakespeare` | 64 | 1.840 | 1.479 | 0.596 |

And 8 predictions in flight (step 8) cost 0.29 to 0.47 of a call made alone. In browsers, a prediction on WebGPU went from 1.4 to 1.6 ms to 0.23 to 0.9 (step 2 (d)), and on WebGL 2 in Firefox from about 6 ms to 0.6 to 1.1 (step 9). On the CPU, one thread with the default float64 sums is unchanged, as it should be; on 8 threads a prediction of one sample uses them (step 6: `cifar10` 0.64 to 0.21 ms), and with `compile.accumulate: "float32"` the products run 2 to 3 times as fast (step 7).

The goal is met for `mnist` and `shakespeare` at batch 1 (within 1.5× of ONNX Runtime) and not elsewhere. The remaining items, as a second round on 2026-12-13 found them:

- **The fixed cost of a call in Node**, about 0.13 ms: without the nudges a call takes the same (0.14 to 0.15 ms for the one-unit model either way), and a CPU profile is mostly Dawn's own submit and map; what is GradWeaver's is the error scopes (at most 0.03 ms, kept) and the chain of promises of the queue, the device's turn and the step. Nothing left to change on its own.
- **Convolutions at large batches** (step 4): the tiled product reads `vec4`s from workgroup memory now (about 20% faster, training too). Max pooling fused into the convolution before it would save the poolings' 0.033 ms of `cifar10-cnn`, about 4% of a call, for a new op with all that one needs (definition, decomposition, tests, conformance cases): not done.
- **The query, key and value projections as one product** (step 5): without an attention kernel that reads the three from one tensor, the merged product needs its weights concatenated and its result sliced, as many dispatches as it saves: not done.
- **On the CPU**: float32 sums cover the forward convolutions too (step 7). The products' loop order with the columns outside the rows, which keeps a panel of the weights in L2 instead of streaming all of them from L3 for every block of rows, measured the same within ±20% (`cifar10` at batch 128), so streaming the weights is not what limits the products, and packing them, which only makes those reads sequential, would not gain either: not done. The fused GELU of `shakespeare` calls the engine's `Math.tanh` for each element, so that `"wasm"` stays bit for bit with `"js"`; a tanh of the library's own in the reference would change what every backend calculates: a decision for the owner.
- **Safari itself** needs a Mac to measure: Playwright's WebKit on Windows has no WebGPU, and its event loop takes 15 to 30 ms to reach a following task (step 10).
