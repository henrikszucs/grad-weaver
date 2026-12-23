# Plan: WebGPU's speed (attention by tiles, slices read where they are used, the products' blocks, reductions)

**Status:** in progress. The owner asked on 2026-12-22 for a plan of the web's speed, the second of the release's priorities after the desktop's, and for its steps to be done one after the other. Step 1 done (2026-12-22): measured, [where the time goes](#where-the-time-goes-measured-2026-12-22), and the tool that compares `"webgpu"` with `"vulkan"` kernel by kernel (`tests/bench/zoo/zoo-beside.mjs`). Step 2 done (2026-12-22): float32 attention by tiles on `"webgpu"`, heads of 64 in tiles of 16 rows; predictions of the transformers 3 to 36% faster, their training 0 to 5%. Step 3 done (2026-12-23): slices read where they are used; on `"webgpu"` the LSTM's and the GRU's predictions 58 and 72% faster in Node, their training steps 27 and 36%, and on `"vulkan"` too. Step 4 done (2026-12-23): the products' blocks of 8 rows where the adapter's workgroup memory holds them, a split product's passes in 4 × 4, and blocks of 4 × 4 down to 64 workgroups; the translator 16% faster to train and 25% to predict, BERT-base and GPT-2 4%.
**Date:** 2026-12-22
**Related:** [time between kernels on `"vulkan"`](done/2026-12-22-vulkan-time-between-kernels.md), [faster than PyTorch](done/2026-12-16-faster-than-pytorch.md), [float32 products and attention](done/2026-12-21-float32-products-and-attention.md) (the kernels by tiles, on `"vulkan"` and `"cuda"`), [the zoo's gaps and float32](done/2026-12-21-zoo-gaps-and-float32.md), [the model zoo](done/2026-12-20-model-zoo.md) (`zoo/zoo-browser.mjs`), [docs/architecture/webgpu.md](../architecture/webgpu.md)

## Goal

`"webgpu"` is what a page has, in Chromium, Firefox and Safari, and in Node, Deno and Bun through Dawn. Its kernels are the WGSL that `"vulkan"` and `"cuda"` compile too, so on one GPU the difference between `"webgpu"` and `"vulkan"` is what WebGPU lets the kernels use and what sending work through it costs. On the RTX 3090 that GPU runs both: what `"vulkan"` does there that `"webgpu"` does not is the measure of what is left.

**Done when**, on the RTX 3090, in Chromium (`zoo/zoo-browser.mjs`) and in Node (`zoo/zoo.mjs --backends webgpu,vulkan`), the same hour: float32 attention runs by tiles on `"webgpu"` where the adapter has subgroups (the transformers of the zoo, their heads of 64 included); the zoo's transformers, convolutional networks and U-Net train and predict on `"webgpu"` in no more than 1.1 times `"vulkan"`'s time; the recurrent networks' slices are read by the kernels that use them, so that their steps make no copy of a slice; and what is left (the host's cost of a dispatch and of a byte written, which `"vulkan"`'s replays do not pay) is named here with its measurement. The products' blocks and the reductions of `"vulkan"` are measured on `"webgpu"` and taken where they are faster.

## Where it stands

Milliseconds of a float32 training step / a prediction (the zoo's batch), on the RTX 3090 (NVIDIA's driver 621.01): `"webgpu"` in Chromium 159 (`2026-12-22-webgpu-zoo-browser.json`, `zoo-browser.mjs --batches 10 --runs 2 --warm-up 4`), `"webgpu"` in Node 26.13 through Dawn (the `webgpu` package 0.6.2, on Direct3D 12) and `"vulkan"` (`2026-12-22-webgpu-zoo.json`, `zoo.mjs --backends webgpu,vulkan --precisions float32`), and Chromium's as a multiple of `"vulkan"`'s (above 1, `"webgpu"` is slower):

| Network | Chromium | Node, `"webgpu"` | Node, `"vulkan"` | Chromium / `"vulkan"` |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 (32 × 32, batch 128) | 4.95 / 1.67 | 4.93 / 1.65 | 4.40 / 1.27 | 1.13 / 1.31 |
| ConvNeXt-Tiny (batch 64) | 203.4 / 58.4 | 200.1 / 58.5 | 192.0 / 57.3 | 1.06 / 1.02 |
| DeiT-tiny (batch 128) | 128.3 / 48.2 | 128.3 / 48.9 | 133.7 / 36.1 | 0.96 / 1.34 |
| BERT-base (128 tokens, batch 32) | 169.7 / 55.4 | 169.3 / 55.9 | 159.6 / 49.1 | 1.06 / 1.13 |
| GPT-2 small (256 tokens, batch 8) | 131.1 / 42.6 | 131.6 / 41.9 | 122.3 / 40.8 | 1.07 / 1.04 |
| U-Net (128 × 128, batch 16) | 36.2 / 11.4 | 35.5 / 11.5 | 34.1 / 10.8 | 1.06 / 1.06 |
| Translator (batch 64) | 17.6 / 5.13 | 17.6 / 5.26 | 13.7 / 3.76 | 1.29 / 1.36 |
| LSTM (200 steps, batch 32) | 8.30 / 6.18 | 12.42 / 8.40 | 7.05 / 1.93 | 1.18 / 3.20 |
| GCN (Cora's size) | 3.36 / 0.61 | 2.11 / 0.49 | 1.27 / 0.32 | 2.65 / 1.91 |

So the large networks run on `"webgpu"` at 0.96 to 1.13 times `"vulkan"`'s time in training and 1.02 to 1.34 in prediction, the same in Chromium as in Node; DeiT-tiny trains faster on `"webgpu"`. The networks of many small dispatches lose most: the LSTM's prediction takes 3.2 times `"vulkan"`'s, the GCN's step 2.7 times. In Chromium against 2026-12-20's baselines (before the zoo's gaps were closed on 2026-12-21), BERT-base's step went from 194.0 ms to 169.7, GPT-2's from 148.1 to 131.1, DeiT-tiny's from 146.5 to 128.3, ConvNeXt-Tiny's from 839 to 203.

In 16 bits `"webgpu"` is no faster (`zoo.mjs --precisions float32,bfloat16,float16`, Node): BERT-base's step 166.6 ms in float32, 175.1 in bfloat16, 167.3 in float16; DeiT-tiny's 127.5, 144.8 and 135.8; ResNet-18's 4.84, 5.19 and 5.17; the U-Net's 35.3, 36.1 and 35.5. WebGPU has no matrix units (the RTX 3090's tensor cores, which make `"vulkan"`'s and `"cuda"`'s bfloat16 two to three times as fast as their float32), and this GPU calculates f16 no faster than f32 without them; bfloat16 is held in f32 on `"webgpu"`, so a plan in it only adds its roundings.

## Where the time goes (measured, 2026-12-22)

`zoo/zoo-beside.mjs` (new) times a training step or a prediction of the zoo's networks on `"webgpu"` and on `"vulkan"` by the clock, then their dispatches by the GPU's timestamps, kernel by kernel, side by side: on `"webgpu"` through a GPUDevice of its own with `timestamp-query` and Dawn's timestamps unrounded (`disable-dawn-features=timestamp_quantization`: Dawn rounds them to 2^16 ns otherwise, so that a kernel of a few microseconds read 0 or 65.5), each dispatch in a pass of its own (which makes the small kernels longer on Direct3D 12: their sum is not the step's time). What it found, by kernel (GPU ms / dispatches, `"webgpu"` against `"vulkan"`):

- **Attention.** `"vulkan"` runs float32 attention by tiles (`attention.tiles`, `attentionGrad.tiles`), which `"webgpu"` lacks: they need subgroups that shuffle, and more workgroup memory than WebGPU's default 16 KB. `"webgpu"` runs attention as its parts: DeiT-tiny's prediction spends 16.1 ms in `softmax.rows`, 5.4 in `matmulTransposed.tiled` of the scores and 0.5 in transposes, where `"vulkan"` spends 4.6 in `attention.tiles`; that is the whole difference of its prediction (48.0 ms against 35.4). BERT-base's prediction: 4.9 + 1.7 + 0.4 ms against 1.6. In training, `attentionGrad.rows` and the products of its parts on `"webgpu"` against `attentionGrad.tiles` (the translator: 1.38 ms against 0.48).
- **Slices.** The LSTM's step copies 999 slices (`slice.copy`: the input of each of 200 steps, and its four gates), as many on both backends, in 1,599 dispatches of a prediction: 2.86 ms of GPU time on `"webgpu"` (0.51 on `"vulkan"`, whose dispatches are cheaper) and, by the host's profile, most of the host's time.
- **The host's side of a dispatch.** A profile of the LSTM's predictions in Node (`node:inspector`, 50 µs) puts 2.5 ms of each prediction's 9.8 in Dawn's native calls that record its 1,599 dispatches (`setPipeline`, `setBindGroup`, `dispatchWorkgroups`: 1.6 µs a dispatch) and 2.0 ms in `queue.submit()` of them (1.2 µs a dispatch: Dawn records the Direct3D 12 commands there), where `"vulkan"` replays recorded command buffers and pays nothing of it. Chromium's is cheaper than Node's (the LSTM's step 8.3 ms against 12.4), still about 2.8 µs a dispatch of a prediction.
- **A byte written.** The GCN's step writes its graph's 15.5 MB of features (the benchmark feeds the graph each step): `queue.writeBuffer()` takes 1.39 ms of the step in Node (11 GB/s), `"vulkan"`'s copy into mapped memory 0.66 ms; in Chromium the write goes through the GPU process too (the step 3.36 ms).
- **Reductions.** `"vulkan"` sums in one pass where `"webgpu"` takes two (`deviceFence`: the last workgroup adds the others' sums, which WebGPU's memory model does not allow), and its generator reads the element-wise work before a sum (`reduceSum.ofFused`) and joins a mean and a variance (`statistics.moments`): ConvNeXt-Tiny's step makes 240 dispatches of `reduceSum.split` on `"webgpu"` against 55 and 65 of `ofFused`, DeiT-tiny's 246 against 63; the GPU's time of them is about the same (DeiT-tiny: 5.5 ms against 1.8 + 5.5).
- **Products.** `"webgpu"`'s tiled products are as fast as `"vulkan"`'s or faster: DeiT-tiny's `dense.tiled` 14.0 ms against 21.9, GPT-2's 19.8 against 24.5 (`"vulkan"` may take blocks of 8 × 8 there, which WebGPU's default workgroup memory does not hold, and makes fewer workgroups: `parallelWorkgroups` 64 against 256; step 4 finds out which); `matmulTransposed.split` 9.0 against 7.3 on GPT-2, ConvNeXt's 33.9 against 29.0.
- **The rest.** More element-wise kernels on `"webgpu"` (GPT-2: 420 dispatches of generated kernels against 245, 15.3 ms against 9.8): `"vulkan"`'s generator finishes products with the work after them only on its matrix units, so in float32 the difference is the prologues and statistics above. The depthwise convolutions of ConvNeXt-Tiny: 10.25 ms against 7.39.

The adapters, by `requestAdapter({ powerPreference: "high-performance" })`: Chromium 159 on the RTX 3090 (Direct3D 12) and Dawn in Node offer `subgroups` (sizes 32 to 32), `subgroup-size-control`, `shader-f16` and `timestamp-query`, and 32 KB of workgroup memory (`maxComputeWorkgroupStorageSize` 32,768: Direct3D 12's most). Firefox 162 headless offers no adapter on Windows.

## Design

### Attention by tiles on `"webgpu"`

The kernels of `src/backend/vulkan/kernels/attention-tiles.js`, `attention-grad-tiles.js` and `attention-keys-tiles.js` (since step 2 in `src/backend/webgpu/shaders/`) are WGSL; they are registered for `"vulkan"` and `"cuda"` alone (`register.js`) because they need what WebGPU gives only on request: subgroups that shuffle (`subgroupShuffleXor`, the `subgroups` feature, with `enable subgroups;` in the source), the 8 invocations of a row in one subgroup (subgroups of at least 8: `subgroupMinSize` of the adapter's info), and their workgroup memory: 26 KB for heads of 32 and 42 KB for heads of 64 (the forward pass), 23 and 39 KB (the gradient's second pass), 28 and 44 KB (its third). A `"webgpu"` device asks for `subgroups` where the adapter has it, and for the adapter's `maxComputeWorkgroupStorageSize`; its target says so as `"vulkan"`'s does (`shuffles`, `subgroupSize`, `sharedPerBlock`).

Heads of 32 then fit as the kernels are. Heads of 64 (DeiT-tiny's, BERT-base's, GPT-2's, SmolLM's: most transformers') do not fit Direct3D 12's 32 KB, so the kernels get a second geometry: the walked dimension's tiles of 16 rows in place of 32, each invocation taking 2 columns of a tile in place of 4 (the forward pass 30 KB, the gradient's second pass 28 KB, its third 31 KB). A kernel takes 4 columns where its memory fits, else 2, else it does not take the node. `"vulkan"` and `"cuda"` keep 4 (their GPUs have 48 KB and more), and their kernels' source stays what it is.

### Slices read where they are used

A slice is a copy; the kernel that reads it could read its source instead, at the slice's offset. The fusion groups element-wise work of one shape; a slice whose source comes from outside a group, read by work of the group, can become a member of it that reads the source through the slice: an input of the group read at an offset with the source's strides, where an input is now read with broadcast steps. The generated kernels of the GPU backends (`webgpu`'s, `vulkan`'s, which `"cuda"` compiles) learn to read such an input; the CPU's emitter and WebGL's are left as they are (their `canFuse` says no to a slice), so the CPU's results do not move. The LSTM's 999 slice copies a step then go: its four gates are read from the sum of its products, and each step's input from the projected sequence. The GRU and the simple recurrent layer gain the same.

### The products' blocks and the reductions

With the adapter's workgroup memory, `"webgpu"`'s products could take `"vulkan"`'s blocks of 8 × 8 (tiles of 128 take 16.9 KB in f32), and its generator could take `"vulkan"`'s reduction prologues and joined statistics, which need no fence. Each is measured on the zoo's networks and the benchmarks with it and without, and taken only where it is faster: `"webgpu"`'s products are already faster than `"vulkan"`'s at some shapes.

## Steps

1. **Measure** (done, 2026-12-22): [where the time goes](#where-the-time-goes-measured-2026-12-22); `zoo/zoo-beside.mjs`, `tests/bench/shared/webgpu-timing.mjs` (timestamps of many dispatches through several query sets); the baselines `2026-12-22-webgpu-zoo.json` and `2026-12-22-webgpu-zoo-browser.json`.
2. **Attention by tiles on `"webgpu"`** (done, 2026-12-22): the kernels moved to `src/backend/webgpu/shaders/` (`attention-tiles.js`, `attention-grad-tiles.js`, `attention-keys-tiles.js`, `attention-tile-parts.js`) and are registered by `kernels/list.js` for the three backends. A `"webgpu"` device asks for `subgroups` and the adapter's `maxComputeWorkgroupStorageSize`, and its target has `shuffles`, `subgroupSize` (the adapter's `subgroupMinSize`) and `sharedPerBlock`; the Shader writes `enable subgroups;` where a line calls a subgroup function, and `uniformLoad()` (`workgroupUniformLoad`) where the key pass starts its walk from a workgroup variable, which WGSL's uniformity analysis wants before a barrier (Dawn refused the shader otherwise). The forward pass and the gradient's two walks take tiles of 16 rows where 32 do not fit (`tileOf()`): heads of 64 in WebGPU's 32 KB, and on lavapipe's 32 KB, where they went to the row kernels before. `"vulkan"`'s and `"cuda"`'s sources stayed as they were: 42 sources of 12 shapes, written out before and after, are the same. A new case of `tests/cases/webgpu/kernels.js` runs heads of 32 and 64 in tiles of 32 and 16 (the device as it is, and with 32 KB of workgroup memory), with masks, the causal mask and steps that see nothing, against the interpreter: in Node, in Chromium (SwiftShader's subgroups of 4 skip it), on lavapipe and on the RTX 3090 on `"vulkan"` and `"cuda"`. The conformance sweep has a case of heads of 32 for `attention` and for `attentionGrad` (`tests/cases/conformance/products.js`), which the kernels by tiles take where the subgroups shuffle; its other cases, heads of 3 and 4, keep the row kernels. They run in float32 and float64 alone: in 16 bits the gradient's difference of two sums of 32 terms is a step of the dtype in the interpreter's own decomposition, beyond the sweep's tolerance (in bfloat16, 0.17 at a causal first step, whose gradient is 0, where `"cuda"`'s matrix units gave 0; the gate's first run failed there).

   Measured ([the benchmarks' notes](../../tests/bench/README.md), `2026-12-22-webgpu-tiles.json`, `2026-12-22-webgpu-tiles-browser.json`; ms of a step / a prediction, and Chromium's as a multiple of `"vulkan"`'s):

   | Network | Chromium, before | Chromium | Node, `"webgpu"` | Node, `"vulkan"` | Chromium / `"vulkan"` |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | DeiT-tiny | 128.3 / 48.2 | 124.6 / 31.1 | 123.8 / 31.1 | 133.1 / 35.8 | 0.94 / 0.87 |
   | BERT-base | 169.7 / 55.4 | 170.8 / 50.5 | 168.7 / 50.5 | 158.7 / 48.6 | 1.08 / 1.04 |
   | GPT-2 small | 131.1 / 42.6 | 127.3 / 39.9 | 126.5 / 38.7 | 121.2 / 40.5 | 1.05 / 0.99 |
   | Translator | 17.6 / 5.13 | 16.8 / 4.99 | 16.8 / 5.13 | 13.7 / 3.90 | 1.23 / 1.28 |
   | SmolLM-135M | | 168.5 / 52.6 | 163.7 / 53.2 | 151.3 / 49.3 | 1.11 / 1.07 |

   Predictions gain most (DeiT-tiny's 36%, now faster than `"vulkan"`'s), training 0 to 5%: on the GPU the kernels by tiles take 1.4 to 1.5 times `"vulkan"`'s, in tiles of 32 as in tiles of 16 (`zoo-beside.mjs`: BERT-base's `attentionGrad.tiles` 12.7 ms against 8.8, the translator's heads of 32 0.68 against 0.48), so BERT-base's gradient by tiles costs what its decomposition did. Neither Dawn's robustness nor its zeroing of workgroup memory is the cause (each turned off, the same times): the WGSL is the same, and what is left is what Dawn and Direct3D 12 make of it, named in step 6. The translator's gap is elsewhere: its generated kernels and sums (steps 4 and 5).
3. **Slices read where they are used** (done, 2026-12-23): a pass after fusion, the last of a device's (`src/core/compiler/views.js`, from `executable/sides.js`), drops a slice on the device whose part only plain fused groups read, itself or through more slices and reshapes on the device, and the reshapes after it: each group reads the value the first slice starts from, at the slices' offsets and with that value's strides (the unit's `views`: value → `{ source, chain }`). The generators of `"webgpu"`, `"vulkan"` and `"cuda"` say which units read so (`canView()` of `src/backend/gpu/elementwise.js`: not one that finishes a product, works out the work before a reduction or joins statistics), and both emitters load such an input through its chain (`viewIndex()` of `wgsl/indexing.js`, in `wgsl/group-inputs.js`, which they now share); a source that serves every batch size reads the offsets from its parameters as it does its other numbers. A part that leaves the step, that other work reads (a product, the host) or that is of a variable keeps its slice, and the CPU backends and WebGL read no views. Of a training step's slices (`plan()` on `"webgpu"`), the LSTM's 999 went (its 3,240 steps to 2,041), the GRU's 1,402 to 5 (3,669 steps to 2,072), and a few of the transformers' (SmolLM-135M's 330 to 300, GPT-2's 36 to 24) and of ResNet-18's (8 to none). The tests: `tests/unit/compiler/views.test.js` (the pass), `tests/unit/backends/gpu-views.test.js` (a view's index against the coordinates it stands for; group shaders with views compiled for `"vulkan"` and `"cuda"`), and two cases of `tests/cases/webgpu/` (an LSTM's step through views against the interpreter, in float32 and int32; a step whose shaders serve every batch size), in Node, on lavapipe and on the RTX 3090 on `"vulkan"` and `"cuda"`.

   Measured ([the benchmarks' notes](../../tests/bench/README.md), `2026-12-23-webgpu-views.json`, `2026-12-23-webgpu-views-browser.json`; ms of a step / a prediction, before from a worktree of step 2's commit, in Node the better of two rounds alternated with after, the same hour):

   | Network | Chromium, before | Chromium | Node, `"webgpu"`, before | Node, `"webgpu"` | Node, `"vulkan"`, before | Node, `"vulkan"` |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | LSTM | 8.82 / 6.22 | 6.97 / 2.76 | 12.02 / 8.44 | 8.74 / 3.50 | 6.65 / 1.92 | 4.13 / 1.33 |
   | GRU | 9.06 / 6.67 | 6.12 / 1.98 | 12.08 / 9.41 | 7.77 / 2.59 | 7.23 / 1.92 | 3.89 / 1.06 |
   | Translator | 16.83 / 5.01 | 16.67 / 4.89 | 16.63 / 4.98 | 16.60 / 5.06 | 13.56 / 3.90 | 13.60 / 3.78 |
   | SmolLM-135M | 168.91 / 52.53 | 168.50 / 52.50 | 162.40 / 52.57 | 162.23 / 52.55 | 150.83 / 48.99 | 150.78 / 49.01 |
   | ResNet-18 | 5.10 / 1.68 | 5.09 / 1.68 | 4.86 / 1.68 | 4.79 / 1.64 | 4.36 / 1.23 | 4.32 / 1.23 |

   An LSTM's prediction is 600 dispatches on both backends, 1,599 before on `"webgpu"`; their GPU time is 1.52 ms on `"webgpu"` against 1.23 (`zoo-beside.mjs lstm --predict`), so what is left of its 3.5 ms against `"vulkan"`'s 1.3 is the host's cost of a dispatch through Dawn (step 6). Its training step makes 205 more generated kernels on `"webgpu"` (1,021 against 816).
4. **The products' blocks** (done, 2026-12-23): the device's target is a file of its own (`src/backend/webgpu/device/target.js`, out of `device/index.js`, which step 2 had taken past 250 lines), and where the adapter's workgroup memory holds tiles of 128 (Direct3D 12's 32 KB, which the device asks for since step 2) its `largestBlock` is 8: blocks of 8 × 8 and 8 × 4 results an invocation, by `"vulkan"`'s rule (over sums shorter than 2,048 terms only where they make four times the parallel workgroups). Measured as variants against step 3's commit, alternated: the networks by the clock, kernel by kernel (`zoo-beside.mjs`), and their products one shape at a time (several products of the networks' sizes a step, a scratch tool):
   - **Blocks of 8 rows** made GPT-2's head (2,048 × 768 × 50,257) 15% faster and BERT-base's feed-forward layers 3 to 6%, but a split product's passes, which take 8 × 4 by the same rule (`largeSplits` of `shaders/matmul.js`), took up to half as long again at DeiT-tiny's weights' gradients (sums of 25,216 terms into 192 × 768: its `matmulTransposed.split` 19.5 ms of a step to 24.6, the step 4% slower). `"webgpu"`'s split passes keep 4 × 4 (the target's `largestSplitBlock`, which `"vulkan"` and `"cuda"` do not set).
   - **`"vulkan"`'s 64 workgroups** (its `parallelWorkgroups`, here for the splits too) made the translator's prediction 21% faster, and DeiT-tiny's step 20% slower and ResNet-18's 9%. The translator's projections (2,048 × 256 × 256) make 128 tiles of 4 × 4, too few for 256 workgroups, and took three times as long in blocks of 2 × 4, which hold no vec4s (0.066 ms against 0.023); blocks of 8 rows for 64 workgroups took DeiT-tiny's sums of 192 terms (17 to 53% slower). So blocks of 4 × 4 aim at 64 workgroups (the target's `smallBlockWorkgroups`, `blockingOf()` of `shaders/blocks.js`), and blocks of 8 rows, the smaller blocks and the splits at 256, as before. A first rule that let the smaller blocks make 64 too took the GCN's products of 16 columns into blocks of 2 × 1, its prediction 6% slower in Node (the LSTM's 4%).

   An adapter that runs on the CPU keeps blocks of 4 × 4 (`isSoftware()` of the target, from the adapter's info, as WebGL tells its renderers: SwiftShader, lavapipe, WARP): the gate's first run timed out in Chromium on SwiftShader, where a shader of blocks of 8 rows did not compile in five minutes and the page crashed; in 4 × 4 the products of the case below compiled in 0.6 s.

   The tests: `tests/unit/backends/webgpu-target.test.js` (the target from an adapter's limits and info; the blocks at the networks' sizes; a split product's passes), and the products in the largest blocks (`tests/cases/webgpu/products.js`, moved from `cases/vulkan/`), now on `"webgpu"` too, in Node and in a browser (7.8 s on SwiftShader, 3.9 on the RTX 3090).

   Measured ([the benchmarks' notes](../../tests/bench/README.md), `2026-12-23-webgpu-blocks.json`, `2026-12-23-webgpu-blocks-browser.json`: all nine with the rule as taken, once; ms of a step / a prediction, before from a worktree of step 3's commit, alternated with after the same hour, in Node the better of two rounds; ConvNeXt-Tiny, DeiT-tiny, BERT-base and GPT-2 from the run of the first rule, whose blocks are the same for their products, the others from that of the rule as taken):

   | Network | Chromium, before | Chromium | Node, before | Node |
   | --- | ---: | ---: | ---: | ---: |
   | ConvNeXt-Tiny | 204.47 / 58.63 | 201.68 / 57.33 | 198.12 / 58.18 | 195.48 / 56.81 |
   | DeiT-tiny | 124.77 / 31.17 | 124.17 / 30.83 | 123.31 / 30.92 | 122.94 / 30.61 |
   | BERT-base | 172.11 / 50.94 | 165.83 / 48.71 | 170.22 / 50.67 | 163.78 / 48.44 |
   | GPT-2 small | 128.55 / 39.98 | 123.67 / 38.15 | 127.74 / 39.21 | 123.32 / 37.08 |
   | Translator | 16.89 / 5.00 | 14.10 / 3.66 | 16.70 / 5.02 | 14.01 / 3.77 |
   | ResNet-18 | 5.06 / 1.68 | 4.88 / 1.67 | 4.77 / 1.64 | 4.75 / 1.63 |
   | U-Net | 36.01 / 11.57 | 35.99 / 11.45 | 35.06 / 11.38 | 35.08 / 11.31 |
   | LSTM | 6.96 / 2.79 | 6.83 / 2.81 | 8.44 / 3.54 | 8.62 / 3.41 |
   | GRU | 6.31 / 2.04 | 6.08 / 2.02 | 7.70 / 2.45 | 7.81 / 2.46 |
   | GCN | 3.27 / 0.58 | 3.31 / 0.56 | 2.13 / 0.50 | 2.21 / 0.50 |

   The recurrent and graph networks, whose products are small, move within 4% either way, as their repeated runs do. `"vulkan"` keeps its rule, though DeiT-tiny's `dense.tiled` takes 21.9 ms of its step there against 14.0 on `"webgpu"` (step 1): blocks of 8 × 8 over sums of 192 terms, which took longer here too; its blocks are for a plan of its own.
5. **Reductions**: `"vulkan"`'s prologues and joined statistics on `"webgpu"`, measured; taken where faster.
6. **Measure the goal again**, in Chromium and in Node, the same hour; the README's and the website's tables, `docs/architecture/webgpu.md`, `backend-features.md`; what is left named.

## Decisions (proposed)

1. **Attention by tiles only where the adapter has subgroups.** Without them (Firefox, Safari, older browsers) attention stays as its parts, as now: results agree either way within float32's precision.
2. **The adapter's workgroup memory is asked for on every device**, not only in compatibility mode: a device asks for what its adapter has, as it does for the buffers' sizes. A device given by the application keeps its own limits, and its kernels follow them.
3. **No matrix units on `"webgpu"`** in this plan: WebGPU has none (Chromium's subgroup matrices are behind a flag and change); 16-bit plans on `"webgpu"` save memory, not time, and the documents say so.

## Open questions

1. Subgroup matrices (`chromium-experimental-subgroup-matrix`): when they ship, bfloat16's and float16's products on the matrix units in a browser.
2. The order of invocations in a subgroup: the kernels by tiles take a row's 8 invocations to be neighbours in one subgroup, as `"vulkan"`'s do; WebGPU does not promise it, and the GPUs of other vendors are not here to test.
3. Firefox's and Safari's WebGPU: whether they offer subgroups, and their cost of a dispatch.

## Risks

- Kernels shared with `"vulkan"` and `"cuda"`: a change to the tiles' geometry must leave their sources as they are, so that what was measured there stays (step 2 compared them before and after, by hand).
- WebGPU's validation of subgroups differs between Dawn's versions (Node's `webgpu` package and Chromium's): the kernels are tested in both.
- The goal's 1.1 holds on this GPU: on others (integrated GPUs, Apple's) the costs differ, and are not measured here.
