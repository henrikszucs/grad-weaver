# Plan: WebGL reviewed, fixed and documented

**Status:** done (2026-12-15): the owner said to go with it; the [decisions](#decisions) stood as proposed, and every step ran the same day, before the first release ([open question 1](#open-questions)). Fixed: two bugs that stopped models (a `concat` of more than 16 inputs, so recurrent layers of more than 16 steps; a checkpoint of float64 optimizer state on any GPU), eight more of the device and the shaders, and BatchNormalization's statistics, which ResNet-20 now trains 10.5 times faster with. Measured: ResNet-50 and GPT-2 small train on `"webgl2"`; steps 5 to 7 would not pay. [What stays open](#what-stays-open).
**Date:** 2026-12-15
**Related:** [the WebGL backends plan](2026-12-01-webgl-backends.md) and [WebGL speed](2026-12-02-webgl-speed.md) (the design and its measurements); [the solid-backends plan](2026-12-08-solid-backends.md) (the probe, int32 as indices, attention on `"webgl2"`); [the first release](../2026-12-14-first-release.md) (whose larger networks ran on `"webgpu"` and `"wasm"` only, and whose `"webgpu"` kernel work this plan brings to WebGL where it pays); [webgl.md](../../architecture/webgl.md) (the code as it is); [backend-features.md](../../architecture/backend-features.md) (what each backend lacks).

## Goal

`"webgl2"` and `"webgl"` are what a browser without WebGPU trains and predicts on. They were built and made fast in the first week of December on the benchmarks' small models, and have not been looked at as a whole since: the ops and layers catalog, the larger networks of the first release, phases, averages, generation and the imported models all came after, and were measured on `"webgpu"` and the CPUs.

This plan does three things, in this order:

1. **Review:** read the backend's code as a whole, and run on it what was only run elsewhere, so that what is wrong or slow is known and written down.
2. **Fix:** what the review finds wrong; and of what it finds slow or missing, what the [decisions](#decisions) say is worth it.
3. **Document:** so that a user knows, before choosing WebGL or being given it by `"auto"`, what runs there, how fast, and what does not.

Not a goal: WebGL as fast as WebGPU, or new features of WebGL alone. It is the fallback.

## What exists

Checked on 2026-12-15, in the sources and documents:

- **Code:** `src/backend/webgl/`, 59 files: the context and the probe, the device (`device/`), the GLSL dialects and emitter (`glsl/`, 12 files), the shaders (`shaders/`, 28 files) and their kernels (`kernels/`). Both backends are made from one description.
- **Tests:** `tests/cases/webgl/` (15 files), run in a browser only (`tests/browser/browser-webgl.test.js` in Chromium on the GPU and on SwiftShader; `browser-engines.test.js` in Firefox and WebKit); the conformance sweep on its own page; `tests/unit/backends/webgl.test.js` in Node (the layout, scratch textures, float emulations).
- **Benchmarks:** `tests/bench/browser/browser.mjs` (training), `browser-inference.mjs`, `browser-profile.mjs`, `browser-kernels.mjs` (at `mnist-cnn`'s and `shakespeare`'s shapes). Their baselines are of 2026-12-02, on a laptop with integrated AMD graphics.
- **Documents:** [webgl.md](../../architecture/webgl.md), the README's backend rows, the website's `pages/docs/backends.html`, and the labels on the website's Ops and Layers pages.

### What is known to be limited

From [backend-features.md](../../architecture/backend-features.md), "What is missing"; nothing here is new.

| Limit | `"webgl2"` | `"webgl"` |
|---|---|---|
| Runs in | browsers only | browsers only; not in WebKit (the probe refuses its WebGL 1) |
| Largest tensor | the texture size squared | 2^24 elements |
| `scatterAdd`, `indexAdd`, `gather`, `indexSelect` | a loop over every index per result element | the same |
| `cumulativeSum` | work grows with the square of a row's length | the same |
| Attention | a kernel; with `dropout` as its parts while training | always as its parts |
| `quantizedMatmul`, `dequantizedMatmul`, `dequantizedDense` | as their parts | as their parts |
| Random numbers (dropout, noise) | on the GPU | on the host |
| A new batch size | compiles its programs, 100 to 300 ms each on ANGLE over Direct3D 11 | the same |
| Assignment in place | no | no |
| NaN, the infinities, -0 | kept | not promised |
| Memory per value | 32 bits, also for narrow dtypes | four times that on float texels |
| A lost context | the resource is lost and is added again | the same |
| Tested on | Edge on an AMD GPU and SwiftShader; Firefox and WebKit, in software on Linux and CI | the same; byte texels only forced |

### What is not known

- Whether a network larger than the benchmarks' runs at all: ResNet-50, GPT-2 small and Stable Diffusion's parts were never run on WebGL. Their limits there (texture sizes, the 512 programs a device keeps, compile time of long loops, memory) are unmeasured.
- Whether what was added after 2026-12-08 runs on WebGL beyond the conformance sweep of its ops: phases and `every`, averages, generation's decoding pass, a shared BatchNormalization, imported ONNX and PyTorch models, precision plans.
- Its speed today: the baselines are two weeks and many kernels old.
- Any GPU but one integrated AMD one; any phone.

## Decisions

Proposed; each is the owner's to change.

1. **Correct before fast.** A wrong result, a crash, or a refusal without a clear message is fixed. Slowness is fixed only where a model of the release's examples meets it, or where WebGPU's fix carries over at small cost.
2. **`"webgl2"` first.** `"webgl"` (WebGL 1) gets what the shared code gives it. A kernel for WebGL 1 alone is not written: browsers with WebGL 1 and without WebGL 2 are rare, and WebKit's is refused.
3. **Large networks are measured, not promised.** If ResNet-50 or GPT-2 small does not run on WebGL, the documents say so and name the limit; lifting it is a decision after the measurement.
4. **Limits that stay are refused by name**, with what to do instead, as `"wasm"`'s are, and are listed in one place for users.
5. **Benchmarks are added, not changed** (AGENTS.md); new baselines get their own dated files.
6. **After the release or before it** is the owner's choice ([open question 1](#open-questions)). Steps 1 to 3 change no code and can run before; they tell what the release should say about WebGL.

## Steps

Each step ends with its findings written here, its tests, a rebuild where `src/` or the website changed, and a commit.

### Review

1. **The state today.** On this machine, in Chromium (or Edge) on the GPU, and in Firefox and WebKit: the WebGL tests and the conformance sweep; `browser.mjs`, `browser-inference.mjs` and `browser-kernels.mjs` for both backends and bytes. Written down: what fails or skips, and the timings beside the baselines of 2026-12-02, as a new baseline file.

    - **Done (2026-12-15).** On this machine (an RTX 3090; WebGL through ANGLE on Direct3D 11 in Edge 159 and Firefox 162, Playwright's WebKit 27.2): the WebGL cases pass in Edge on the GPU and on SwiftShader, in Firefox and in WebKit, each on `"webgl2"`, `"webgl"` and `"webgl"` on bytes (in Edge 642 pass on the GPU and SwiftShader together; the 20 skipped are the 5 cases of each `"webgl"` configuration that need NaN and -0, which it does not promise). The conformance sweep passes everywhere (1,604 cases). WebKit's WebGL 1 on Windows passes the probe and every case: the refusal stays WebKit's on Linux.
    - **Timings** (`tests/bench/baselines/2026-12-15-browser-gpu.json`, `-browser-inference-gpu.json`; [the table](../../../tests/bench/README.md#in-a-browser-2026-12-15)): `"webgl2"` trains 1.4 to 2.9 times slower than `"webgpu"` on this GPU (1.2 to 2.3 on the laptop of 2026-12-02), `"webgl"` 1.6 to 3.3 times slower than `"webgl2"`, bytes up to 12 times slower again on convolutions; `"wasm"` on one thread is 4 to 120 times slower than `"webgl2"` but on `california-housing`. A prediction of one sample takes 0.3 to 1.3 ms on `"webgl2"`. The baselines of 2026-12-02 are of another GPU; their ratios hold.
    - **Found:** in Playwright's WebKit on Windows every read of `"webgl2"` takes 30 ms (a prediction of any model), the turn of the event loop that the read waits to see whether more work follows, which that port makes 15 to 30 ms ([tests/bench/README.md](../../../tests/bench/README.md)); `"webgl"` reads at once. Not Safari's; left. And a page of the CPU backends' tests (`threads.js`: a timer must run while a step on threads computes) failed once in WebKit while other browsers ran beside it; not WebGL's.

2. **The code, read as a whole**, in four parts, each by a reviewer that did not write it, with its findings listed here by severity (wrong, fragile, slow, unclear):
    - the context, the probe and the device: state in a shared context, allocations and what a framebuffer keeps, reads and waits, errors (`getError()`, out of memory), a lost context, the program cache;
    - the GLSL dialects and values: every place GLSL ES 1.00 calculates integers in floats (the 2^24 bound and who checks it), the driver workarounds and whether each still has its test, NaN and -0;
    - the kernels: each one's `supports`, its cost against what it measures, loops whose length is a shape (compile time, and the loop limits of drivers), scratch textures;
    - what the compiler does for WebGL: placement on the host, `holdsFor()`, lowering, fusion's split to the texture units and draw buffers.
    - **Done (2026-12-15)**, by four agents, each finding checked in the code by me, the wrong ones in a browser too: [what the review found](#what-the-review-found).

3. **What was only run elsewhere.** Each on `"webgl2"` and `"webgl"`, against the CPU:
    - the features since 2026-12-08: phases (with `every`, metrics, sample weights), averages, generation's decoding pass, a shared BatchNormalization, gradient accumulation, precision plans, an imported ONNX model and a PyTorch one. The helpers that compare a GPU with the CPU exist (`tests/helpers/`, "free of Node"); the cases go into `tests/cases/webgl/`;
    - the larger networks, by a new benchmark in a browser after `large.mjs`: ResNet-50 and GPT-2 small, build, first and later step and prediction, memory. It is expected to fail somewhere; where, and with what message, is the finding;
    - single kernels at those networks' shapes, after `large-kernels.mjs` and `long-rows.mjs`: `scatterAdd`, `indexAdd`, `gather`, softmax over long rows, `cumulativeSum`.
    - **Done (2026-12-15).** The features: `tests/cases/webgl/models.js`, its checks in `tests/helpers/phased-models.js` and `file-models.js` (free of Node): phases with `every`, metrics and sample weights; averages read by `getWeights()`, `predict()` and `evaluate()`; a BatchNormalization on two paths; rotary positions with a tied output layer; int8 and int4 plans trained, a plan of narrow floats applied; a checkpoint resumed; weights in PyTorch's layout imported. Each agrees with the CPU on `"webgl2"`, `"webgl"` and `"webgl"` on bytes. Generation, gradient accumulation and an ONNX model had cases already. Phases, averages and the shared BatchNormalization had never run on any GPU: the WebGPU cases take the same checks (`tests/cases/webgpu/training.js`), and pass. **Found:** a checkpoint with float64 optimizer state did not load on a GPU (step 4).
    - **The large networks** (`tests/bench/browser/browser-large.mjs`, Edge on the RTX 3090; batch 16 for ResNet-50, 4 for GPT-2 small at a context of 1,024; medians of 3):

        | | `"webgl2"` | `"webgl"` | `"webgpu"` |
        | --- | --- | --- | --- |
        | ResNet-50, training step | 669 ms; 289 after step 4's split statistics (first step 20 s) | refused at a batch of 16: 19.3 M values | 102 ms (first 3.6 s) |
        | ResNet-50, prediction | 83 ms | — | 21 ms |
        | GPT-2 small, training step | 3.6 s (first 13 s); planned peak 11 GB | refused: its table of tokens alone is 38.6 M values, and the scores 50 M | 405 ms (first 7.1 s); 8.1 GB |
        | GPT-2 small, prediction | 1.66 s | — | 505 ms |

        Both run on `"webgl2"`; `"webgl"` refuses them by name (2^24 values), with what to do. Where the time goes (timer queries, each draw waited for): ResNet-50's normalization statistics took 406 of 587 ms of GPU time, a pixel per channel walking up to 200,704 values (fixed in step 4: 22 ms); GPT-2's step is its products (the tied output layer forward and back, 1.1 s), `attentionGrad` (0.57 s, one draw of 0.51) and `scatterAdd` (0.21 s, 7%); its prediction the output layer's product (0.60 s) and reading back 823 MB of scores. At a batch of 16 GPT-2's scores are 823 M texels, more than a 16,384² texture, and are refused by name. No plan of either network passes the program cache's 512: a later step compiles nothing.
    - **Single kernels at their shapes** (`tests/bench/browser/browser-large-kernels.mjs`, `"webgl2"`, by the clock): `gather` of 1,024 rows of GPT-2's table 0.1 ms; `scatterAdd` of 1,024 and 4,096 rows into it 46 and 183 ms; `indexAdd` of a sequence's 4,096 steps 60 ms, of 514 rows of images 40; softmax of Stable Diffusion's [1, 8, 4096, 4096] 9.6 ms, of one token's 50,257 scores 2.0; logSoftmax of [4096, 50257] 22; `cumulativeSum` of [16, 65536] 55 (of rows of 1,024 and 4,096: 3 and 5); `reduceMax` and `argMax` of [4096, 50257] 51 and 26; a layer normalization 0.07. On `"webgl"` each value past 2^24 is refused by name; `cumulativeSum` takes 25 to 98 ms there. No draw lost the context on this GPU (the longest: GPT-2's `attentionGrad`, 0.51 s); a GPU ten times slower would come near Windows' 2 s.

### What the review found

Step 2's four reviews (2026-12-15), each finding checked in the code before it was listed, the wrong ones also in a browser. **Fixed** is step 4's, with its case; the others say why they stay.

**Wrong**

| Finding | Where | State |
|---|---|---|
| A `concat` of more inputs than a draw reads (`MAX_TEXTURE_IMAGE_UNITS`, 16 here) did not compile: so a recurrent layer of more than 16 steps did not train (its gradient joins a part per step; `returnSequences` too), nor `stack`, pooling of many windows or an ONNX `Concat` of many inputs. Found by two reviewers; an LSTM of 40 steps failed on both backends | `shaders/shape.js` | **Fixed**: drawn in passes of as many inputs, each discarding the others' pixels |
| A checkpoint's float64 state (Nadam's `momentumProduct`, accumulated gradients' `gradientWeight`) was written to the device as it loaded: a `TypeError` on `"webgl2"` and `"webgpu"`, rounded to float32 on `"webgl"` | `core/runtime/variables/device-store.js` `place()` | **Fixed**: values of a dtype the device cannot hold stay on the host |
| `gl.getError()` was read once a submit; a context keeps a flag of each kind, so a second flag failed the next, unrelated submit | `context.js` | **Fixed**: every flag taken; a lost context is `ResourceLostError` |
| A buffer freed before work used it (a tensor disposed in the tick that asked for its values) failed with a bare WebGL error code | `device/index.js` | **Fixed**: refused by name, as on WebGPU |
| A value larger than a texture (or than `"webgl"`'s 2^24 values) was "could not allocate N bytes", as if memory ran out | `device/textures.js`, `allocations.js` | **Fixed**: `OutOfMemoryError` that names the limit and what to do |
| Scratch textures made before one that failed stayed allocated and counted | `device/scratch.js` | **Fixed** |
| Uploads into the application's context kept its `UNPACK_ALIGNMENT` (8 failed an image of an odd width) and its colour-space conversion | `device/state.js` | **Fixed** |
| An application context already lost was refused as one "without float32" | `context.js` | **Fixed**: refused as lost |
| `pow(x, -n)` for a whole n up to 32 took 1 / x^n, which flushes to 0 below the normal numbers (Direct3D's rule; SwiftShader too): `pow(0.0583, -31)` was Infinity, not 1.84e38. `"webgpu"` the same | `glsl/pow.js`, `webgpu/wgsl/pow.js` | **Fixed**: (1/x)^n where x^n is not normal |
| `quantize` divided as the GPU does, a · (1/b): `quantize(3e38, 1e38)` was 0, not 3 (on the RTX 3090). `"webgpu"` the same | `glsl/elementwise.js`, `webgpu/wgsl/elementwise.js` | **Fixed**: through `divF32` |

**Fragile**

| Finding | State |
|---|---|
| `"auto"` passed over a refused device but stopped at one that could not be made (a context the browser no longer gives) | **Fixed**: it goes on to the next backend |
| A context lost while a program links was reported as a shader that "did not compile" | **Fixed**: `ResourceLostError` |
| `MAX_VIEWPORT_DIMS` was never read: a viewport smaller than the texture size would leave texels unwritten | **Fixed**: the texture size is the smaller |
| The memory limit (`addResource({ memory })`) was checked after the texture was made | **Fixed**: before |
| `idiv()` (GLSL ES 1.00's integer division) corrected its quotient once: a division 2 units off in the last place (GLSL ES 1.00 promises none; the probe allows 2^-20) gave the wrong index | **Fixed**: corrected by the remainder's quotient, then by one; tested in Node to 8 units |
| On `"webgl"`, NaN turned into an integer was tested as `x != x` (`quantizeF32`) and `!(abs(x) <= L)` (`truncToWhole`), patterns ANGLE may fold | **Fixed**: `isNaNF()`; not seen wrong on the GPUs here |
| The program cache (512, trimmed to 384) recompiles a released program at once, synchronously, inside a draw: a plan of more than 512 programs would recompile every step | Open: step 3 counts programs of the large networks |
| `scatterAdd`, `indexAdd`, `cumulativeSum` and the direct reductions of other dtypes than float32 are one draw whose time has no bound: a draw past Windows' 2 s loses the context | Step 3 measures |
| Every loop's bound is a shape written into the source (GLSL ES 1.00 needs constant bounds): compile time of long loops unmeasured | Step 3 measures |
| `modI32` tests `a < 0` beside `uint(a)`, a pattern ANGLE on Direct3D 11 got wrong once | Open: passes on every GPU tested; noted |
| `gl_FragCoord` is `mediump` in GLSL ES 1.00: an fp16 one would misindex textures of 1,024 texels or wider | Open: no such device known |

**Slow** (decision 1: fixed only where a release example meets it, or WebGPU's fix carries over cheaply)

| Finding | State |
|---|---|
| normalize, variance and normalizeGrad draw a pixel per group: a BatchNormalization of few long groups (ResNet-20's 16 channels × 131,072 values at batch 128) keeps the GPU nearly idle | Step 3 measures |
| Packed products are chosen for products of one row (generation's tokens): the pack draw reads and writes all of b again | Step 3 measures |
| Blocked products and convolutions keep a copy of the whole result in scratch (GPT-2's tied head at batch 4: 4 × 196 MB) | Open: memory, not time |
| softmax walks a row three times with two pixels a row | Step 3 measures |
| Scalar constants take a texture unit each, so a weight's AdamW update with `ema` (17 inputs) is split into two draws; four with 8 units | Open: a change to fusion and both emitters |
| Kernels cast around (bfloat16 and float16 plans) keep their own texture for the plan's life; on WebGL a narrow plan saves no memory (texels are 32 bits) | Open; documented |
| The decoding pass copies each cache in and out of the plan's buffers every token (shared with WebGPU) | Open |
| Value-preserving ops on narrow floats round again; `pow2()` is a loop of 7 on GLSL ES 1.00 | Open |
| Fence and compile waits poll with `setTimeout(1)`, which a hidden tab throttles to a second or more | Open |

**Unclear**, fixed in the documents of step 11: `gather` and `indexSelect` read one index each (only `scatterAdd` and `indexAdd` loop over every index, unlike the table above); a concat's draw can write part of a texture; the pixel store reset; the dead integer branch of `div`; comparisons of int32 with floats are exact only below 2^24; the "could not allocate 0 bytes" of an out-of-memory error at a draw (now "the GPU ran out of memory for its work").

### Fix

4. **What steps 1 to 3 found wrong.** Each bug with its test in `tests/cases/webgl/edge-cases.js`. A limit that cannot be lifted gets a refusal by name before the driver's.
    - **Done (2026-12-15):** every finding listed **Fixed** [above](#what-the-review-found), each with a case that fails without it: in `tests/cases/webgl/edge-cases.js` (a concat of more inputs than a draw reads and an LSTM of 40 steps; a checkpoint of Nadam and of accumulated gradients; every error flag and a freed buffer; a value larger than the device holds; the pixel store and a lost application context; `"auto"` past a device that cannot be made), `tests/cases/webgpu/edge-cases.js` (the checkpoint) and `math-edge-cases.js` (pow and quantize, on both GPU backends), `tests/unit/backends/webgl.test.js` (`idiv()`, the concat's passes).
    - **And a slow one a release example meets** ([decision 1](#decisions)): BatchNormalization's statistics, a pixel per channel (`normalize`, `variance`, `normalizeGrad`), are split into chunks of about the square root of a group, as the reductions are (`webgl2.normalize.split` and its two kin, `shaders/normalize-split.js`; the chunks' means and squared distances combined by Chan's formula), where there are fewer than 16,384 groups of 1,024 values or more. ResNet-20 of `examples/image/cifar10/resnet.mjs` at its batch of 128: 361 ms a step on `"webgl2"` before, 34 after; on `"webgl"` 479 and 66. ResNet-50: 669 and 289 ms. Its case: `tests/cases/webgl/composite.js`.

5. **`scatterAdd` and `indexAdd` as on WebGPU**, if step 3 shows a model meets them: `"webgpu"`'s `listed` kernels (a pass links each row's indices, a pass adds along the list) took `indexAdd` from 37.1 ms to 0.9. On WebGL a draw writes each pixel once, so the linking pass needs another form (a sort, or a count per row and a search); the first-release work left it as "not small". This step starts with a measurement of that form on one shape, and stops there if it does not pay.
    - **Not done (2026-12-15), by measurement:** no release example trains on WebGL with a large table (the character models' have 65 rows; GPT-2's example runs on `"webgpu"` and `"wasm"`). At GPT-2's shapes `scatterAdd` is 7% of a step on the RTX 3090 (183 ms of 3.6 s), `indexAdd` of 4,096 steps 60 ms. Left for a GPU or a model that needs it; the risk of a long draw on a slow GPU is listed [below](#what-stays-open).

6. **The kernels that are missing on `"webgl2"`:** `attentionDropout` and its gradient (attention with dropout trains as about 25 draws where the kernel takes 4), then `quantizedMatmul` and its two relatives if a quantized model's prediction shows it. Each is measured against its parts first.
    - **Not done (2026-12-15), by measurement:** `shakespeare`'s transformer with attention's `dropout` 0.1 trains in 4.44 ms a step as attention's parts, against 4.61 without dropout on the kernel (115 MB at its peak against 93); a model of four Dense layers of 1,024 from an int8 file predicts in 0.48 ms (batch 1) and 0.72 (batch 64), as the float32 model does (0.47, 0.73): the codes' scaling fuses into a cast. Neither kernel would pay; no release example uses attention's dropout.

7. **A new batch size without new programs**, if step 1's timings show it matters (the last batch of an epoch, `predict()` at another size): sizes as uniforms for the kernels a step uses most, as WebGPU's shaders read them as parameters. Measured first: what a recompile costs a `fit()` of a small model today.
    - **Not done (2026-12-15), by measurement:** a `fit()` of a model of two Dense layers, and one with a convolution, over 1,000 samples in batches of 32 (a last batch of 8) took no longer than over 1,024 (235 and 264 ms its first epoch, 29 later); a `predict()` at a size not seen before took 18 to 96 ms once, then 1. Browsers keep compiled programs across contexts (ANGLE's cache), so a size seen before compiles little; the 100 to 300 ms a program of 2026-12-02 were of a first compile. Sizes as uniforms would not pay.

8. **What large networks need**, decided after step 3 ([decision 3](#decisions)): nothing, or a limit lifted (the program cache's size, a tensor past the texture size), or a clear refusal.
    - **Done (2026-12-15):** nothing to lift on `"webgl2"`, where both train and predict (ResNet-50 at 2.8 times `"webgpu"`'s step after step 4, GPT-2 small at 8.9 times); their programs fit the cache. `"webgl"` refuses both by name: its 2^24 values per tensor is GLSL ES 1.00's, and not lifted ([decision 2](#decisions)). A value past `"webgl2"`'s texture (16,384² here: GPT-2's scores at a batch of 16) is refused by name too.

### Platforms

9. **Other GPUs and browsers**, as far as the machines at hand reach: this machine's GPU in Chromium, Firefox (headed, as its WebGPU needs on Windows) and WebKit; the NVIDIA GPU through a headed Chromium; a device that really has byte texels or lacks `WEBGL_draw_buffers`, if one can be found. A phone and macOS need the owner's devices ([open question 2](#open-questions)). What cannot be tested is said so in the documents, as now.
    - **Done (2026-12-15), as far as this machine reaches:** its GPU, an NVIDIA RTX 3090, in Edge 159 (headless, through ANGLE on Direct3D 11: on Windows headless browsers draw on the GPU), Firefox 162 and Playwright's WebKit 27.2 (whose WebGL 1 passes the probe here); SwiftShader in Edge. The AMD laptop of 2026-12-02 was not at hand; no device with byte texels or without `WEBGL_draw_buffers` was found (both stay forced in the tests); no phone, Mac or Intel GPU ([open question 2](#open-questions)).

### Document

10. **For users**, on the website's `pages/docs/backends.html` and the README:
    - when `"auto"` gives WebGL and when it passes over it; how to see which backend a resource got;
    - what runs there another way (on the host, as its parts) and what that costs, from one table per backend, in place of the README's long cells;
    - the limits, each with its error message and what to do (a smaller batch, `"wasm"`, `compile.fallback`);
    - sharing a context with an application (three.js), a lost context and how to add the resource again;
    - the timings of step 1, beside `"webgpu"` and `"wasm"` on the same machine.
    The Ops and Layers pages' labels are checked against the registries (`npm run features --check`, and by reading them where it does not).
    - **Done (2026-12-15):** the website's backends page has a section "WebGL": when `"auto"` takes it and how to see what a resource got, what runs another way (one table for both backends), the limits with their messages and what to do, sharing a context, and the speeds of step 1 and 3 beside `"webgpu"` and `"wasm"`. The README's two long cells are short ones that link there. No op or layer changed where it runs: the labels stand (`npm run features` rewrote the tables with the split kernels).

11. **For the code:** [webgl.md](../../architecture/webgl.md) brought to the code as the steps leave it; its long paragraphs under headings cut into lists where they hold lists, so that a part can be found; `backend-features.md`'s capability table and "What is missing"; `tests/bench/README.md` for the new benchmarks and baselines.
    - **Done (2026-12-15):** `webgl.md` rewritten as lists and tables under its headings, with every fix and the split statistics; `backend-features.md`'s notes 7, 10 and 12 and "What is missing" of both backends; the bench README's new scripts and the baseline of 2026-12-15; `testing-and-tools.md` and AGENTS.md for the new helpers, cases and benchmarks.

12. **Close:** `npm run test:all`, lint, the declarations; the findings that stay open listed here with their reasons; the plan moved to `done/`.
    - **Done (2026-12-15):** `npm run test:all` (5,354 passed; the 6 that failed were two of the new cases in Firefox and WebKit: Firefox keeps only the first of two error flags and WebKit gives them in the other order, and both lose a page's oldest context sooner than Chromium; both cases fixed, and they pass in every engine), lint, the declarations.

### What stays open

Each with why it is left:

- **Long single draws on a slow GPU.** `scatterAdd` and `indexAdd` loop over every index, `cumulativeSum` over its row, and some kernels' passes are long (GPT-2's `attentionGrad`: 0.51 s on the RTX 3090). Windows resets a GPU after 2 s; no GPU at hand is slow enough to show it. Drawing such kernels in bands (`draw()`'s `rows`) with a flush between, or WebGPU's listed `scatterAdd`, would bound them.
- **The program cache** recompiles a released program at once, synchronously; no plan measured passes its 512 (ResNet-50's and GPT-2's do not).
- **Slow, and met by no release example:** softmax walks a row three times; packed products for one row (a token of generation) pack all of `b`; blocked products keep a copy of their whole result; scalar constants take a texture unit each (an AdamW update with `ema` is two draws); cast-around kernels keep a texture for the plan's life; the decoding pass copies its caches every token; narrow floats are rounded again by value-preserving ops; waits in a hidden tab are throttled.
- **Driver patterns not seen wrong here:** `modI32`'s `a < 0` beside `uint(a)`; `gl_FragCoord`'s `mediump` on GLSL ES 1.00.
- **Playwright's WebKit on Windows** reads `"webgl2"` 30 ms late (its event loop); not Safari's, and not changed.
- **Platforms:** phones, macOS, Intel GPUs, a WebGL 1 with byte texels or without `WEBGL_draw_buffers` ([open question 2](#open-questions)); models on several WebGL resources (`distribution`) are not tested.

## Open questions

1. Before the first release or after it? Proposed: steps 1 to 4 before (a release should not claim a backend that fails on what its examples do), the rest after.
    - All of it ran before (2026-12-15): the owner said to go with the plan, and the steps after 4 ended in measurements, but the split statistics, which a release example needed.
2. Which devices can the owner test by hand: an Android phone, an iPhone or a Mac, a machine with an Intel GPU? Without them the documents keep saying "not tested".
    - Still open: the documents say "not tested" for each.
3. Is WebGL 1 worth keeping as a backend of its own, given [decision 2](#decisions) and that WebKit's is refused? Keeping it costs the GLSL ES 1.00 dialect in every shader; dropping it loses old devices nobody has tested. Proposed: keep, and decide after step 9 shows what still runs it.
    - Kept (2026-12-15): WebKit's WebGL 1 on Windows passes the probe and every case, ResNet-50 trains on `"webgl"` at a batch of 8, and the dialect cost nothing this review had to work around. Nothing showed a device that has WebGL 1 alone.
