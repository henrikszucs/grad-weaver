# Plan: The code review of 2026-12-09

**Status:** implemented (2026-12-10), all six steps: the tests by category with their runner, the backend feature list, the dependency tool, and every finding marked *done* below, each bug with its test and each refactoring held by a comparison of what must not change. Open: CPU-8, which waits for the owner, and the few parts of findings that the lines below say were left, with their reasons.
**Date:** 2026-12-09

## Goal

A review of the whole repository, by area, with four aims: tests sorted by kind so that development runs only the essential ones; source that is as simple and as efficient as it can be, in a structure that explains itself; one tool that checks and installs what development and the tests need on Windows, macOS, Linux and WSL; and a list, derived from the code, of what each backend implements and lacks.

Seven reviewers read `src/` in full, an area each, and confirmed what they suspected with scripts before reporting. They found no wrong result in any kernel or reference kernel: about 12,500 random cases of the CPU kernels at full precision, 15,758 builds of the conformance cases over all 21 swept dtypes in the interpreter, and 28,873 damaged model files gave nothing. What they found is below: some real defects around the edges (plans, the remote channel, caches on the GPUs, option checks), measured costs, dead code, and a good deal of the same logic written twice.

## What was done outside `src/`

1. **Tests by category** ([testing-and-tools.md](../architecture/testing-and-tools.md)): `tests/unit/` (by part), `conformance/`, `gpu/`, `browser/`, `reference/`, `datasets/`, `package/`, `website/`, with `helpers/` and `cases/` beside them; `tests/run.js` runs them and `tests/categories.js` declares them. `npm test` is the development set (unit and conformance: 1,032 tests in 27 s, no build), `npm run test:changed` what a change can have touched, `npm run test:all` everything. `npm run test:wasm` no longer runs the browser files a second time for nothing. Every file gives the counts it gave before the move.
2. **The backend feature list**: [backend-features.md](../architecture/backend-features.md), whose tables of dtypes and ops by backend are generated from the registries (`npm run features`; `--check` fails where they are stale). It found the website's Ops page wrong about `argMax` and `argMin` on `"webgl"`, and the README's `"webgl"` row wrong about attention.
3. **The dependency tool** (`npm run dependency`, `src/dependency/`): see step 3 below.

## Findings

The ids are the reviewers'. *done*: implemented, a bug with its test. *open*: sound, recorded, not done. *owner*: a decision for the owner. Sizes: S, M, L.

### Core (`src/core/`)

- **CORE-1** efficiency, *done*. `BufferPool.release()` (`runtime/executable/memory.js`) walks every holder for every unit, so preparing a plan is quadratic in its units: an LSTM of 1600 steps spent 5.0 of 5.4 s there, and its first epoch took 6.0 s where 0.8 s serves. Invert `lastUse` into position → values at construction; release in today's order, so that plans stay identical.
- **CORE-2** efficiency, *done*. Every run copied each assigned value, and on `"wasm"` the store copied it again: 11% of a step of a 5.8M-weight MLP at batch 32, 34% at batch 4. A store that copies on `set()` now says so (`copiesOnSet`), and the run (`host-run.js`) hands it a value uncopied where that value is in the plan's own memory, which no variable's region and no assignment is. The copies, the store's `set()` and the garbage collector together went from 19.7 to 5.4 ms a step at batch 32. A test swaps variables, assigns a view and one value to two variables, and fetches assigned reads, against the interpreter.
- **CORE-3** bug, *done*. `gradients()` returns a gradient of the wrong shape where an empty slice precedes a non-empty one at the same start (`autodiff.js`, `join()`): x of `[6]` sliced `(1, 0)`, `(1, 2)`, `(4, 2)` gives `[8]`.
- **CORE-4** efficiency, *done*. `drawOnHost` (`tensor/pixels.js`) builds four layouts per pixel: 131 to 165 ms at 1024×1024 where a direct loop takes 7 to 11 ms.
- **CORE-5** bug, *done*. The interpreter applies assignments before it copies the fetches, so on a store that sets in place a fetched read of an assigned variable gives the new value. Only tests under `"wasm"` see it; the reference must not be the wrong one.
- **CORE-6** efficiency, *done*. `Random.uint32()` allocates arrays per block: `normal()` 141 ns where 44 ns serves (1.4 s against 0.44 s for 10M weights). Same stream.
- **CORE-7** duplicate, *done*. "The backend has a general kernel for this dtype on this device" is written five times (`sides.js`, `coverage.js`, `notes.js`): one `generalKernels()` in `backend/kernels.js`, one `Sides.lacksKernel()`.
- **CORE-8** dead, *done*. `reset()` on the four variable stores and `tensor()` on two of them have no caller in `src/`.
- **CORE-9** bug, *done*. `Math.max(...units)` in `device-phases.js` throws past about 120,000 units.
- **CORE-10** structure, *done*. `host-plan.js` holds the plan and the run; the device side has `device-plan.js` and `device-run.js`. Split out `host-run.js`.
- **CORE-11** complexity, *done*. "Allocate on the device, push, count" three times in `buildDevicePlan`.
- **CORE-12** duplicate, *done*. The fetch and feed checks of the interpreter and the executable, into `runtime/step.js`.
- **CORE-13** structure, *done*. `runtime/step.js` and `runtime/executable/steps.js` are unrelated and one letter apart: the second becomes `units.js`.
- **CORE-14** dead, *done*. Needless exports (`MANY_OPS`, `ANYWHERE`, `outsideImage`, `unitNode`), and `defineGraphDTypes` beside `defineCodebooks`.
- **CORE-15** structure, *done*. Two comments above the wrong function (`compiler/rewrite.js`, `graph/shape.js`).
- **CORE-16** duplicate, *done* for the two over a string (`hashString()` in `random.js`; the one over bytes in `src/dtypes/index.js` stays: as a string it would need a spread or a join, neither simpler). FNV-1a over a string is written in `random.js` and `graph/serialize.js`, and over bytes in `src/dtypes/index.js`.
- **CORE-17** bug, *done*. `#first ??= batch` in `prepared-plans.js` is set before the build; if the first build throws, every later size is built with the slower any-batch kernels. A test drives `PreparedPlans` with a first build that throws, and reproduced it.
- Also *done*: a saved graph whose constant is not base64 fails with a `DOMException`, and some refusals of `graph/serialize.js` read "refers to node undefined".
- Rejected, with reasons, in the reviewer's report: moving `sides.js`, `coverage.js` and `notes.js` into `compiler/` (they need the kernel registry; `compiler/` knows no backend), and the per-run loops, which measure as nothing.

### Ops, the backend plumbing, remote (`src/ops/`, `src/backend/*.js`, `src/backend/remote/`)

- **OPS-1** bug, *done*. `ops.define()` accepts several `outputs` and the declarations promise them, but nothing can run a second output. It refuses them with `notImplemented()` until it can, and AGENTS.md lists it.
- **OPS-2** bug, *done*. `addResource({ backend: "remote" })` on a channel that closed after an earlier handshake resolves to a dead resource (`remote/connection.js`: the cached welcome is returned without a look at the end).
- **OPS-3** bug (leak), *done* for workers and ports (a WebSocket keeps its listeners on purpose: it dies with its channel, and a second "error" of a `ws` socket would otherwise be uncaught). `createChannel()` never removes its listeners: three channels on one MessagePort leave twelve, a Node process with such a port does not exit, and a Worker's later "error" vanishes into a dead channel.
- **OPS-4** bug, *done*. `define()` reserves four names that are ops anyway and lacks `split`, the builder's one method that is not an op: a user's op named `split` is silently unreachable.
- **OPS-5** bug (race), *done*. Two `addResource({ id, backend: "auto" })` at once with one id both succeed, the second under a made-up id.
- **OPS-6 to OPS-11** duplicate, *done*. In `ops/definitions/`: `filled()` and `zerosOf()` written three times each; "cast only where the dtype differs" eleven times (`inDType`, `asReal` into `rules.js`); `broadcast` defined in four files, `([x]) => real(x)` nineteen times; the reductions' and convolutions' attribute tables, the step checks of `random.js` and `attention-dropout.js`, the padding check; the "axis that is not the batch dimension" check five times and the indices check three times. In `ops/reference/`: gather's loop is indexSelect's and scatterAdd's is indexAdd's (`gather.js`, `pick.js`), and `quantize.js` writes the broadcast loop that `binary()` is. Now in `definitions/rules.js` (`inputShape`, `broadcast`, `arithmeticOf`, `realOf`, `inDType`, `asReal`, `filled`, `zerosOf`, `ownAxis`, `requireIndices`), `reduce.js` (`REDUCTION_ATTRS`, `ARGMAX_ATTRS`), `conv-shapes.js` (`convolutionAttrs(rank)`, `checkPadding`), `random.js` (`requireStep`, `requireStepDType`) and `reference/util.js` (`pickSlices`, `addSlices`). Held by a dump of 68,947 graphs (every op's conformance cases, each dtype, shape and attribute changed in turn, with their gradients: the hash built and lowered, or the refusal's message) and of the reference kernels' bytes, equal before and after.
- **OPS-12** structure, *done*. Stale comments: the header of `src/index.js` still says three features throw "not implemented"; `composite/conv3d.js` cites a plan by its old path.
- **OPS-13** dead, *done*. Needless exports: `convolutionAxes`, `windowsAlong`, `maskedScores`.
- **OPS-14** bug (low), *done* for the forward pass (the gradient of such a volume is still refused, as conv2d's is: the transposes ask for sizes of at least 1). conv3d of a volume with an empty spatial axis that pads fill fails in its decomposition (a `-1` in a reshape of no elements); conv2d gives zeros.
- **OPS-15** complexity, *done*. Messages are put in order twice (`Connection.#order` and `Channel.#sending`); `[TRANSMIT]` can take a Promise of the bytes. Only a failed encoding's reason text changed.
- **OPS-16** dead, *done*. The branch of `createChannel()` that waits for `ws`'s send callback is taken only for a socket without `addEventListener`, which the real `ws` socket has: with it the library never learns when a message was handed over. Confirmed with `ws` 8.23.2: its socket has `addEventListener`, so no send ever passed the callback. The send now takes the callback where `typeof socket.on === "function"` (`tests/unit/backends/remote-edge-cases.test.js`, with a socket shaped like the real one).

### The CPU backends (`src/backend/js/`, `src/backend/wasm/`)

- **A test of the kernels at full precision**, *done*. The conformance sweep's random values are multiples of 1/64, so that sums are exact: it cannot see a kernel that sums in another order. A seeded test with full-precision values, -0, NaN and infinities closes that (the reviewer's fuzz of 12,500 cases found nothing).
- **CPU-1** structure, *done*. `js/kernels/conv-groups.js` is 259 lines: its kernel-gradient part moves beside `kernel-gradient.js`.
- **CPU-2** duplicate, *done*. Small helpers written two or three times within `"js"` and between `"js"` and `"wasm"`: `inside()`, the plain operand, the epilogue object, the slices along the first axis, the float dtype entries, `ARRAYS`, the swapped-axes test of `matmulTransposed`, the convolutions' work formulas, the module key of a `"wasm"` kernel (six times). The tap rectangle (`tapWindow()`, with `inside()` private to it) and the convolutions' work (`convolutionWork()`) are in `backend/cpu/conv-work.js`; `swapsMatrix()` in `ops/definitions/linalg.js`; `moduleKey()` in `wasm/kernels/register.js`.
- **CPU-3** duplicate, *done* (`wasm/kernels/text.js`; identical bytes for 4,682 module variants). The `*-text.js` files write 21 counted loops by hand, define `get` six times, the memory import six times, and the widening of four float32 lanes three times: a `wasm/kernels/text.js`.
- **CPU-4** structure, *done*. `roundingOf()` lives in `threads/jobs.js`; it belongs in `kernels/dtypes.js`. Orphan comments in `kernels/composite.js`.
- **CPU-5** complexity, *done*. `WasmDevice` keeps three maps for one thing, and the public `instantiate()` has one caller.
- **CPU-6** dead, *done*. `CpuDevice.submit()`, a parameter of `workerUrlOf()`, `round` in `attend()`, `export { BLOCKS }`, eight exports used only in their own file.
- **CPU-7** structure, *done*. Stale header of `wasm/kernels/conv.js`.
- **CPU-8** complexity, *owner*. The int32 row loops of the `"js"` convolutions (`js/kernels/conv.js`, 124 of 204 lines) exist only for int32 and uint32 with one group; with several groups those dtypes already run the reference loop. Dropping them costs 1.2 to 1.45 times on an integer conv2d or conv2dTranspose and 2.3 to 3.7 times on an integer kernel gradient, which training never runs. No plan records a decision either way.
- **CPU-9** duplicate, *done*. The scores' gradient of attention is the same delicate loop in `js/kernels/attention-heads.js` and `wasm/kernels/attention-heads.js`. `scoresGradient()`, `headStart()` and `maskStrides()` are in `backend/cpu/attention-softmax.js`; every case of the two benchmarks within 0.92 to 1.03 of before, in alternating runs. Left: the bounds of the two `productOf`s, which work 4 rows at a time on `"js"` and 8 on `"wasm"`, both measured choices.
- **CPU-10** structure, *done* (`backend/cpu/`: `threads/`, `device.js`, the attention helpers, `conv-work.js`; `"js"` no longer imports `"wasm"`). What both CPU backends share (`threads/`, `cpu-device.js`, the attention helpers) lives under `js/`, and `js/threads/worker.js` imports `wasm/`: a `backend/cpu/` would mirror `backend/gpu/`.
- **CPU-11** bug (hardening), *done*. `WasmMemory` asks for a quarter more than it has and gives up if that fails, without trying the pages it needs.
- **CPU-12** bug (theoretical), *done*. A lost wakeup in the asynchronous wait of the thread pool: a failing worker bumps FINISHED before it sets FAILED and notifies.

### WebGPU and what the GPU backends share (`src/backend/webgpu/`, `src/backend/gpu/`)

- **WGPU-1** efficiency (a cache without bound), *done*. Compute pipelines are kept by source until the resource is removed, and shapes are constants in the source: 11 small models of different widths left 187 pipelines. Bound by last use.
- **WGPU-2** bug, *done*. `toPixels()` keys its render pipelines by height, which the shader does not use: one pipeline per height.
- **WGPU-3** duplicate, *done* (`perElement()`, `treeCombine()` and `usesOf()` in `wgsl/indexing.js`, for 19 of the 20 preambles and 3 of the 4 trees: the pixel shader's preamble and the tree of several terms are written otherwise, and their text stays). The preamble "one invocation per element" is written 20 times, the tree sum in workgroup memory 4 times.
- **WGPU-4 to WGPU-7** duplicate with WebGL (the WebGL reviewer's WGL-8 to WGL-12): 4 *done* (`backend/gpu/geometry.js`, `bitsOf()` in `gpu/formats.js`, `around()` from `ops/reference/util.js`; the shader text of both backends compared equal over about 49,000 kernel builds), 5 to 7 *done* (`gpu/dtypes.js`: `roundingOf()`, one `LONG_SUMS` with `matmulTransposed`, `overflows()`; `gpu/elementwise.js`: `canEmitWith()`, `groupOfOne()`, `quotientDType()`; `gpu/probe.js`: `probeOrRefuse()`; held by a dump of 58,222 kernel builds on seven targets, their sources, dtype entries, placement verdicts and probes, equal but for the placement line of `matmulTransposed` on WebGPU, which now reads as matmul's). Into `backend/gpu/`: the convolution's, attention's and a reduction's geometry and `around()` (4); how a dtype is rounded and which sums overflow, where the two lists disagree on `matmulTransposed` (5); the element-wise emitters' `canEmit()` and its tables (6); the probe's run and refusal (7).
- **WGPU-8** structure, *done*. Nine builders that return passes are named `...Shader` like those that return one shader; WebGL names them `...Passes`. concat's passes are built in the registration file.
- **WGPU-9** structure, *done* (`webgpu/dtypes.js`). `webgpu/dtypes/` is a folder of one file.
- **WGPU-10** dead, *done*. Leftover re-exports and a documented field that does not exist.
- **WGPU-11** structure, *done*. `shaders/pixels.js` imports two files of `wgsl/` where its siblings import the index.
- **WGPU-12** bug (minor), *done*. One uncaptured error is taken where there may be two; the second fails unrelated work.
- **WGPU-13** duplicate, *done* for `FORMATS`; the sampling text and its `real()` stay (`literal()` of `gpu/math.js` rounds to float32 first and would change the shader text). `FORMATS` repeats core's; the pixel sampling text mirrors WebGL's.
- **WGPU-14** structure, *done*. `webgpu/gpu.js` holds finding WebGPU and choosing an adapter, beside a folder `backend/gpu/` that means something else: `adapters.js`.

### WebGL (`src/backend/webgl/`)

- **WGL-1** bug (leak), *done*. Compiled programs are never released before the device is removed: 46 after one training, 93 after ten more batch sizes, still 93 after the model is disposed, 174 after two more models. Bound by last use, compiling again when asked.
- **WGL-2** bug (low reach), *done*. `argMaxShader` keeps its index in an `int`, which a GLSL ES 1.00 fragment shader gives mediump (down to 11 bits): an index past that is wrong on such devices. Use the dialect's index type.
- **WGL-3** efficiency, *done*. `texelData()` fills through `forEach`: 0.71 ms where 0.23 ms serves at a batch of MNIST, per write.
- **WGL-4** bug (low), *done*. The last draw's outputs stay attached to the device's framebuffer, so a freed texture keeps its memory until the next draw.
- **WGL-5** bug (hardening), *done*. `DITHER` is on by default and never turned off, and the byte texels need exact bytes.
- **WGL-6** efficiency, *done* (one program per device for copies between textures of one width, and the range copy's key without the target's count: 1 and 2 programs where a test's copies compiled 5). A whole-texture copy compiles a program per size (4 of a small model's 30): one program with uniforms.
- **WGL-7** structure, *done*. `device/index.js` is 260 lines: its bookkeeping into `device/allocations.js`, as WebGPU's.
- **WGL-13 to WGL-15** duplicate: 13 *done* (`prologue()`, `pixelIndex()`, `valueIndex()` and `output()` are methods of `Glsl`; `glsl/heads.js` is left as three wrappers that `glsl/pixels.js` and `glsl/copies.js` import), with one `log2` and one `LARGEST_F32` within the backend; 14 *done* (`shaders/packing.js`: `laneOf()`, `textureOf4()`, `chunksOf()`, `chunkRowsOf()`), 15 *done* for four of the five packs (`packPass()` there; the products' pack lays a group of the inner dimension after another within each product, on purpose, which an element function cannot express); `glsl/heads.js` is gone. The shader head written in `dialect.js` and in `heads.js`; picking a lane of a vec4 five times and one of four textures four times; five "pack" draws that `attention.js`'s `packPass` nearly expresses.
- **WGL-16** duplicate, not to be done as proposed: the convolution's loops three times each, whose inner bodies differ too much.
- **WGL-17, WGL-18** structure, *done* (`shaders/reduce.js`, `random.js`, `softmax.js`, `max-grad.js`, `conv-packed.js`; `shaders/copies.js`, `pixels.js` and `sampling.js`). The shader files are grouped unlike WebGPU's (`reduceShader` in `products.js`, random numbers in `gather.js`, softmax in `groups.js`), and three whole shaders live in `glsl/`.
- **WGL-19** structure, *done*. Header comments from before int32 indices ran on `"webgl"`.
- **WGL-20** dead, *done* in `device/` (`Pixels.clear()`, `Copies.clear()`, a dead fallback, `createTexture`'s export); and then the rest: `WEBGL_BACKENDS`, the unused re-exports of `glsl/index.js` and `shaders/index.js`, `smallIndices`' export.
- **WGL-21, WGL-22** complexity, *done* (scratch is always a list; `Glsl.real()`, `whole()` and `coordinate()`). Scratch declared in two forms; float and index conversions asked of `glsl.version` in six places.

### Models, precision, data (`src/model/`, `src/precision/`, `src/data/`)

- **MODEL-1, MODEL-2** efficiency, *done*. `load()` copies every decoded value once more, and a variable without an initializer starts as a `Float64Array` that is then converted: `load()` of a 285 MB checkpoint goes from 450 to 118 ms and from 1032 to 744 MB; `create()` with Adam on a 95 MB model from 210 to 79 ms.
- **MODEL-3** gap, *done*. `loadWeights()` cannot read a scaled or quantized weight from a model file, only from a checkpoint: a model's own `export({ quantize: "int8" })` is refused, and with `strict: false` the kernel is silently left out. It now takes `weight:w/codes` and `weight:w/scale` for `w`, as code times scale in the master dtype (`dequantizeValues()`, shared with `quantize.js`).
- **MODEL-4** structure, *done* (`single.js`, 51 lines; `runner.js` is 233 with one `#sharing`; fit histories, predictions, plans and diagnostics on `"js"`, two `"js"`, `"wasm"` and `"wasm"` with `"js"` byte for byte as before). `runner.js` (250 lines) asks "one resource or several" in seven places: a `single.js` with `Parallel`'s surface.
- **MODEL-5** structure, *done* (`exportFiles()`). `Model.export()` holds the choice of writer that `save.js` should.
- **MODEL-6, MODEL-7, MODEL-12** duplicate, *done*. Unknown-option checks by hand where `requireOptions()` exists; the walk "nodes these values depend on" three times; two small ones in `quantize.js` and `precision/uniform.js`. A plan's check stays as it is (a plan is data, not options). An array is now refused where options are asked for (`compile: []`).
- **MODEL-8** dead, *done*. Exports and re-exports nothing takes.
- **MODEL-9** bug (low), *done*. Which of a variable's "weight" and "master" entries is kept depends on their order in the file.
- **MODEL-10** efficiency (low), *done*. An int8 export keeps every quantized weight reachable until it ends.
- **MODEL-11** documentation, *done*. `model.md` still says `compile.precision` is not implemented; `TensorReport.largest` is described wrongly.
- Also *done*: the queue of `model/remote/peer.js` has no catch, and `build/forward.js` checks `randomUniform()`'s options with a helper that lets unknown ones through.

### Layers, losses, metrics, optimizers, initializers (`src/layers/` and its siblings)

- **API-1** bug (low), *done*. `Average` of small integers adds in the integer dtype and wraps (uint8 200 and 100 give 22) before it casts; its own description says the mean of integers is a float32. Keras wraps too.
- **API-2** bug (low), *done*. `Dot`'s `normalize` clamps at 1e12 "as Keras's"; Keras's Dot clamps at 1e7 (1e12 is UnitNormalization's).
- **API-3, API-4** bug (inconsistent checks), *done*. About 22 boolean options of layers are coerced (`useBias: "false"` has a bias) where losses, optimizers and `Resize` refuse; `share()` takes any option; `Resize` checks `size` and `scale` only at build; `Activation({ activation: null })` is linear.
- **API-5** duplicate, *done*. The optimizers' `Filled` is `initializers.Constant`.
- **API-6** duplicate, *done* for the layers (`src/layers/options.js`: `requireBoolean`, `requireCount`, `requirePositive`, `requireNotNegative`, `requireInteger`, messages word for word); then for the optimizers, losses and metrics (`optimizers/numbers.js`: `requirePositive`, `requireDecay`, `requireShare`).
- **API-7** dead, *done*. `pairOf()`, three needless exports.
- **API-8, API-9, API-13** duplicate, *done*. LayerNormalization repeats the axis helpers of `norms.js`; `onFloats` and `inFloats` twice each; the optimizers' running average ten times. `activations/shared.js` holds `inDType()`, `onFloats()` and `leakyRelu()`; the optimizers' `runningAverage()` and `runningAverageOfSquares()` keep the node order, so the pinned hashes hold.
- **API-10 to API-12** structure, *done* (`layers/inner.js`; Add and Concatenate in `merging.js`; `layers/normalization/`; `image.js` is `spatial.js`). `layer.js` at 247 lines with a check written three times (`inner.js`); Add and Concatenate outside `merging.js`; normalization as three files of unlike names where its siblings have folders.
- **API-14** bug (very low), *done*. Bidirectional's "sum", "mul" and "ave" accept a backward layer of other `units`.

### Documents

Found beside the above, and corrected: the README's status line omits WebGL; `docs/website/pages/docs/ops.html` says int32 stays on the CPU on `"webgl"`; the desktop-GPU plan says Firefox and Linux are untested; `backend/interface.js` says a device with memory of its own has `reason`, which only the remote one has; `"auto"` falls on to `"js"` where WebAssembly SIMD is missing, which two places leave out. Then also: `webgpu.md` names the attention, softmax and `reduceMaxGrad` kernels and every op whose long sums of packed integers stay on the host; `webgl.md` and `api.md`, which were paragraphs of thousands of words, have sections and sub-sections, every sentence kept.

## Steps

1. The tests by category, and the runner. **Done.**
2. The backend feature list. **Done**, with its test (`tests/unit/backends/features.test.js`: the document is not stale; the website's Ops pages agree with the registries).
3. The dependency tool (`src/dependency/`): `npm run dependency -- --check` says what a machine has (Node, npm, git, the npm packages, Playwright's browsers, a WebGPU adapter, Python and `.venvs/`, the datasets, Bun and Deno) and which test categories it can run, with the command that gets each missing thing on that platform (Windows with winget, macOS with Homebrew, Linux with apt, dnf, pacman, zypper or apk, WSL); without `--check` it gets what needs no administrator, and with `--system` it also runs the commands that do. **Done.** Run for real only on WSL 2 with Debian 13: the other platforms are held by unit tests on made-up facts, and `--system` was never run.
4. The findings marked *done*, each bug with its test. **Done.**
5. The documents, `npm run build`, `npm run test:all` and `npm run test:wasm`. **Done.**
6. The findings first left open (the same logic written twice, and moves of files). **Done** (2026-12-10), by six agents, an area each, each first dumping from the untouched code what must stay the same (graph hashes and messages, shader sources, assembled WebAssembly bytes, exported files, fit histories) and comparing after every finding. CPU-8 waits for the owner.
