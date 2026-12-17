# Plan: The WebGL backends

**Status:** Phase 1b of [2026-11-27-desktop-gpu-acceleration.md](../2026-11-27-desktop-gpu-acceleration.md#phase-1b-webgl-fallback-backends), which sketches the two backends; this plan designs them. Implemented (2026-12-01 to 2026-12-02), both steps: both backends run every dtype they can hold, train the same models as every other backend, and pass their cases in Edge on a GPU and on SwiftShader, `"webgl"` also with its values packed into bytes, and (since 2026-12-02) in Firefox and WebKit; [Benchmarks](#benchmarks) has their speed.
**Date:** 2026-12-01

## Goal

Two backends for browsers without WebGPU, which train and run the same models as every other backend:

```js
const resource = await gw.backend.addResource({ "backend": "webgl2" });   // or "webgl", or "auto"
const model = await gw.model.create({ inputs, outputs, losses, optimizer, "resources": [resource] });
await model.fit(dataset, { "epochs": 5 });
```

- **`"webgl2"`** runs on WebGL 2 (step 1 needed `EXT_color_buffer_float`, rendering to float textures; from step 2 on, nothing more).
- **`"webgl"`** runs on WebGL 1, for the devices that have no WebGL 2: with `OES_texture_float` and `WEBGL_color_buffer_float` in step 1, on any with `highp` floats in fragment shaders from step 2 on.

Both are built together, from one folder of shared code, as the GPU plan says.

## What it builds on

Everything that the `"webgpu"` backend needed exists and does not depend on WebGPU:

- **The device contract** (`src/backend/interface.js`): a device with memory of its own (`hostMemory: false`) has `allocate`, `free`, `write`, `read`, `copy`, `submit`, `canStore` and `maxBindings`; the executable moves values between it and the host.
- **Placement** (`src/core/compiler/placement.js`): what the device cannot hold or calculate exactly runs on the host with the `"js"` kernels, and the executable moves the values. A backend can start with float32 and grow.
- **Lowering**: a composite op with no kernel on the device becomes its decomposition, so only the primitive ops need kernels: `transpose`, `broadcastTo`, `concat`, `slice`, `matmul`, `reduceSum`, `reduceMean`, `reduceMax`, `conv2d`, `conv2dTranspose`, `conv2dKernelGradient`, `gather`, `scatterAdd`, `randomUniform`, and the 17 element-wise ops through the generator.
- **The kernel generator**: fused groups of element-wise instructions, with an emitter per backend (`registerGenerator`).
- **Rounding of narrow dtypes on a GPU**, as parameters that do not depend on a shading language (`src/backend/gpu/formats.js`).
- **The GPU test cases** (`tests/webgpu-cases/`), whose checks compare a device's results with the interpreter's and run in a browser through Playwright.

## What the browsers offer

Measured in headless Microsoft Edge 158 through Playwright, on an AMD Radeon RX Vega 10 (ANGLE on Direct3D 11) and on SwiftShader (ANGLE on Vulkan), 2026-12-01:

| | WebGL 2, GPU | WebGL 2, SwiftShader | WebGL 1, GPU | WebGL 1, SwiftShader |
|---|---|---|---|---|
| Render to float textures | R32F, `EXT_color_buffer_float` | R32F | RGBA float, `WEBGL_color_buffer_float` | RGBA float |
| Integer textures as targets | R32I, R32UI | R32I, R32UI | none | none |
| Read back | RED/FLOAT (the implementation's format) | RED/FLOAT | RGBA/FLOAT | RGBA/FLOAT |
| Texture size, texture units, draw buffers | 16384, 16, 8 | 8192, 32, 8 | 16384, 16, 8 (`WEBGL_draw_buffers`) | 8192, 32, 8 |
| `highp` in fragment shaders | float32, 32-bit int | same | same | same |
| `KHR_parallel_shader_compile` | yes | no | yes | no |
| In a worker (`OffscreenCanvas`) | yes | yes | yes | yes |

Two findings shape the design. `failIfMajorPerformanceCaveat` still gives a context on SwiftShader, so a software renderer is told by the renderer's name (`WEBGL_debug_renderer_info`). And `--disable-webgl2` does not turn WebGL 2 off in Edge, so the tests make the `"webgl"` backend ask for a WebGL 1 context directly, which a browser with WebGL 2 also gives.

## Design

### Files

`src/backend/webgl/`, shared by both backends:

- `index.js`: the two backend modules, `"webgl2"` and `"webgl"`, made from one description with the version as a parameter.
- `context.js`: creating a context (an `OffscreenCanvas` where there is one, so that it works in a worker, else a canvas element), the extensions each version requires, its limits, and whether the renderer is software.
- `device/`: `WebGlDevice`. Textures and their layout, writing, reading back, copying, compiling programs and drawing.
- `glsl/`: the dialects (GLSL ES 3.00 and 1.00), indexing, functions (`tanh`, `Math.max`'s rules) and the element-wise emitter with its `EXPRESSION` table.
- `shaders/`: the kernels that are not element-wise, written once for both dialects where the dialect helpers allow.
- `kernels/`: registering the generator and the kernels, for both backends.

### Device and memory

- **A buffer is a texture**, one value per texel, folded into two dimensions: `width` is a power of two of at most the device's texture size, so that an index splits into a column and a row exactly, also in the float arithmetic of GLSL ES 1.00. `byteLength()` counts what the texture takes, so `gw.memory()` is right.
  - **`"webgl2"`: 32-bit words.** A texture is R32UI, one 32-bit word per texel, as a WebGPU buffer is an array of them: a float32 is bit-cast in and out (`floatBitsToUint`, `uintBitsToFloat`), an int32 converted keeping its bits, a bool is 0 or 1. Memory stays untyped, so a plan reuses a buffer for any dtype, as on WebGPU; values keep their bits in memory (NaN's payload, -0, float32's subnormals); and since rendering to R32UI is part of WebGL 2, `"webgl2"` needs no extension (step 1 used R32F, which needs `EXT_color_buffer_float`).
  - **`"webgl"`: floats.** A texture is RGBA float (WebGL 1 renders to no one-channel float format) and uses its red channel, which holds every dtype the device holds as a float32 value.
  - **`"webgl"` without float rendering: bytes.** Where WebGL 1 has float textures but cannot render to them, a texture is RGBA8 and its four bytes hold the bits of a float32, which shaders decode when they read and encode when they write (see [Packing into bytes](#packing-into-bytes)).
- **Writing** uploads the values with `texSubImage2D`, the full rows and the last partial row. **Reading back** on WebGL 2 copies the texture into a pixel buffer (`readPixels` into a `PIXEL_PACK_BUFFER`), sets a fence, and resolves once the fence has passed (`getBufferSubData`), so a read does not stall the page. WebGL 1 has no fences, and reads with a plain `readPixels` when `submit()` resolves the reads. **Copying** draws the source into the target.
- **A kernel is a draw**: a fragment shader that computes one output element per pixel, over a triangle that covers the output texture. Shapes are constants in the source, as in the WGSL shaders, so the programs are cached per device by source. With `KHR_parallel_shader_compile`, programs compile side by side and `compiled()` resolves when they are done, as WebGPU's pipelines do.
- **Several outputs** of a fused group are drawn into several textures at once (`drawBuffers`), up to the device's draw buffers; past that, the group is drawn again per extra output.
- **No in-place updates.** A draw cannot read the texture it writes (a feedback loop), so the device says `inPlace: false`, a new member of the device contract, and the executable then writes assignments to a buffer of the plan, which the variable store copies.
- **Errors and loss.** `submit()` checks `getError()` once (an `OUT_OF_MEMORY` there becomes `OutOfMemoryError`), and a `webglcontextlost` event makes the device lost, so calls fail with `ResourceLostError`, as on WebGPU.

### Dtypes

Step 1 runs float32 on the device; everything else runs on the host, which placement does by itself (`canStore` is true for float32 only). For that, the coverage check of a step (`src/core/runtime/executable/coverage.js`) no longer counts an op as missing a kernel where it has a value the device cannot hold: such an op runs on the host whatever kernels the backend has (`gather` with int32 indices, `randomUniform` with its uint32 step, `greater` with its bool result). Step 2 adds:

- **`"webgl2"`**, as WebGPU without float16 storage: int32, uint32 and bool natively, in the 32-bit words; int8, int16, uint8 and uint16 widened to int32 and uint32, their results wrapped; float16 and the packed floats that float32 holds widened to float32 and rounded with the parameters of `src/backend/gpu/formats.js`; packed integers of up to 30 bits in int32, saturated; codebooks of up to 256 levels. float64 and wider packed dtypes stay on the host.
- **`"webgl"`**: every dtype whose values float32 holds exactly, as float32 values: bool, int8, int16, uint8, uint16, float16, the packed floats that float32 holds, packed integers of up to 24 bits, codebooks. The arithmetic is float32's, exact while a result stays below 2^24 before it is wrapped or saturated, so what can pass that runs on the host (supports()): products of 16-bit integers, and long sums of integers (products, reductions, convolutions). **int32 and uint32 stay on the host** (decided: 32-bit integers in 8-bit limbs would take much shader code for a backend few devices need), and with them, on `"webgl"`, `gather` and `scatterAdd` (int32 indices) and `randomUniform` (its uint32 step).

### Packing into bytes

Some WebGL 1 devices have `OES_texture_float` but cannot render to a float texture, which step 1 needs. On them `"webgl"` holds each value in an RGBA8 texel, its four bytes the bits of a float32, and needs no extension at all, only `highp` floats:

- **Reading** an input decodes the four bytes (each `k / 255` as the texture gives it, so `floor(c * 255 + 0.5)`) into sign, exponent and mantissa, and builds the float32 with exact powers of two.
- **Writing** a result encodes it: the exponent from `log2`, corrected by comparing with exact powers of two, then the mantissa's bytes; zero, infinities and NaN (`x != x`, where the GPU keeps NaN) apart. A GPU may flush float32's subnormals to zero, which WebGL allows.
- **Transfers** move the bytes of the float32 values as they are (`UNSIGNED_BYTE` uploads and reads), so a value written and read back keeps its bits.
- **Tests** force the mode on a GPU that can render to floats, with the backend's `{ texels: "bytes" }` option (named after the device's `target.texels`), and run every WebGL case in it.
- **Found in building it**: ANGLE on Direct3D 11 (the AMD GPU) saturates an overflow its compiler calculates (`exp(1000.0)`, `1e38 * 1e38`) to the largest float, and folds `x * 2^a * 2^b` into `x * 2^(a + b)`, so `0 * 2^126 * 2^23` gave NaN. Infinity is made while the shader runs, and the encoding scales once: the mantissa is `(a - 2^e) * 2^(23 - e)`, exact by Sterbenz's lemma.

### Kernels

- **Element-wise**: the GLSL emitter, with one `EXPRESSION` table and two dialects. Its entries follow the WGSL emitter's: an element-wise op needs an entry in all three emitters' tables.
- **Hand-written, for both dialects**: `matmul` (a dot product per output element, looped over the shared dimension), the reductions (a loop over a group per output element), the shape ops (index arithmetic), `gather` and `scatterAdd`, the three convolutions (direct, as `shaders/conv.js` of WebGPU), and `randomUniform`: Philox as on the host, in 32-bit integers on WebGL 2; on WebGL 1, which has no 32-bit integers, in 8-bit limbs held as floats, which float32 multiplies and adds exactly.
- **Later**: kernels of their own for the composite ops that lowering makes slow (softmax, normalization, attention), and faster products (four values per texel, several results per pixel).

### Precision

As on WebGPU: results agree with the interpreter within float32 precision, and the tests compare with tolerances. GLSL does not promise NaN and infinities through arithmetic, and `isnan` does not exist in GLSL ES 1.00, so the rules of `Math.max` and `Math.min` hold for NaN only where the GPU keeps NaN; the tests check NaN where WebGL promises it, and no further.

### Choosing a backend

`"auto"` takes, in this order, `"webgpu"`, `"webgl2"`, `"webgl"`, `"wasm"`, `"js"`, but passes over WebGL on a software renderer (SwiftShader, llvmpipe, Microsoft Basic Render Driver), where `"wasm"` is faster. For that, a backend module's `isAvailable()` is given `{ auto: true }` when `"auto"` asks (another addition to the backend interface). Naming `"webgl2"` or `"webgl"` uses them on any renderer: the tests do, on SwiftShader.

### Limits to design around

- Texture units (16 or more) limit a kernel's inputs: they are the device's `maxBindings`, to which fusion splits groups.
- The texture size limits a tensor to `maxTextureSize²` elements (2^28 at 16384), and on `"webgl"` to 2^24, the integers that float32 holds. A larger one fails to allocate with `OutOfMemoryError`.
- Each draw costs a call into the driver, and a step on WebGL makes more of them than on WebGPU (several outputs, copies instead of in-place updates). Benchmarks measure it in step 2.

## Steps

1. **Both backends, float32**: the device on WebGL 2 and WebGL 1, the GLSL emitter in both dialects, a kernel for every primitive op on float32, `"auto"` with software renderers passed over, and the browser tests. Done when the README example trains on `"webgl2"` and on `"webgl"` as on the CPU, within float32 precision, and the WebGL cases pass on the GPU and on SwiftShader.
2. **Every dtype, and speed**, in parts, each committed on its own:
   1. `"webgl2"` in 32-bit words (R32UI), still float32 only. Done (2026-12-01).
   2. Every dtype (see [Dtypes](#dtypes)): the emitter's table for integers and bools (with `greater`, `select`, `cast` and `quantize`), rounding to narrow dtypes in GLSL, and `gather`, `scatterAdd` and `randomUniform` (Philox in 32-bit integers) on `"webgl2"`. Done (2026-12-01): the casts, rounding and quantization are bit for bit the host's on both backends, on the GPU and on SwiftShader.
   3. [Packing into bytes](#packing-into-bytes) on WebGL 1 without float rendering (`isAvailable()` is false there in step 1). Done (2026-12-01): every case passes on bytes, on the GPU and on SwiftShader, and values keep their bits through memory.
   4. Kernels for the composite ops, as WebGPU's but attention: `softmax`, `logSoftmax`, `variance`, `normalize`, `normalizeGrad` and `reduceMaxGrad`, and the `dense` and `conv2dBias` rewrites (the product, the bias and the activation in one draw). Done (2026-12-01): without shared memory, a kernel that needs a statistic of each row or group draws it into a texture of its own first (a pixel per group), then the result (a pixel per element). Compiling takes 100 to 300 ms a program on ANGLE over Direct3D 11, more for long loops with large bodies (the tests' shapes are kept small for it); part 5 measures what that costs a model.
   5. Benchmarks against `"wasm"` and `"webgpu"`; the README's tables and the GPU plan's Phase 1b marked done. Done (2026-12-02): a benchmark of its own, `tests/bench/browser/browser.mjs`, which trains `train.mjs`'s models in a browser; what it found is under [Benchmarks](#benchmarks), and it led to split kernels for reductions and the kernel gradient, and to waits without the timers' delay.

## Benchmarks

`tests/bench/browser/browser.mjs` on a laptop: AMD Ryzen 7 3750H with Radeon Vega 10 graphics (integrated), Windows 11, headless Microsoft Edge 158, WebGL through ANGLE on Direct3D 11. 100 steps, the first 10 not timed; milliseconds per training step. `"wasm"` runs on one thread. CIFAR was not downloaded there.

Before the split kernels, one timed pass (`tests/bench/baselines/2026-12-01-browser-gpu-unsplit.json`):

| Benchmark | `"webgl2"` | `"webgl"` | `"webgl"`, bytes | `"webgpu"` | `"wasm"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 9.84 | 20.6 | 20.9 | 5.55 | 29.2 |
| `mnist-cnn` | 217 | — | — | 18.8 | 899 |
| `fashion-mnist` | 7.05 | 13.1 | 14.0 | 2.65 | 13.9 |
| `california-housing` | 4.39 | 4.26 | 5.16 | 2.39 | 0.85 |
| `shakespeare` | 139 | 340 | 568 | 27.5 | 967 |

(`"webgl"` trained `mnist-cnn` but could not predict the 2,000 test images in one batch: the first convolution's result has more values than a WebGL 1 tensor may, 2^24. The benchmark now measures on 256 test samples, which every backend predicts in one batch.)

Timing single ops at `mnist-cnn`'s shapes showed where `"webgl2"` lost most against `"webgpu"`: reductions of few long sums (a convolution's bias gradient, 32 sums of 100,352 values: 55 against 5 ms) and the first convolution's kernel gradient (288 sums of 100,352 products: 58 against 7 ms), each a pixel per result, which leaves most of a GPU idle. They now have split kernels (`shaders/reduce-split.js`, `shaders/kernel-gradient.js`), chosen by cost where they pay, whose first draw adds up chunks of 1,024 elements with neighbouring pixels on neighbouring results (in the order of chunks first, the split was no faster: neighbouring pixels read memory 1,024 positions apart): 11 and 16 ms. Waits on fences and compiles also stopped using `setTimeout()`, which browsers delay by 4 ms once nested (`device/waiting.js`). After both, the median of three passes:

| Benchmark | `"webgl2"` | `"webgl"` | `"webgl"`, bytes | `"webgpu"` | `"wasm"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 3.84 | 16.3 | 12.2 | 2.71 | 11.6 |
| `mnist-cnn` | 113 | 250 | 422 | 18.4 | — |

(`mnist-cnn` on bytes and `"webgpu"` from a pass made after the split kernels and before the waits; the rest of that run was cut short.) This laptop varies a lot from run to run (`"wasm"` took 29 and 11.6 ms on `mnist` in two runs), so ratios within one run say more than the numbers do. They say:

- **`"webgl2"` is 1.4 to 6 times slower than `"webgpu"`** (`mnist` 1.4×, `shakespeare` 5×, `mnist-cnn` 6×), and faster than `"wasm"` on one thread on every model but the smallest (`california-housing`, where a step is a few draws of almost nothing): 3× on `mnist`, 7× on `shakespeare`, 8× on `mnist-cnn`. So `"auto"` taking WebGL before `"wasm"` on hardware holds, but for the tiniest models.
- **`"webgl"` takes 2 to 4 times as long as `"webgl2"`**, and four times the memory with float textures; bytes take the memory of `"webgl2"` and, on large models, longer again (decoding and encoding every value).
- **The convolutions** are what is left between `"webgl2"` and `"webgpu"` on `mnist-cnn`: direct, a pixel per result, against WebGPU's tiles in shared memory, which WebGL does not have. Four values per texel (open question 1) is the next thing to measure there.

**Four values per texel, 2026-12-02.** Tried for the convolutions (`shaders/packed.js`): a first draw packs the image and the kernel into a texture of the kernel's own, four of the channels the sum runs over in each texel (RGBA32UI on `"webgl2"`, which a kernel now asks for with `scratchLayout`), and a second sums the `dot()` of texel pairs, a fetch per four values instead of one per value. Alone, at `mnist-cnn`'s shapes on `"webgl2"` (each time with the few milliseconds it takes to make the inputs): the second layer's convolution 24.5 → 17.9 ms, its input gradient 35.6 → 17.3 ms, a 64-channel layer 17.6 → 15.0 ms; the results within 2e-6 of the interpreter's. In a training step, the median of three passes:

| Benchmark | `"webgl2"` | `"webgl"` | `"webgpu"` |
| --- | ---: | ---: | ---: |
| `mnist-cnn`, direct | 113 | 250 | 18.4 |
| `mnist-cnn`, packed | 88.5 | 241 | 17.8 |

So `"webgl2"` trains `mnist-cnn` 21% faster, and `"webgl"`, whose time goes elsewhere (float textures four times as large, more draws), 4%. Kernel selection takes the packed kernels where the sum runs over 8 channels or more, so not for a first layer of one channel, nor on bytes. `"webgl2"` is now 1.4 to 5 times slower than `"webgpu"`. Packing the kernel gradient (a sum over positions, which would pack four output channels a pixel and so need a packed result) came later, in [WebGL speed](2026-12-02-webgl-speed.md).

## Testing

WebGL exists only in browsers, so the cases are in `tests/webgl-cases/`, which uses nothing of Node, as `tests/webgpu-cases/` does, and shares its checks. `tests/browser.test.js` runs them in Chromium through Playwright on the GPU and on SwiftShader, each case on `"webgl2"` and on `"webgl"`. Where Playwright's own Chromium is not installed (as on the machine this was written on), it falls back to Microsoft Edge, so the browser tests run wherever one of them is; CI installs Chromium. Since 2026-12-02 they also run in Playwright's Firefox 159 and WebKit 27.2 (`tests/browser-engines.test.js`), where every case passed at the first run, on the AMD GPU (Firefox's WebGL through ANGLE on Direct3D 11 too; WebKit names its renderer only "Apple GPU"); CI installs them as well. In Node, a test checks that both backends say they are not available there, and that `addResource()` says why.

## Risks

- **Driver differences.** WebGL runs on many GPUs and drivers, some with poor float support; the tests run on one GPU and on SwiftShader. A device that misbehaves can be passed over by `isAvailable()` once it is known. One showed itself in step 2: ANGLE on Direct3D 11, on the AMD GPU, treats an `int` made from a `uint` (a texel's word) as unsigned wherever both appear, and shifts it right as a uint, so `(x << 24) >> 24` and `x > 0 && uint(x) > y` gave unsigned answers there and signed ones on SwiftShader. The GLSL works around it: no signed right shifts, and signs read from the bits as uints.
- **Draw overhead** may make small models slower on WebGL than on `"wasm"`. `"auto"` prefers WebGL anyway where it has hardware; the benchmarks of step 2 show whether that holds. They did, but for the smallest model ([Benchmarks](#benchmarks)).
- **WebGL 1 on old phones** is the one place where `highp` floats in fragment shaders can be missing. `isAvailable()` is false there (`getShaderPrecisionFormat`).

## Decisions

Made on 2026-12-01:

1. **Both backends together**, sharing one folder: the dialects are designed together rather than WebGL 1 retrofitted.
2. **float32 first**: the other dtypes run on the host in step 1 and come in step 2.
3. **The browser tests fall back to Microsoft Edge** where Playwright's Chromium is not installed.
4. **`"auto"` passes over WebGL on a software renderer**; naming the backend still uses it.

Made on 2026-12-01, for step 2:

5. **`"webgl2"` holds 32-bit words** in R32UI textures, rather than a texture format per dtype, which would have made `allocate()` take a dtype and plans reuse buffers only of one format.
6. **`"webgl"` leaves int32 and uint32 on the host**, rather than holding them in 8-bit limbs.
7. **WebGL 1 without float rendering is supported**, by packing float32 values into bytes.
8. **Composite ops get WebGPU's kernels but attention's**, which stays a decomposition.

Made on 2026-12-02, from the benchmarks:

9. **Convolutions pack four values per texel in a texture of their own**, rather than every texture holding four: the device's memory stays one value per texel, and only the kernels that gain pack.

## Open questions

1. Whether four values per texel (RGBA) pays for the products, as TensorFlow.js found. For the convolutions, yes ([Benchmarks](#benchmarks)): a fifth less time a step of `mnist-cnn` on `"webgl2"`. For the kernel gradient too, with a packed result: [WebGL speed](2026-12-02-webgl-speed.md), and for `matmul` and `dense`.
2. Whether a `WebGlDevice` should take an existing context from the application (a canvas it draws on), as WebGPU's `device` option is meant to. Yes, and `"webgpu"` a `GPUDevice`: [An application's own GPU device](2026-12-02-applications-own-devices.md).
