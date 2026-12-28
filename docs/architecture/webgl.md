# The WebGL backends

How `"webgl2"` and `"webgl"` are built. Their design, and the measurements behind it, are in [docs/plans/done/2026-12-01-webgl-backends.md](../plans/done/2026-12-01-webgl-backends.md), [WebGL speed](../plans/done/2026-12-02-webgl-speed.md) and [the WebGL review](../plans/done/2026-12-15-webgl-review.md); this is the code as it is. What each backend lacks is in [backend-features.md](backend-features.md); what users are told, on the website's `pages/docs/backends.html`.

## The backends and their contexts

- `src/backend/webgl/` holds both backends. `index.js` makes the two backend modules from one description, with the WebGL version as a parameter; everything else is shared.
- `context.js` opens a context, WebGL 2 or WebGL 1, with float32 in fragment shaders and no extension needed, on an `OffscreenCanvas` where there is one (also in a worker), else a canvas element. On WebGL 1, `rendersFloats` tells whether `OES_texture_float` and `WEBGL_color_buffer_float` let it render to float textures.
- **Which GPU.** A resource's `device` chooses the context's power preference: an index or a name among `listContexts()`, a context of each preference named by its renderer (a browser may give the same for both; on Windows the system chooses a browser's GPU). The device's `name` is the renderer.
- **The application's context.** `device` may be the application's own context of the backend's version, or its canvas (`applicationContext()`): told apart by what they have, not by `instanceof`, which fails across realms; a canvas's context of that version, or one opened there. The context is then not the device's (`own: false`), and removing the resource leaves it open. A context that is already lost is refused as lost.
- **A lost context.** No device calls `preventDefault()` on `webglcontextlost`: it does not restore a context (its textures and programs are gone with it; the resource is added again), and whether the application's is restored is the application's decision. A device listens for the event until it is removed.
- **Limits** read at the start: the texture size (the smaller of `MAX_TEXTURE_SIZE` and `MAX_VIEWPORT_DIMS`, rounded down to a power of two), the texture units, the draw buffers.
- **Software renderers** are told by name (`WEBGL_debug_renderer_info`), because `failIfMajorPerformanceCaveat` still gives a context on SwiftShader. `isAvailable({ auto })` is false for `"auto"` there, where `"wasm"` is faster; named, the backend runs there.
- **`"auto"`** (`backend/registry.js`) passes over a device its probe refuses, and one that cannot be made (a context the browser no longer gives, after a GPU reset), and goes on to the next backend.
- Node has no WebGL: both backends say they are not available.

## The probe

`probe.js`, its checks and verdict in `../gpu/probe.js` (step 4 of [the solid-backends plan](../plans/done/2026-12-08-solid-backends.md)):

- `createDevice()` makes the device, then runs one shader on it as a kernel runs, through the device's textures of the kind it picked, `program()`, a draw and a read: 8192 elements in segments of 1024, each a check.
- What it checks: float32 multiplication, addition and division within 2^-20 of the host's; whole numbers up to 2^24 and the indices of elements past 2048 (`a + i`) exact; on `"webgl2"`, NaN, the infinities and -0 through addition and multiplication bit for bit (`"webgl"` promises no bits, and its segments check the plain arithmetic).
- A device that falls short is destroyed and refused with a `DeviceRefusedError` (`src/errors.js`) whose `shortfalls` name each check it failed with its first mismatch.
- A context of the device's own is probed once per backend, kind of texels and renderer (the results are kept); the application's each time. `isAvailable()` does not probe, so that it stays cheap. The probe adds tens of milliseconds to opening a device (30 to 75 ms for the WebGL cases' two, on SwiftShader, in Firefox and in WebKit).
- WebKit's WebGL 1 on Linux reports highp and calculates at half precision (11 bits, whole numbers above 65504 infinite, element 2049 read as 2048): it is refused, holding floats or bytes. WebKit's WebGL 1 on Windows (Playwright's 27.2) passes, and runs every case.
- `alterProbes()` lets the tests change what a probe reads back, and `tests/cases/webgl/probe.js` hands the backend a context that lies (a Proxy that reports highp and rounds what it reads to half precision), so that the refusal is tested in every browser.

## The device

The device (`device/`, `WebGlDevice`) has memory of its own (`hostMemory: false`).

### Textures and texels

A buffer is a texture with one value per texel, `{ texture, width, height, count }` (`textures.js`): the flat index folded into rows of a power-of-two width, as square as the texture size allows, so that an index splits into a column and a row exactly, also in float arithmetic. What a texel holds is the device's `target.texels`:

| `texels` | Backend | Texture | A value |
|---|---|---|---|
| `"words"` | `"webgl2"` | R32UI | a 32-bit word, as a WebGPU buffer holds it (a float32's bits, an integer's, a bool's 0 or 1): memory is not typed, a plan reuses a buffer for any dtype, values keep their bits (NaN's payload, -0, subnormals). WebGL 2 renders to R32UI without extensions |
| `"floats"` | `"webgl"` where WebGL 1 renders to float textures | RGBA float, the value in red | four times the memory (WebGL 1 renders to no one-channel float format), which `byteLength()` and `gw.memory()` count |
| `"bytes"` | `"webgl"` where it does not | RGBA8 | the four bytes of a float32 value, least significant in red, which shaders decode and encode (`decodeFloat()`, `encodeFloat()`); transfers move the bytes as they are |
| `"words4"` | `"webgl2"`, a kernel's own packed texture | RGBA32UI | four words a texel (`scratchLayout { packed: true }`) |

- The `texels` option of `"webgl"` chooses, which the tests use to run every case on bytes too.
- **The largest value** (`planTexture()`): a texture of `maxTextureSize` squared texels on `"webgl2"` (2^28 values at 16,384), and 2^24 values on `"webgl"` (GLSL ES 1.00 counts in float32). A larger one is refused before anything is allocated, with an `OutOfMemoryError` whose message names the limit and what to do (a smaller batch, `"webgl2"`, `"webgpu"`, `"wasm"`).

### The dtypes each backend holds

`dtypes.js`, by version:

- `layoutOf(dtype, version)`: the GLSL type a dtype is calculated in (`compute`: float, int or uint), the arithmetic its values follow (`kind`), how a result is rounded to it, the parameters of `gpu/formats.js` for narrow floats and codebooks.
- `supports(op, dtype, version)`: the kernels' dtype entry. `toTexels()`, `fromTexels()`: host values to texels and back.
- `"webgl2"` holds what `"webgpu"` holds, in 32 bits (no float16 storage): float32, int32, uint32 and bool natively, the narrow dtypes widened.
- `"webgl"` holds every dtype whose values float32 holds exactly, as float32 values, and calculates integers in float32, exact below 2^24. On the host: products of 16-bit integers, long sums of integers, uint32, `randomUniform` (its step), and int32 but as indices.
- A value of a dtype the device cannot hold stays on the host also where a file gives it (`place()` of the variable store: a checkpoint's float64 optimizer state).

### int32 as indices on `"webgl"`

`indices.js` (step 9 of [the solid-backends plan](../plans/done/2026-12-08-solid-backends.md)):

- The GPU holds an int32 value as the float32 nearest to it, exact below 2^24 in magnitude. Rounding is monotonic, so a larger value stays at least 2^24 in magnitude, of its sign, and equal to no value below.
- The device stores no int32 value (`canStore()`: a variable, a tensor or a kept result holds every value as it is, and `layoutOf()` marks int32 `indices`). But an instruction takes int32 values on the GPU where its result is exact from them as held, which the device tells placement through `holdsFor(instruction, program)` (`holdsOnDevice()` of `core/runtime/executable/sides.js` asks it for placement, the coverage check and the notes):
    - `gather`, `indexSelect`, `scatterAdd`, `indexAdd` and `indexMax`, their indices, along an axis of at most 2^24 elements (an index out of range stays out of range and names no element);
    - `greater` and `equal`, where the other operand is known to be below 2^24; a `cast` to bool;
    - any op, on values known to be below 2^24: constants whose values all are, `argMax`'s results along such an axis (the one op that gives int32 on `"webgl"`, written as a float), and what shares their memory.
- So `Embedding`, its gradient, the sparse losses and their accuracy stay on the GPU: a `shakespeare` step on `"webgl"` took 13.3 ms instead of 35.7.

### Writes, reads and waits

- Writes upload with `texSubImage2D`.
- A read takes the texture as it is when it is asked for, and resolves after the next `submit()`:
    - on WebGL 2 through a pixel buffer and a fence, polled, so that the page does not wait while the GPU works (`reads.js`);
    - but where nothing is recorded in the task after the submit (the read waits alone, as a prediction's does, not a training step's, whose next step runs meanwhile), the pixel buffer is read at once, which waits for the GPU: browsers say a fence has passed late (Firefox some 5 ms after the work), and a prediction took 5.9 ms in Firefox, 0.6 to 0.9 this way;
    - on WebGL 1 at once.
- A wait (for a fence, or for programs to compile) looks between tasks (`waiting.js`): for its first few milliseconds through `nextTask()` (`gpu/tasks.js`: a `MessageChannel`), since browsers delay a nested `setTimeout()` by 4 ms, longer than a small model's step takes on a GPU; then through timers, which a hidden tab throttles.

### Copies

`copy()` is a draw that copies texels as they are (`copies.js`, `shaders/copies.js`):

- a whole texture into one as wide (a variable's staging, a plan's memory): each pixel its own texel, the width, the count and on `"webgl"` the source's height as uniforms, so that one program serves every size; into another, the shader has the source's own width and height;
- a range into a range of another, from offsets (a batch stacked from samples on the device): over the target's rows that hold the range, discarding the texels outside it, the bounds and the target's width as uniforms (`setUniforms()` of `programs.js`), so that one program serves every range from a size of texture.

### Pixels

`pixels.js`, `shaders/pixels.js`, `shaders/sampling.js`; `Tensor.fromPixels()` and `toPixels()`:

- An image that is not a texture of the context is uploaded into one of its own (`texImage2D` of the image, with the upload state; a source the context does not take goes through an `ImageBitmap`). A draw over the rows of the tensor's texture that hold the image writes its values: an 8-bit format's sampled values times 255, rounded.
- Resized (`size`, `fit`), it reads the four nearest pixels and weighs them itself, with the numbers of `core/tensor/resize.js` as literals, as the host does (not with the GPU's linear filtering, whose weights keep a few bits); at the image's own size it reads one.
- `"interpolation": "nearest"` reads the pixel whose index `pixelFloorDivide()` works out in whole numbers, the scale in lowest terms: ints on GLSL ES 3.00; on 1.00 floats where every number of the arithmetic stays below 2^24 (`nearestInFloats()`, per axis), and otherwise the host's own indices, read from a table (`nearestTables()`: an RGBA8 texture for the draws of one call, an index in two bytes, the sampler after the image's), so that the pixel is the host's at any size (3,179 pixels made 2,649 took a neighbour in floats).
- `"contain"`: a target pixel is outside the image, and 0, where its column or row is not among those whose centres are inside (`resize.inside`, which `insideRange()` of `core/tensor/resize.js` works out in whole numbers, for every interpolation: a centre's coordinate in floats put a centre on the image's edge on different sides in float32 and float64).
- `"area"` loops over the pixels the target pixel's square covers, at most `ceil(s) + 1` along each axis, a constant bound with a `break`, as GLSL ES 1.00 wants.
- The application's texture is read as it is, with nearest filtering and clamped edges, which the draw sets and then sets back (`getTexParameter`).
- A tensor draws into the application's texture through the device's framebuffer, or into the context's canvas (the default framebuffer, `{ canvas: true }` of `draws.js`), flipped so that its first row is the top; an 8-bit target gets each value rounded within 0 to 255 (`pixelByte` of `functions.js`).
- The shaders outside the dialect's `source()` (copies and pixels) start with its `prologue()` and `valueIndex()`.

### The application's buffers

On `"webgl2"`, `bufferCopies` (`buffer-copies.js`) copies between a tensor's texture and the application's `WebGLBuffer` (`fromBuffer()`, `toBuffer()`):

- into the texture by `texSubImage2D` of `RED_INTEGER` words from the buffer bound as the pixel unpack buffer;
- into the buffer by transform feedback: a vertex shader reads each word (`texelFetch`), the rasterizer off, the canvas's framebuffer bound (a draw needs a complete one), the buffer unbound from the other targets (transform feedback refuses a buffer bound elsewhere).

### Submits, allocations and a lost context

- `submit()` flushes, takes every error flag the context has (`contextError()`: `getError()` gives one a call, and a context keeps one of each kind, so that none is left to fail later work) and resolves the reads. A lost context is `ResourceLostError`; `OUT_OF_MEMORY` is `OutOfMemoryError`; any other error gives its codes, and in an application's context says the error may be the application's. Where a submit fails, the reads asked for before it reject with its error, marked handled. A submit that need not wait (`submit(false)`: a run of an eager op or a Computation that reads nothing back, [the eager ops' plan](../plans/done/2026-12-28-eager-ops.md)), with no read asked for, leaves the error flags to the next submit that waits and flushes later (`device/flushes.js`, through `send()` of `reads.js`): at the 16th such submit, or in the next task, so that a run of small draws does not flush each (a `flush()` cost Edge about 20 µs a call), and a large one waits for no longer than a task.
- `allocations.js` keeps the textures with their bytes. `allocate()` plans the texture first (`planTexture()`), refuses one larger than the device holds by name, asks the resource's memory limit (`requireRoom()`), and only then makes it. A freed texture is kept for the next allocation of its kind of texels and size (`#keep()` and `#take()`): at most 4 of a size and 64 MB in all, the size freed longest ago let go first, and not counted in `gw.memory()`, which counts what models and tensors hold. A texture made costs the context an allocation and the clear that WebGL gives every new texture, which the eager ops and Computations, whose results are made for each run, paid at every call: an add of 10^6 values took 235 µs a call in Edge, and takes 32 (2026-12-28). `freeAll()` deletes the kept ones too.
- A freed buffer is refused by name where work would use it (`requireLive()`: a tensor disposed while a read of it, or a step it is fed to, had not started yet), as on WebGPU.
- A texture freed while the last draw's framebuffer still has it attached is detached first (`release()` of `draws.js`), and so is the application's texture after `toPixels()` into it: a context keeps a deleted texture's memory while a framebuffer that is not bound has it attached.
- A plan's scratch textures made before one that fails are freed (`shareScratch()`).
- A lost context makes the device lost: every call, the pixels' and the buffer copies' too, throws `ResourceLostError` (a lost context knows none of its textures and buffers, which is not to be taken for one of another context), a submit rejects with it, as do its reads, and a program that did not link on a lost context is that error too.

## The context's state

`state.js` ([the plan](../plans/done/2026-12-02-applications-own-devices.md)):

- Draws need no blending, depth, stencil or scissor test, face culling, rasterizer discard or dithering (on by default in WebGL, and free to change the bytes a draw writes, which texels of bytes and 8-bit pixels must keep), every color channel written, no sampler object on the units they read (WebGL 2: a sampler's filtering would leave an integer texture incomplete), and a vertex array of the device's own (an empty one on WebGL 2; on WebGL 1 one with attribute 0 on the corners, through `OES_vertex_array_object`, or the context's attributes, the others disabled, without it).
- Uploads and reads need no pixel buffer bound and the pixel store's defaults: no flip, no premultiplied alpha, the browser's colour-space conversion, an alignment of 4, no row length or skips.
- In a context of its own the device sets this once. In an application's, it sets it before each draw, upload and read, and leaves its own objects bound: the application sets its state again before it draws (three.js: `renderer.resetState()`). Per call, because the application may draw between two of the device's calls in one task; it costs nothing measurable on `mnist-cnn` and `shakespeare`, and 1 to 5% of a step of `mnist` (`node tests/bench/browser/browser.mjs --backend webgl2,webgl2:shared`).

## Programs and draws

- A kernel is a draw. `programs.js` compiles a fragment shader per kernel with the one vertex shader, whose triangle covers the output texture (from `gl_VertexID` in GLSL ES 3.00, from a buffer of corners in 1.00), once per source; with `KHR_parallel_shader_compile` side by side, and `compiled()` waits for them, as WebGPU's pipelines.
- **Shapes are constants of a shader**, so each batch size and each model has programs of its own. Compiling a program takes 100 to 300 ms on ANGLE over Direct3D 11, longer for long loops with large bodies.
- **The program cache.** A device keeps the 512 programs used most recently (`PROGRAM_LIMIT`; past it, the least recently used are deleted, down to three quarters), and a plan that still holds a released program's handle compiles it again by using it, at once. Kept for the device's life, a small model's `fit()` at two batch sizes and `predict()` at ten more left 93 programs behind after it was disposed, and three such models 174.
- A program that did not compile throws, with the log, the source and the label its kernel gives it (`program(source, inputs, label)`: the op, the shape of its result, the pass; `fused(...)` for a fused group), where it is first used.
- `draw(program, inputs, outputs)` binds the inputs to texture units 0, 1, ... (the samplers `input0`, `input1`, ...), attaches the outputs (several through draw buffers) and draws. An earlier output that stays attached is detached first, since a draw cannot read a texture that is attached (a feedback loop); for the same reason the device makes no assignment in place (`inPlace: false`).
- `maxBindings`, the most textures one draw reads, is the device's texture units (`MAX_TEXTURE_IMAGE_UNITS`, 16 on most GPUs): fusion splits groups to it, and `concat` draws its inputs in passes of that many. The option `drawBuffers` lowers the outputs per draw, which the tests use to cover WebGL 1 without `WEBGL_draw_buffers`.

## GLSL

### The dialects

`glsl/`: a shader is written once, through a `Glsl` (`dialect.js`), for GLSL ES 3.00 (`"webgl2"`) and 1.00 (`"webgl"`).

- Indices are ints in 3.00. GLSL ES 1.00 has no integer arithmetic it promises, so there they are floats that hold integers (exact below 2^24, the largest tensor of `"webgl"`), divided by `idiv()`: the float quotient, corrected by the quotient of the exact remainder and then by one, so that it is exact for a division off by several units in the last place (GLSL ES 1.00 promises no precision of one; the probe allows 2^-20).
- The tagged template `glsl.code` writes interpolated numbers as index literals of the dialect; `div()`, `mod()` and `loop()` give the rest. Every loop's bound is a constant of the source (GLSL ES 1.00 wants it so).
- Each input has a function `input{j}_at(index)` that reads its element and decodes the texel (`texels.js`) into the GLSL type its dtype is calculated in (`computeOf()`: on words, `uintBitsToFloat()` for a float).
- `source()` writes the whole shader from the inputs' counts and dtypes and the results' values and dtypes (`inputsOf(node)` gives a node's inputs): the pixel's flat index `i`, the outputs, each encoded as its texels hold it (zero past the result's end), and the helper functions used:
    - `functions.js`: `tanh` as Cephes', `sigmoid`, `Math.max`'s and `Math.min`'s rules (which GLSL ES 3.00 tests on the bits and 1.00 cannot), `idiv()`;
    - `numbers.js`: exact powers of two, rounding half to even (which GLSL ES 1.00 lacks), the conversions of floats to integers as typed arrays make them;
    - `math.js`: the math functions of WebGPU's `wgsl/math.js` in both dialects ([webgpu.md](webgpu.md)): `pow` (`pow.js`) and `exp` and `log` at their limits, `sin` and `cos` (`trig.js`, exact past 8192, which on GLSL ES 1.00 splits a float into its bits with `log2()` corrected by exact powers of two), `erf`, `log1p`, `expm1`, `divF32` and the exact floored remainder; NaN and the infinities from the bits on GLSL ES 3.00 and from comparisons on 1.00;
    - and those made for the shader (`helper()`).
- Ops that only move values (transpose, slice, concat, gather) read and write them as `Glsl.moved`, the words as they are on `"webgl2"`.

### Values of every dtype

`values.js` is WebGPU's `Shader` for both dialects:

- `round()` to a dtype: integers wrap or saturate, in uint arithmetic on GLSL ES 3.00 and in float arithmetic on 1.00; narrow floats and codebooks through the functions of `rounding.js`, which on GLSL ES 1.00 find the exponent with `log2()` corrected by exact powers of two, and search a codebook's levels with a tree of comparisons.
- `widen()`, `convert()` (a cast, as `castValues()`), `maxOf()`, `minOf()`, `reluOf()` (which keeps NaN and -0 on GLSL ES 3.00, decided on the bits: Mesa's drivers, in Firefox, and WebKit's make `max(x, 0.0)` of `x < 0.0 ? 0.0 : x`, and ANGLE's Direct3D 11 of a mask of the bits by that comparison, which loses both).
- On GLSL ES 1.00, NaN is made while the shader runs, as 0 / 0 of two zeros the compiler cannot know (`notANumber()`: ANGLE's Direct3D 11 folds 0.0 / 0.0, and makes 1 of z / z), and seen as x times a 1 the compiler cannot know unequal to x (`isNaNF()`, the larger of 1 and twice the fraction of the pixel's centre: ANGLE's Direct3D 11 made false of x != x for a function's result; Mesa's compiler made x plus an unknown 0 unequal to x into that 0 unequal to 0, so that Firefox on Linux lost NaN until 2026-12-26; and Direct3D's took x times twice the fraction alone for (x times the fraction) times 2, whose x / 2 it flushed to 0 below 2^-125), also where a NaN becomes an integer (`truncToWhole()`, `quantizeF32()`), so that NaN rounds to a narrow float without NaN as 0, as on the host.
- Comparisons of int32 with floats are exact below 2^24 (`greater(16777217, 16777216.0)` is false on the GPU), which the conformance sweep's rules allow.

### The element-wise emitter

`elementwise.js` is the emitter: one `EXPRESSION` table for every dtype, as the WGSL one. A group's outputs are drawn up to the draw buffers at once, and drawn again for the rest; its inputs, scalar constants among them, take a texture unit each. `indexing.js` has `offset()`, the offset an element reads when broadcasting, transposing or reducing. Divisions of floats (`div`, `quantize`) go through `divF32()`, since a GPU's a · (1 / b) makes 0 of a division by 2^126 or more.

### What drivers do otherwise

Each has a case that fails without it ([the review](../plans/done/2026-12-15-webgl-review.md) lists them):

- ANGLE on Direct3D 11, on an AMD GPU, treated an `int` made from a `uint` as unsigned where both appear, and shifted it right as a uint. So the GLSL never shifts an int that can be negative right (indices, which are not, are: `i >> 6`) nor compares `x` and `uint(x)` together: the sign is read from the bits (`intToFloat()`, the mixed comparison of `greater`), and the half of an exponent is a division (`floatRounding()`, for bfloat16).
- Its compiler saturates an overflow it calculates itself (`exp(1000.0)`, `1e38 * 1e38`) to the largest float, and folds `x * 2^a * 2^b` into `x * 2^(a + b)`, which can overflow: GLSL ES 1.00 makes infinity from a value known only when the shader runs (`infinity()`), and never scales by two powers of two in a row.
- Direct3D flushes float32 numbers below the normal ones to 0 (and SwiftShader does): `pow` of a negative whole power squares 1 / x where x^n would be such a number.
- SwiftShader's `log(0)` is -88 and its `log2` of the largest float 128: `logF32` and `pow` keep their limits by hand.
- Bytes are written as (k + 0.25) / 255, for GPUs that round down (none tested does).

## Kernels

`shaders/`, registered in `kernels/` for both backends, each for the dtypes `supports()` allows on it.

### One draw a kernel

| Op | Kernel | What a pixel does |
|---|---|---|
| `matmul`, `matmulTransposed` | `products.js` | a dot product per result element |
| the reductions | `reduce.js` | its group, in order |
| `transpose`, `broadcastTo`, `slice` | `shape.js` | reads an offset |
| `concat` | `shape.js` | reads the input whose range holds it; in passes of `maxBindings` inputs where there are more, each discarding the others' pixels |
| `conv2d`, `conv2dTranspose`, `conv2dKernelGradient` | `conv.js`, `kernel-gradient.js` | direct, of any dilations, `pads` and groups (`convolutionGeometry()` in `../gpu/geometry.js`), sums by `productSum()` in the result's compute type |
| `gather`, `indexSelect` | `gather.js`, `pick.js` | reads the one index its row names |
| `scatterAdd`, `indexAdd`, `indexMax` | `gather.js`, `pick.js` | loops over every index, adding the values of those that name its row (`indexMax` keeping their largest): work of rows times indices |
| `cumulativeSum` | `scan.js` | adds up its row up to itself, in the host's order: work that grows with the square of a row's length |
| `argMax` | `scan.js` | its row; NaN tested on the bits on `"webgl2"`, the index a float on `"webgl"` |
| `resample` | `resample.js` | loops over its row of the table of taps, a constant the plan writes once into a texture (`constant0`) |
| `randomUniform` (`"webgl2"`) | `random.js` | Philox from 16-bit halves, as in WGSL |
| each element-wise op | the emitter | a group of one |

### Kernels of several draws

- A kernel of several draws is a `passesKernel()` (`kernels/helpers.js`): each pass reads some of the node's inputs and the kernel's own textures ("scratch0", "scratch1", ..., which the plan allocates) and draws into one of them, or into several through draw buffers (`output` an array).
- A kernel that needs a device's draws to write several textures says so with `supports`, so that a device that draws one output at a time (WebGL 1 without `WEBGL_draw_buffers`, or `drawBuffers: 1`) neither chooses it nor takes it when forced.
- A kernel whose draws write a texture of their own and read it in the next has several, since a draw cannot read the texture it writes: it asks with `scratchLayout: { parts: [{ byteLength, packed }, ...] }`, and gets `{ parts }`.
- **Shared scratch.** A plan's kernels share their scratch textures (`allocateScratch()`, `device/scratch.js`), since they run one after another and write their textures before they read them. On `"webgl2"` textures of one kind of texel and one width are interchangeable, whatever their height (a GLSL ES 3.00 shader finds a texel from the width alone), so a kernel's textures of a kind and width take the shared ones of that class in turn, all of a class as large as its largest user needs (a draw into several textures needs them of one size). GLSL ES 1.00 reads at coordinates divided by the height too, so on `"webgl"` they share a size. With a texture each, the packed kernels took `shakespeare`'s peak memory from 92 to 224 MB; shared, it is 99.

### Composite ops, and layers as one op

- `logSumExp` over any axes (`logsumexp.js`, since 2026-12-16: a pixel per group, its largest value and then its shifted exps, the shift 0 where the largest is not finite, from its bits on `"webgl2"`; lowered, its `isFinite` ran on the host on `"webgl"`, which the losses of classes, written on it, then waited for in every step). `softmax`, `logSoftmax` (`softmax.js`), `normalize`, `normalizeGrad` (`normalize.js`) and `reduceMaxGrad` (`max-grad.js`) have kernels for float32: a pixel per row or group draws its statistics into the scratch texture, then a pixel per element draws the result. `variance` is one draw, a pixel per group. `groupLayout()` (`groups.js`) gives the offsets of a reduction's groups, which the reductions use too.
- Few long groups (a BatchNormalization's channels, each of every position of a batch) would leave a GPU idle, a pixel a group: `variance`, `normalize` and `normalizeGrad` have split kernels (`normalize-split.js`), chosen where there are fewer than 16,384 groups of 1,024 values or more. A pixel per chunk of a group (chunks of about the square root of a group, neighbouring pixels on neighbouring groups) draws the chunk's mean and sum of squared distances from it (or `normalizeGrad`'s two sums); a pixel per group combines its chunks (Chan's formula: the means weighted by their counts, the sums of squares with each chunk's distance to the whole's mean); the elements are then drawn as unsplit. ResNet-20 of the cifar10 example trained in 361 ms a step on `"webgl2"` with a pixel a group, and trains in 34; ResNet-50 at a batch of 16 in 669 and 289 ([the review](../plans/done/2026-12-15-webgl-review.md)).
- A Dense or Conv2D layer as one op (`dense`, `conv2dBias`, put in by the rewrite rules) is the product with its bias and activation (`productSum()`).

### Packed convolutions

- `conv2d`, `conv2dBias` and `conv2dTranspose` whose sums run over 8 channels or more have packed kernels (`conv-packed.js`), chosen by cost, which hold four values per texel in their own texture (`scratchLayout: { packed: true }`: RGBA32UI on `"webgl2"`, the usual RGBA float on `"webgl"`; not on bytes, which hold one value a texel).
- They and the blocked kernels take dilations and `pads`, and one group: a grouped convolution runs directly, its kernel gradient directly or split (whose element indices `parts()` in `kernel-gradient.js` finds for any groups).
- The first draw packs the image and the kernel, four of the channels the sum runs over in each texel; the second sums the `dot()` of texel pairs, a fetch per four values. In a `Glsl`, an input of `packed: true` is read by `input{j}_at4()` as a vec4, and a result of `packed: true` is a vec4.

### Split reductions and kernel gradients

- Few results of long sums would leave most of a GPU idle, a pixel each (a convolution's bias gradient sums every position of a batch into each channel), so the reductions (`reduce-split.js`) and the kernel gradient have split kernels too, for float32, which kernel selection takes where they pay: a pixel per chunk of a result draws a partial sum, neighbouring pixels taking neighbouring results, then a pixel per result adds up its chunks.
- A reduction's chunks are about the square root of a result's elements long (32 to 1,024), so that both draws' loops are about as long: with chunks of 1,024, 64 sums of 4,096 values (a Dense layer's bias gradient in `shakespeare`) left 256 pixels to the first draw and took ten times as long. The kernel gradient's are 1,024 positions.

### The kernel gradient, packed and in blocks

- Packed (`kernel-gradient-packed.js`), chosen where the result has 8 output channels or more: a draw packs the result's gradient, four output channels a texel; a draw writes, for each chunk of the gradient's rows, kernel element and four output channels, the vec4 of their partial sums (a fetch of the image and one of the gradient per four products, neighbouring pixels taking neighbouring input channels: twice as fast as the other way round); a draw adds up the chunks, as many as leave the second draw about 131,072 pixels. At `mnist-cnn`'s shapes it took 12.8 ms where the direct kernel took 37.5 (the second layer's), and 5.5 where the split one took 10.5 (the first layer's).
- In blocks (`kernel-gradient-blocked.js`), for images of 4 channels or more: the image packed too, a pixel per chunk, tap, 4 input channels and 4 output channels, a fetch of each giving 16 products, partial sums into four textures through draw buffers (7.1 ms at the second layer).

### Convolutions in blocks

`conv-blocked.js`, chosen over the packed kernels where a draw writes four textures and the result has 4 channels or more: the packed kernels' pack, then a pixel per 4 positions along a row and 4 output channels, whose 4 kernel texels make a `mat4` and whose 4 image texels each add a `vec4 * mat4` (64 products from 8 fetches), into four textures, from which a last draw draws the result with `conv2dBias`'s bias and activation (6.8 ms where the packed kernel took 10.9, at the second layer).

### Products, packed and in blocks

- Packed (`products-packed.js`), chosen where the sum runs over 8 values or more: a draw packs `a`'s rows and `b`'s columns along the sum, four values a texel (neighbouring pixels read neighbouring texels of `b`); a draw sums the `dot()` of texel pairs, with `dense`'s bias and activation; where the results are too few to keep a GPU busy (a weight's gradient: 4,096 results of sums over 4,096 rows in `shakespeare`), the sum is cut into chunks of at least 16 texel pairs, as many as leave about 131,072 pixels, whose partial sums a third draw adds up. At `shakespeare`'s shapes 1.4 to 3.9 ms where the direct kernel took 2.3 to 7.2, the pack included.
- In blocks (`products-blocked.js`), for 4 rows and 4 columns or more, where a draw writes four textures: the same pack, then a pixel per block of 4 x 4 results (and chunk), whose 4 texels of `b` make a `mat4` and whose 4 texels of `a` each add a `vec4 * mat4`, into four textures, then a draw that adds up the chunks with `dense`'s bias and activation: 1.1 to 2.3 times as fast as the packed ones. Its partial sums hold the whole result, even in one chunk.
- A product of transposes (`matmulTransposed`, put by the rewrite rule `matmul-transposed` where a transpose feeds a `matmul`: a weight's gradient, attention's keys) reads its inputs through the transposes' axes (`productOperands()` in `products.js`), directly, packed and in blocks, so no draw copies the transpose: `shakespeare` took 56.8 ms a step with the transposes, 46.4 without.
- The packed and blocked kernels say with `supports` that they need texels of four values (not bytes), and the blocked ones four draw buffers.

### Attention

On `"webgl2"`, `attention` and `attentionGrad` have kernels for float32 (`attention.js`, `attention-grad.js`: `webgl2.attention.rows`, `webgl2.attentionGrad.rows`; step 9 of the solid-backends plan), after WebGPU's (FlashAttention: no score or weight of every pair is stored):

- WebGL has no workgroup memory, so a draw first packs the sequences into a texture of the kernel's own, a row's four numbers a texel, padded with zeros (`packPass()` of `packing.js`, which the packed convolutions and kernel gradients use too).
- Attention draws a pixel per step and chunk of the value's texels (four, or as many as divide them, up to the draw buffers): it walks over the positions the step may look at, keeping softmax's largest score and sum as each score comes, and writes a texel of its chunk to each of up to four textures; a third draw lays the result out.
- Its gradient packs the query, key, value and the result's gradient, draws each step's statistics (largest score, sum, g · o: a texel a step), then all three gradients in one draw, a pixel per chunk of a row, and lays them out: 4 draws where the decomposition took about 25, 3 where its forward pass took 10. A `shakespeare` step took 5.56 ms where the decomposition took 5.87, and 93.5 MB at its peak where it took 99.7.

### What is lowered, and what results promise

- Other composite ops are lowered to their decompositions: attention with dropout, and attention on `"webgl"` (its kernels need packed texels, which bytes are not, while a composite op is kept only where a general kernel runs it), `quantizedMatmul` and its relatives; and every composite op in other dtypes than its kernel's.
- Integer results are exact. Float results agree with the interpreter within float32 precision, and narrow ones are rounded as the host rounds them.
- GLSL does not promise NaN and infinities through arithmetic, so `"webgl2"` handles them from the bits, as WebGPU does, and keeps -0; `"webgl"`, which sees no bits, promises neither. The conformance sweep holds each to its promise (`tests/cases/conformance/agreement.js`).

## Narrow floats on the float32 kernels

The packed, blocked and split kernels of the products, convolutions and reductions declare float32 alone. bfloat16, float16 and the FP8 formats, which a texel holds as a float32 (`storageDType()`), take them cast around: the kernel draws into a texture of its own, and the `cast` kernel's draw rounds that into the result (**Kernel dtypes** in [compiler-and-runtime.md](compiler-and-runtime.md)), so they are chosen by cost as for float32, at the price of that draw and of that texture, which the plan keeps. A precision plan of narrow floats saves no memory on WebGL: every texel is 32 bits (128 on `"webgl"`'s float texels).

## Tests

- `tests/cases/webgl/`, in the browser only: Chromium (`tests/browser/browser-webgl.test.js`, on the GPU and on SwiftShader), Firefox and WebKit (`browser-engines.test.js`; see [testing-and-tools.md](testing-and-tools.md)). `shared.js`: a model trains in an application's context, with the state it leaves set otherwise between the steps; `models.js`: what models do since the backends were built (phases, averages, a shared BatchNormalization, precision plans, checkpoints, imported weights), against the CPU; `edge-cases.js`: fixed bugs.
- The conformance sweep on its own page (`tests/browser/browser-conformance.test.js`, `browser-engines-conformance.test.js`).
- `tests/unit/backends/webgl.test.js`, in Node: the layout, the scratch textures, the dialects' sources, and float32 emulations of what GLSL ES 1.00 calculates in floats (`idiv()` with divisions off by up to 8 units in the last place, and nearest's index with its tables).
- The benchmarks: `tests/bench/browser/browser.mjs` (training), `browser-inference.mjs`, `browser-profile.mjs`, `browser-kernels.mjs`, and for the large networks `browser-large.mjs` and `browser-large-kernels.mjs` ([tests/bench/README.md](../../tests/bench/README.md)).
