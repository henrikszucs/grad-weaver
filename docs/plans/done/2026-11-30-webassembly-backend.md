# Plan: WebAssembly backend ("wasm")

**Status:** all 6 phases implemented (2026-11-30 to 2026-12-01): the backend, its memory and its variables, the assembler, the matrix products, convolutions, attention, normalization, pooling and the reductions in WebAssembly SIMD, on one thread or several, generated element-wise code shared among the threads, and steps that return Promises on a page's main thread, which stays free while the threads compute. Networks train about twice as fast as on `"js"` on one thread, and 1.2 to 2.8 times as fast on eight; softmax, gather and the other ops run on the `"js"` kernels. `"auto"` picks it where there is no GPU. See [Phases](#phases).
**Date:** 2026-11-30

## Goal

Train and run models several times faster on a CPU than the `"js"` backend does, wherever JavaScript runs (browsers, Node.js, Deno, Bun), with no native code, and with the results bit for bit those of the interpreter, as `"js"` gives them. The only user-facing change is a backend name:

```js
await gw.backend.addResource({ "id": "cpu", "backend": "wasm" });
```

## Why

On a CPU, a training step spends 70 to 90% of its time in the innermost loops of matrix products and convolutions (profiles of `mnist` and `cifar10-cnn`). The `"js"` kernels ran them at about 2 GFLOP/s: scalar JavaScript, one multiply-add per instruction, on one core. PyTorch reaches 48 to 77 GFLOP/s on one core of the same machine, so `"js"` was 25 to 50 times slower on the benchmarks (`tests/bench/baselines/2026-11-30-wsl-cpu.json`). Register blocks took `"js"` to about 5 GFLOP/s, and 10 to 17 times slower than PyTorch on one core (see [Meanwhile: the current backends](#meanwhile-the-current-backends)), which is about as far as scalar JavaScript goes: it has no vector instructions and no shared-memory threads of its own.

## Boundaries between the backends

| | `"js"` | `"wasm"` (this plan) | `"webgpu"` |
|---|---|---|---|
| Role | The reference's twin and the portable fallback: every op, every dtype | Fast CPU training and inference | GPU training and inference |
| Code | JavaScript, with generated element-wise loops | WebAssembly SIMD for the heavy ops; the `"js"` kernels for everything else | WGSL |
| Threads | One, or a pool of workers on shared memory (the `threads` option) | The same pool | The GPU's |
| Results | Bit for bit the interpreter's | Bit for bit the interpreter's, for any number of threads | Within float32 precision |
| Runs where | Everywhere | Everywhere with WebAssembly SIMD (every current browser, Node.js 16.4 and later, Deno, Bun); threads only where shared memory is allowed | Where WebGPU is |

- `"js"` stays plain JavaScript, on one thread or, with the `threads` option, several. It is optimized only within that boundary (see [Meanwhile: the current backends](#meanwhile-the-current-backends)), because it is what every other backend is checked against, and what runs where nothing else does.
- `"wasm"` takes no op away from `"js"`. It adds kernels for the ops that dominate training, and runs every other op with the `"js"` kernels and the JavaScript emitter, on the same memory, without copies: both are host memory. So `"wasm"` covers every op and dtype from its first day, and gets faster one kernel at a time.
- `"webgpu"` is unaffected. Later, the work that placement puts on the host (float64, small work) could run on `"wasm"` kernels instead of `"js"` ones; that is not part of this plan.
- `"auto"` asks `"cuda"` or `"rocm"`, then `"webgpu"`, `"webgl2"`, `"webgl"`, `"wasm"`, `"js"`. `"wasm"` is available where WebAssembly SIMD is (`WebAssembly.validate` of a small SIMD module).

## What the experiments showed

Measured on 2026-11-30 in WSL on an Intel Core i7-12700KF (8 performance and 4 efficiency cores), with prototype kernels plugged into the `"js"` kernel registry; the scripts are described under [Testing](#testing). Every variant gave bit for bit the results of today's kernels, on data with NaN, infinities and -0, and every benchmark ended with the same accuracy.

- **Bit for bit with SIMD and threads.** Each result element keeps its additions in the reference's order, in doubles: SIMD runs across output columns as `f64x2` pairs, register blocks span several rows, threads split rows. No element's sum changes order. (The products of float32 values are exact in doubles, so even a fused multiply-add would round the same; WebAssembly does not fuse.)
- **One thread** (speed against today's `"js"` kernels):

  | | JavaScript, register blocks | WebAssembly, scalar | WebAssembly SIMD |
  |---|---|---|---|
  | Matrix products (4 shapes) | 2.4 to 2.9× | 3.3 to 4.3× | 5.8 to 7.2× |
  | Convolution, forward | | | 5.8 to 6.6× |
  | Convolution, input gradient | 1.9 to 2.2× (memory order only) | | 11.5 to 13.6× |
  | Convolution, kernel gradient | | | 4.5 to 6.2× |

  The best block was 4 rows by 8 columns (16 `f64x2` sums).
- **Threads:** a pool of workers on a shared memory, synchronized with `Atomics`. Products reached 31 to 41× today's speed, convolutions 23 to 106×, up to 115 GFLOP/s. Most of the gain comes by 8 threads (the performance cores); beyond, an even split of rows waits for the efficiency cores.
- **End to end** (ms per training step):

  | Benchmark | `"js"` before its register blocks | SIMD, 1 thread | SIMD, 8 threads |
  |---|---|---|---|
  | `mnist` | 26.8 | 6.8 (4.0×) | 4.1 (6.6×) |
  | `cifar10` | 423 | 94 (4.5×) | 38 (11.1×) |
  | `california-housing` | 1.50 | 0.72 (2.1×) | 1.23 (1.2×) |
  | `mnist-cnn` | 1,640 | 408 (4.0×) | 205 (8.0×) |
  | `cifar10-cnn` | 3,791 | 676 (5.6×) | 313 (12.1×) |
  | `shakespeare` | 1,909 | 872 (2.2×) | 745 (2.6×) |

- **Copies** of operands into a WebAssembly memory and of results out cost 0.3 ms per 8 MB: small, but a backend should not need them.
- **Small work loses with threads:** synchronizing costs more than `california-housing`'s products.
- **What was left** after these kernels: max pooling's forward and gradient (half of `cifar10-cnn`'s step with 8 threads), and normalization, attention and reductions (most of `shakespeare`'s). They have threads now too (see below).

## Design

### Device and memory

- **One WebAssembly memory per resource** holds every buffer of the resource's plans, its variables and its steps' inputs. An arena allocator hands out regions. Kernels in WebAssembly address them directly, and the `"js"` kernels see them as typed arrays.
- **The device is host memory** (`hostMemory: true`): kernels run when they are called and `Executable.run()` returns at once, as on `"js"`. The host plan (`host-plan.js`) makes one typed array per allocated `ArrayBuffer` today; it learns to make typed arrays over regions (a buffer, a byte offset and a length).
- **Variables and inputs** live in the memory too. Today the `VariableStore` holds its own typed arrays; on `"wasm"` it allocates them from the device, so that kernels read weights without copying them, and `DeviceVariableStore`'s split between host and device copies is not needed.
- **Growing the memory** detaches its buffer (or, for shared memory, leaves views at their old length), which invalidates every typed array over it. A plan's peak memory is known before its first run (`model.plan()`), so the memory grows only while a plan is prepared, never during a step, and the typed arrays of prepared plans are made again afterwards.
- **Limits:** a 32-bit WebAssembly memory holds at most 4 GB. Larger models need memory64, which not every runtime has yet; until then such a model fails to plan with `OutOfMemoryError`.

### Kernels

- **The heavy ops first:** `matmul`, `matmulTransposed`, `dense`, `conv2d`, `conv2dBias`, `conv2dTranspose`, `conv2dKernelGradient`. Later: max pooling's `reduceMax` and `reduceMaxGrad`, `normalize`, `normalizeGrad`, `variance`, `attention`, `attentionGrad`, `reduceSum`.
- **Dtypes:** float32 and float64, the dtypes of training. Every other dtype uses the `"js"` kernel, on the same memory.
- **SIMD with double sums:** blocks of 4 rows by 8 columns of `f64x2` sums, products added in the reference's order. Summing in float32 (`f32x4`) would do twice the work per instruction but would not give the reference's results, so it is not offered; a precision policy could allow it later (see [Precision optimization](../2026-11-27-core-architecture.md#precision-optimization)).
- **Borders:** a convolution skips the taps that fall outside the image, as the reference does (adding zero times an infinite weight would give NaN). Blocks of pixels inside the image take a fast path; blocks at the border sum each pixel's valid taps on their own.
- **Writing the modules** (decided on 2026-11-30): kernels are written as WebAssembly text, as the experiments wrote them, and assembled when the backend needs them by a small assembler in `src/backend/wasm/assembler/`, as `emit.js` writes JavaScript and `wgsl/` writes shaders. It takes the subset of the text format that the kernels use (S-expressions, nested expressions, named locals and labels, the memory import, shared or not) and its table holds only the instructions they use (about 35 kinds in the experiments); anything else is an error that names the instruction and the function. A kernel needing a new instruction adds it to the table. Modules are compiled once per process (cached by their text), on the calling thread, and posted to the pool's workers, which instantiate them over the shared memory. Measured before deciding (Node 26, the experiments' modules): a product module is 1.3 KB and the convolutions' 2.5 KB, compiling takes under 0.1 ms, and shapes as constants instead of parameters gave nothing (1.00× on three product shapes), so a module varies only by block size, dtype, epilogue and shared memory, and shapes are parameters. Not chosen:
  - modules assembled at build time with `wabt` (5.5 MB as a dev dependency): the tests and browser pages import `src/`, which would then need generated modules committed into it, and phase 5 needs code generated at run time anyway (fused element-wise groups, the optimizer's update);
  - a JavaScript builder API instead of text: more verbose, and the experiments' generators, whose results were bit for bit, would not port as they are;
  - C, Rust or AssemblyScript: a native toolchain for every contributor, and a compiler that chooses the order of instructions, which bit-for-bit results depend on.

  Tests pin each instruction's encoding (bytes made once with `wabt` and checked against the specification), validate every kernel variant with `WebAssembly.validate`, and check the errors; `wabt` is not a dependency.
- **Content Security Policy:** compiling WebAssembly needs `'wasm-unsafe-eval'` where a page restricts it (the JavaScript emitter already needs `'unsafe-eval'`). Without it, `isAvailable()` is false and `"auto"` takes `"js"`.

### Threads

`"js"` has had this pool since 2026-11-30 (`src/backend/js/threads/`, the `threads` option); `"wasm"` uses the same pool, with jobs that run WebAssembly.

- **A pool of workers** per resource (`worker_threads` in Node.js, `Worker` elsewhere), sharing the resource's memory. A kernel splits its work into units (rows of a product, rows of pixels, a kernel gradient's taps and channel blocks), which the workers take from an atomic counter, so that slower cores take fewer.
- **Bit for bit for any number of threads:** each result element is computed by one thread, in the reference's order.
- **Waiting:** the calling thread sleeps in `Atomics.wait` until the workers are done, which keeps steps synchronous. Node.js, Deno, Bun and browser workers allow it; a browser page's main thread does not, so there it waits asynchronously instead (`Atomics.waitAsync`, phase 6): the workers compute, and a step returns a Promise. A browser without `Atomics.waitAsync` makes it spin while the workers compute, which keeps that core busy for the step as computing on it would.
- **Shared memory** needs cross-origin isolation in browsers (`Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers). Without it, a resource with more than one thread is refused.
- **Small work stays on one thread:** below 2^20 multiply-adds (`THREAD_WORK` in `threads/run.js`), a kernel computes alone. The experiments bracket it: `california-housing`'s products (at most 0.3 million multiply-adds) lost with threads, and `mnist`'s (13 million) were 6 times faster.
- **The number of threads** is the resource option `threads` (a whole number, default 1): `addResource({ "backend": "js", "options": { "threads": 8 } })`, and the same for `"wasm"`.

### Selection, plans and diagnostics

- `"wasm"` registers its kernels in the kernel registry under its own backend name, and the `"js"` kernels under `"wasm"` too (the same functions), so that kernel selection works as it does today: the cheapest kernel that handles the node.
- `model.plan()` shows which kernel each node got. A `"wasm"` model's diagnostics are those of `"js"`: every op runs, in its own dtype.

## Meanwhile: the current backends

Until this backend exists, `"js"` gets faster within its boundary, in plain JavaScript, with the same bit-for-bit results. Done on 2026-11-30:

- **Register blocks** in the matrix products (`matmul`, `matmulTransposed`, `dense`) and the convolutions (`conv2d`, `conv2dBias`, `conv2dTranspose`, `conv2dKernelGradient`): 4 by 4 sums kept in local variables, so that every value read from memory feeds four multiply-adds. Products went from 2.2 to 5.2 GFLOP/s; convolutions, which ran at 1.0 to 2.4 GFLOP/s, now run at 5.2 to 5.7: about what scalar JavaScript reaches.
- **Transposes read in place:** `matmulTransposed` reads a transposed matrix where it is, instead of copying it first.
- **The input gradient:** `conv2dTranspose` read the kernel with a stride in its innermost loop and ran at half the speed of the other convolutions; in blocks it is 4.6 to 5.6× faster.
- **Normalization, reductions and max pooling's gradient** walk their input a row at a time, instead of computing every element's group with a division or building a map of them: `normalizeGrad` 4.2× faster, `normalize` 5.6×, `reduceMaxGrad` 1.5×; `reduceSum`, `reduceMean` and `reduceMax` have such kernels too.

End to end, on the same machine as the experiments, every benchmark trains 2.1 to 2.8× faster than the WSL baseline (`tests/bench/baselines/2026-11-30-wsl-cpu.json`) and reaches the same accuracy: `mnist` 28.5 to 11.2 ms per step, `cifar10` 424 to 202, `cifar10-cnn` 3,754 to 1,345, `shakespeare` 1,898 to 861. What remains for `"js"`: the attention kernels sum one row at a time (about 240 ms of `shakespeare`'s step), and the first convolution of an image with 1 or 3 channels has inner loops too short for blocks.

**Threads** (the `threads` option, later the same day): the products and convolutions share their units with worker threads on shared memory, each result element computed by one thread in the reference's order. With 8 threads, the benchmarks train 1.8 to 4.1× faster than on one, with the same accuracy: `mnist` 11.2 to 3.9 ms per step, `cifar10` 202 to 51.5, `cifar10-cnn` 1,345 to 330, `shakespeare` 861 to 484; `california-housing`'s products are too small for threads. Then the rest of the kernels that took time: the reductions, max pooling's gradient and normalization share the slices of their first axis (or a reduction's columns), and attention and its gradient their heads. With 8 threads, `shakespeare` went from 484 to 246 ms per step (attention's gradient 157 to 27 ms, attention 71 to 14, `normalizeGrad` 44 to 16), `cifar10-cnn` from 330 to 221 (max pooling's gradient 69 to 7.5 ms, its forward 31 to 4.6) and `mnist-cnn` from 204 to 130, each with the same results; the others did not change (`tests/bench/baselines/2026-11-30-wsl-cpu-8-threads-all.json`). What is left on the CPU is the products and convolutions themselves.

`"webgpu"` is out of reach of these measurements (WSL has no WebGPU adapter); its next steps are measured on a machine with one, with `tests/bench/kernels/kernels.mjs`.

## Phases

1. **Device and memory (done, 2026-11-30):** the `"wasm"` backend with its memory, the host plan's typed arrays over regions, variables in the memory, and the `"js"` kernels registered for it. Every test that runs on `"js"` runs on `"wasm"` and passes; no kernel is faster yet.
   As built:
   - **The backend** (`src/backend/wasm/`): `isAvailable()` compiles a 43-byte SIMD module (so it is false without SIMD, and under a Content Security Policy without `'wasm-unsafe-eval'`). The option `threads` is read as on `"js"` (`poolFromOptions()` in `backend/js/threads/pool.js`); with more than one, the memory is shared and the `"js"` pool computes on it as it is (`memory.buffer` is a SharedArrayBuffer, so nothing is copied to scratch memory). Not picked by `"auto"` (the module says `auto: false`) until phase 2 makes it faster.
   - **The memory** (`memory.js`): an arena in one `WebAssembly.Memory` (at most 4 GiB): first fit, freed neighbours merged, regions aligned to 16 bytes. It grows by what is missing, and by at least a quarter of its size, so that a plan that allocates its buffers one by one grows it a few times only. It never shrinks; removing the resource frees it.
   - **Growth**, the risk named below, is handled by a `generation` that every growth raises: the host plan records the typed arrays it made (with their type and length, since a detached array has lost its length) and makes them again at a run whose generation differs; a variable store does the same per variable; and a run takes the variables' arrays only after the plan is prepared, again if taking them grew the memory. The first version made the arrays again from the old arrays' lengths, which detached arrays report as 0: attention's kernel then failed on its output. `tests/wasm.test.js` grows the memory between the steps of a training step, by its own plans and from outside, and compares every result and variable with the interpreter bit for bit.
   - **Variables** live in the memory (`MemoryVariableStore`, for a device that says `holdsVariables`); a new value is copied into its region, and `hostData()` gives a copy for saving, which training cannot change under it. `gw.memory()` counts them.
   - **Kernels:** `inheritKernels("wasm", "js")` in the kernel registry lists every `"js"` kernel for `"wasm"` too, with its own name (`js.matmul.rows` in `model.plan()`), and gives `"wasm"` the `"js"` generator (`js.generated`). Inputs and constants stay where they are (host arrays outside the memory); phase 2 decides whether the plan copies them in or the kernels copy their operands, as the pool does.
   - **Tests:** `npm run test:wasm` (in CI) runs the whole suite with `"wasm"` as the default CPU backend (`tests/on-wasm.js`), and every test passes on both; `tests/browser.test.js` trains on `"js"` and `"wasm"`, on one thread and three, in Chromium from the bundle, with the same losses.
   - **Speed** (`npm run bench -- --backend js,wasm`, one thread, median of 3): `mnist` 11.52 and 11.52 ms per step, `cifar10` 197.7 and 199.5, `california-housing` 0.65 and 0.66, with the same accuracy: keeping the variables in the memory, and copying their new values in, costs nothing measurable. `npm run bench:compare` was not run for this phase, which changes no kernel.
2. **Products (done, 2026-11-30):** the assembler (see [Kernels](#kernels)), and WebAssembly SIMD kernels for `matmul`, `matmulTransposed` and `dense`, one thread.
   As built:
   - **The assembler** (`src/backend/wasm/assembler/`: `parse.js`, `numbers.js`, `opcodes.js`, `encode.js`, `instructions.js`, `functions.js`, `module.js`; `index.js` has `assemble(text)` and `compileModule(text)`, cached by the text) takes the subset decided above, with a table of 131 instructions. `tests/wasm-assembler.test.js` pins the bytes of modules that use every instruction and kind of immediate, and of the experiments' kernels, as `wabt` 1.0.39 makes them (no opcode of the table differed from the specification), runs some, and checks 31 kinds of error. Every product module assembles to `wabt`'s bytes too; one takes about 7 ms, once per process.
   - **Operands in the memory** (`core/runtime/executable/host-memory.js`): on a device whose kernels need them there (it has `contains()`), the host plan copies its constants into its own memory when it is prepared, and, when it runs, each input, and each variable of a store outside the memory, into a region of the plan (a variable's on its first such run). So every operand of a kernel is in the memory, wherever the step's data comes from; a model's variables already are (`MemoryVariableStore`). A plan holds a copy of its input batch: on `"wasm"`, a prepared plan is that much larger than on `"js"`.
   - **The kernels** (`kernels/product-text.js`, `products.js`): `wasm.matmul.simd`, `wasm.matmulTransposed.simd` and `wasm.dense.simd`, for float32 and float64 results whose operands have the result's dtype. A module per variant (dtype, b's columns contiguous or not, epilogue none, bias or bias and relu, shared memory or not) holds six functions: blocks of 4 rows by 8, 2 and 1 columns, and of 1 row by the same, which cover any shape (rows % 4, columns % 8, an odd column); each loops over the products of a batch too, so a call is a whole range. Shapes are parameters, as measured. `matmulTransposed` reads a matrix with its two axes swapped where it is (a's rows or b's columns by stride); its other forms, and other dtypes, run on the `"js"` kernels. `dense` rounds the sum, adds the bias and rounds again with `f32x4.add` (equal to `Math.fround` of the double sum of two float32 values), then applies relu with `v128.bitselect` and `f32x4.lt`, which keeps -0 and NaN as the reference's `x < 0 ? 0 : x` does. Each module is instantiated once per device (`device.instantiate()`).
   - **Selection:** cost 0.1 against the `"js"` kernels' 0.25, except on a device with several threads, where a product of at least `THREAD_WORK` multiply-adds goes to the `"js"` kernels, which share it among the threads (until phase 4). `supports()` looks only at dtypes and the form, since it is also asked while a step is compiled, with the batch dimension unknown.
   - **Results:** bit for bit the reference's: a scratch check of all 24 variants against the `"js"` block loop (120 products with NaN, infinities and -0 among the values, leftover rows and columns, an empty sum, batches, a transposed a), and `tests/wasm-products.test.js` against the interpreter (every form in both dtypes at five shapes, the forms left to `"js"`, weights in the memory and outside it, a model that trains to the losses of `"js"`). The whole suite passes on `"wasm"` (`npm run test:wasm`), and in Chromium on one thread and three.
   - **Speed** of one product (float32, 1 thread): 14.7 to 14.8 GFLOP/s where b's columns are contiguous, 2.4 to 2.7 times the `"js"` blocks, as in the experiments; 11.1 GFLOP/s, 1.8 to 1.9 times, where b is read transposed (an input's gradient), since each column is then loaded on its own. Packing b would bring that case up to the other. End to end (`npm run bench`, 1 thread, median of 3): `mnist` 11.23 to 5.73 ms per step, `fashion-mnist` 11.57 to 5.78, `cifar10` 198.8 to 94.5, `cifar100` 201.6 to 97.2, `california-housing` 0.67 to 0.41, `shakespeare` 845 to 622 (40 steps), each with the same accuracy. The convolutional networks change little until phase 3. `npm run bench:compare` (which now runs both CPU backends; `tests/bench/README.md`, baseline `2026-11-30-wsl-cpu-wasm-products.json`): `mnist` 2.1×, `cifar10` 2.0×, `shakespeare` 1.4×, the convolutional networks 1.0×.
   - **"auto"** picks `"wasm"` where there is no GPU, now that it is faster and gives the same results as `"js"`: a Content Security Policy without `'wasm-unsafe-eval'` makes it unavailable, and `"auto"` takes `"js"`. The tutorials that train on less data on a CPU check for both.
3. **Convolutions (done, 2026-11-30):** `conv2d`, `conv2dBias`, `conv2dTranspose`, `conv2dKernelGradient`, one thread.
   As built:
   - **The blocks' text is shared** (`kernels/block-text.js`): loading a term's weights, the multiply-adds, the stores with the epilogue, the locals; the products and the convolutions put their own loops and addresses around them.
   - **conv2d and conv2dBias** (`conv-text.js`): blocks of 4 neighbouring pixels of a result row by 8 channels (and the shapes left over, as for the products), whose terms are each tap's input channels against its weights, which are contiguous over the output channels. Where all 4 pixels see a tap, they share each weight read; where only some do (at a border, or with strides), each of those sums the tap on its own; a tap outside the image is skipped, never added as a zero. Each element gets its terms in the reference's order (taps by kernel row, then column; then input channels).
   - **conv2dTranspose** is the same function with the transposed positions: a tap's input is ((oh + top - i) / down, (ow + left - j) / across) where both divide exactly. Its kernel [kh, kw, c, o] is read with the result's channels c as columns, which are `o` apart; rather than load them one by one (which made the products 30% slower, phase 2), the kernel copies it with each tap's two channel axes swapped into scratch memory first, so its weights are read as conv2d's. For that, **host plans give kernels scratch memory**, as GPU plans do: `create()` returns `scratch` (bytes), the plan allocates it, and `run(inputs, output, scratch)` gets it as a Uint8Array, remade when the memory grows.
   - **conv2dKernelGradient** (`kernel-gradient-text.js`): a call per tap, over the rectangle of result positions whose input is inside the image (as the `"js"` kernel finds it), in blocks of 4 input by 8 output channels, the terms in the reference's order (batch, row, column).
   - **Results:** bit for bit the interpreter's, in `tests/wasm-conv.test.js`: every op and conv2dBias with and without relu, both dtypes, six shapes (whole blocks, leftover pixels and channels, one channel, strides of 2 and 3, both paddings, a kernel larger than the image), NaN, infinities and -0 among the values, and infinite weights at the corner taps, which borders skip; a kernel that let a pixel see a tap outside the image fails 3 of its 4 tests. A convolutional network with a strided layer trains to the losses of `"js"`.
   - **Speed** of one op at `cifar10-cnn`'s shapes (batch 128, float32, 3 x 3 kernels): the second and third layers (32 to 64 and 64 to 64 channels) run at 11.8 to 14.6 GFLOP/s, 2.2 to 2.5 times the `"js"` kernels, forward, transposed and kernel gradient alike. The first layer, on images of 3 channels, gains 2.6 times forward but only 1.6 to 1.7 times in its gradients: its sums over 3 input channels, and its 3-channel transposed result, are too short for the blocks. End to end (`npm run bench:compare`, 1 thread, baseline `2026-11-30-wsl-cpu-wasm-conv.json`): `mnist-cnn` 702 to 329 ms per step (2.1 times), `cifar10-cnn` 1,231 to 604 (2.0 times), with the same accuracy; the other benchmarks as after phase 2. Most of what is left of `cifar10-cnn`'s step on `"wasm"` is still its convolutions (about 470 ms of 604); max pooling and the rest of the step on the `"js"` kernels take the remainder.
4. **Threads (done, 2026-11-30):** the pool of `"js"`, with jobs that run the WebAssembly kernels.
   As built:
   - **Jobs:** each kernel of phases 2 and 3 is a job (`defineJob()`), as the `"js"` kernels' are, which `runJob()` gives the device's pool where it has one and the job has at least `THREAD_WORK` multiply-adds, and runs on the calling thread otherwise, with the same code: `wasm.product`, whose units are the rows of all its products (whole products in one call each, the others row by row); `wasm.convolve`, result rows; `wasm.kernelGradient`, a tap's blocks of 4 input channels. A job is plain numbers: byte addresses and sizes, since every operand is in the shared memory. The cost rule that sent large products to the threaded `"js"` kernels is gone: these kernels always cost 0.1.
   - **Modules on the workers:** a device shares each module it instantiates, with its memory, with its pool's workers once (`pool.share()`, a message the workers keep in `SHARED` of `js/threads/jobs.js`), under a key (`device.instanceKey()`); each thread finds its own instance by that key (`threads.js`: the calling thread's is the device's, a worker makes its own on first use). Messages to a worker arrive in order, so a job finds what was shared before it. The workers import the `"wasm"` kernels, which define the jobs' kinds; removing the device ends its workers and forgets its keys.
   - **Where a chunk starts:** the threads take chunks of whole grains (4 rows of products), which need not start at a product's first row in a batch whose products have rows that are not a multiple of 4. A block of 4 rows must not run into the next product (it would read the wrong b and write over rows another thread computes), so `multiplyRows()` works out each chunk's blocks of 4 rows and the rows left over per product.
   - **Results:** bit for bit the interpreter's, for any number of threads: `tests/wasm-threads.test.js` runs every kernel on 3 threads at sizes above `THREAD_WORK` (also a batch of 3 products of 45 rows, whose chunks of 12 rows start in the middle of products), checks that the workers computed some chunks, and trains a convolutional network on 1, 2 and 3 threads to the losses of `"js"`. In Chromium, the workers receive the modules and the memory and compute their chunks (checked once from the sources; `tests/browser.test.js` trains on 3 threads from the bundle). That the workers take part in a given run depends on how busy the machine is (the test runner runs files side by side, and these jobs are quick), so the tests that check it run a step again, up to 50 times, until they have.
   - **Speed** (`npm run bench:compare -- --threads 8`, baseline `2026-11-30-wsl-cpu-wasm-8-threads.json`, ms per step, `"js"` on 8 threads in brackets): `mnist` 2.97 (3.82), `mnist-cnn` 66.9 (121), `fashion-mnist` 3.00 (3.88), `cifar10` 35.9 (50.4), `cifar10-cnn` 115 (218), `cifar100` 37.0 (51.6), `california-housing` 0.54 (0.69), `shakespeare` 211 (236), each with the same accuracy. Against `"wasm"` on one thread: 1.8 times (`mnist`) to 5.2 times (`cifar10-cnn`). Faster than the experiments' prototype on 8 threads (`mnist` 4.1, `cifar10` 38, `mnist-cnn` 205, `cifar10-cnn` 313), since the rest of a step is shared among the threads now too, on the `"js"` kernels. Still 3.9 to 6.2 times slower than PyTorch on 10 threads on the Dense and convolutional networks, 13 times on `shakespeare`.
5. **The next bottlenecks (done, 2026-12-01):** pooling, normalization, attention and reductions in WebAssembly (they have threads on `"js"` already), and the optimizer's update (generated code over ranges of elements).
   Measured first (a profile of every kernel and of the generated code, on `"wasm"`): on 8 threads, half of `shakespeare`'s step was generated element-wise code, which ran on one thread (its GELU and GELU's gradient: 96 of 211 ms), and on one thread, attention and its gradient were 243 of 617 ms, all on the `"js"` kernels. `cifar10-cnn` is still mostly its convolutions; max pooling and its gradient come next. So the steps, by what they save: element-wise code on the threads, attention, normalization, pooling and the reductions.
   As built (steps 1 and 2, 2026-11-30; steps 3 and 4, 2026-12-01):
   - **Element-wise code on the threads** (`backend/js/emit.js`): the emitted function computes a range of elements, and on a device with a pool a fused group is a job of kind `elementwise`, whose elements the threads share in grains of 256; each worker gets the function's source once (`pool.share()`, which now gives a key once) and compiles it itself, and broadcast index maps go on shared memory once. It stays JavaScript: `Math.exp` and `Math.tanh` are the engine's, as the reference's, and WebAssembly has neither. Each element is computed on its own, so any split gives the same results. It serves `"js"` too, but there the pool would copy every input that is not on shared memory for every job (its variables and the batches it is fed), which costs what the few operations of an element do: a group goes to the threads only where every such input is a single value. Measured on `"js"` on 8 threads before that rule: `cifar10` 34% slower (the optimizer's update copying its weights), after it as before.
   - **Attention** (`kernels/attention.js`, `attention-heads.js`): a head of a sample at a time, as the `"js"` kernels, whose arithmetic it does step by step: the head's products in WebAssembly, with the products' functions (its scores, the weights times the values, and the gradient's five products, all of whose terms the `"js"` loops add in the order of a product's), and softmax and the scores' gradient in JavaScript, with `Math.exp`. Each thread gets scratch memory of its own (the plan allocates a part per thread; the pool now tells a job's `run()` its thread's index), for the head's key and value as columns and its scores, weights and gradients in the dtype. The JavaScript loops work on float64 arrays that one native copy fills from the memory and gives back: loops that read the memory's float32 and float64 arrays directly ran at half the speed once both dtypes had run in a process. Bit for bit the `"js"` kernels' (`tests/wasm-attention.test.js`: 144 forms, self- and cross-attention, keys and values of other sizes, masks of every shape that broadcasts, causal or not, both dtypes, on 1 and 3 threads; a causal mask that let a step see one position more fails them all). At `shakespeare`'s shapes, on one thread: attention 42.5 to 18.9 ms, attention and its gradient 138 to 49 ms.
   - **A worker's view of the memory:** a worker's JavaScript reads the memory through its own `memory.buffer`, which can lag behind a growth on another thread (V8 tells a worker between tasks); once, in a busy full test run, a worker failed in an attention job, which reruns did not reproduce. A job now carries the memory's size, and a view that is too short is refreshed with `grow(0)`, or fails saying so. A worker's failure now reaches the calling thread's error with the worker's message (written into the control block), which until then said only that a thread had failed.
   - **Speed** (`npm run bench:compare`, ms per step): on 8 threads (baseline `2026-11-30-wsl-cpu-wasm-attention-8-threads.json`, after phase 4 in brackets, `"js"` on 8 threads after the slash): `shakespeare` 110 (211) / 175, `cifar10` 22.0 (35.9) / 54.2, `cifar100` 23.8 (37.0) / 53.6, `mnist` 2.61 (2.97) / 3.83, `fashion-mnist` 2.54 (3.00) / 4.19, `mnist-cnn` 63.0 (66.9) / 125, `cifar10-cnn` 113 (115) / 240, `california-housing` 0.57 (0.54) / 0.68. On one thread (`2026-11-30-wsl-cpu-wasm-attention.json`): `shakespeare` 488 (618 after phase 3), the others as before. Each with the same accuracy as `"js"`. On 8 threads, still 3.7 to 4.3 times slower than PyTorch on 10 threads on the Dense and convolutional networks, 6.7 times on `shakespeare`.
   - **Normalization** (`kernels/normalize.js`, text in `normalize-text.js` and `lanes-text.js`): `variance`, `normalize` and `normalizeGrad` see x as a matrix of groups by elements, in the two layouts the layers make: groups that are rows (the last axes reduced: LayerNormalization) and groups that are columns (the leading axes: BatchNormalization's channels), axes of size 1 not counting. Every other operand must be a value per element of a group, per group, or one for all, and normalizeGrad's mean and variance one per group, as its gradient rule gives them. Other forms (middle axes, a scale that repeats within a group) run on the `"js"` kernels. A block is 4 float32 or 2 float64 groups, one to each SIMD lane; where the groups are rows, x's lanes are loaded one by one, where they are columns, with one load. Each group's sums are doubles, its elements added in order, and every other operation is in the dtype's own arithmetic: f32 for float32, since one +, -, *, / or square root of float32 values, rounded to float32, is exactly `Math.fround` of the double result (a double has more than twice float32's 24 bits, plus 2), which is how the `"js"` kernels compute. So the results are theirs, bit for bit (`tests/wasm-normalize.test.js`: 16 forms in both dtypes, with and without NaN, infinities and -0, groups whose elements are all equal, empty groups and none, on 1 and 3 threads with groups left over at the ends of chunks, and the forms left to `"js"`).
     Rows go through every pass a block at a time, their sums and values in locals. Columns go through each pass row by row, every block of a row in turn, their sums and values in the plan's scratch memory: the first version walked all the rows for each block of 4 channels, which reads x once per block, and ran BatchNormalization's gradient at 8.6 ns an element; row by row, 1.8. The threads share the groups: rows 4 at a time, columns 16 at a time, with their state from a multiple of 64 bytes. With 4 columns at a time, threads wrote to the same cache lines on every row, and 8 threads were 3 to 4 times slower than one; with 16, about as fast as one, since a pass over columns is bound by memory. Rows gain up to 2.3 times on 8 threads at 4 million elements, and little at `shakespeare`'s 262,144.
   - **Speed** of the kernels alone, float32, one thread (on Windows): at `shakespeare`'s shapes (rows of 64, 4,096 of them), `normalizeGrad` about 22 to 0.9 ms, `normalize` 6.5 to 0.6, `variance` 2.5 to 0.3; at BatchNormalization's ([128, 16, 16, 32], 32 columns), 85 to 1.9, 17 to 1.9, 5 to 0.9. End to end (`npm run bench:compare -- shakespeare --devices cpu --frameworks gradweaver --steps 30 --runs 3`, in WSL, before and after in one session, which was busier than the baselines'): `shakespeare` on `"wasm"` 896 to 745 ms per step on one thread, 364 to 331 on eight, with the same accuracy; no other benchmark has a normalization layer.
   - **Pooling and the reductions** (`kernels/reduce.js`, text in `reduce-text.js`): `reduceSum`, `reduceMean`, `reduceMax` and `reduceMaxGrad` (max pooling's gradient) see x as channels last, which are the lanes, after up to two kept and two reduced blocks of axes in any order (axes of size 1 do not count, and neighbouring axes of one kind are one block): max pooling's windows ([batch, height / 2, 2, width / 2, 2, channels] over the two window axes), the bias gradients of Dense and convolution layers (the leading axes), global pooling. Where the last axes are reduced (rows), each group is one channel: its sum is one chain of additions, which runs at about 1.3 ns an element, against 0.4 for normalization's lanes of 4 rows; rows are a small part of every benchmark's step. Other forms (three reduced or kept blocks) and dtypes run on the `"js"` kernels. A block is 16 float32 or 8 float64 channels, four SIMD values, so that a row of a reduction over leading axes is read as whole cache lines (normalization's columns, read 4 channels at a time, were 4.5 times slower), then one value, then one channel; reduceMaxGrad's are one value wide, which keeps its operands in registers. Sums are doubles, elements added in order and rounded once; the largest is found with `f32x4.max` and `f64x2.max` (added to the assembler, pinned against `wabt`), which are `Math.max`: NaN if there is one, and +0 above -0, so its order does not matter; reduceMaxGrad counts each group's largest elements in doubles, then gives each element the gradient times 0 or 1, divided by the count, in the dtype, as its decomposition does. Bit for bit the `"js"` kernels' (`tests/wasm-reduce.test.js`: 14 forms in both dtypes, with ties for the largest, NaN, infinities, -0 and empty groups, on 1 and 3 threads, and the forms left to `"js"`). A job's units are an outer index's chunks of channels (one block of the widest width each), which the threads share.
     Speed of the kernels alone, float32, one thread (on Windows): max pooling at `mnist-cnn`'s first layer ([128, 14, 2, 14, 2, 32]) 27.5 to 2.0 ms, its gradient 65 to 4.7; at its second ([128, 7, 2, 7, 2, 64]) 12.9 to 1.3 and 29.5 to 3.0; the first layer's bias gradient ([128, 28, 28, 32] over the leading axes) 5.1 to 1.3; `shakespeare`'s ([64, 64, 64] over the first two) 0.48 to 0.05, and its means of rows 0.97 to 0.34. On 8 threads max pooling does not gain (it reads 12.8 MB, more than the 4 MB of the machine's last cache, and is bound by memory), its gradient 1.6 times. End to end, on Windows (`npm run bench:compare` on the benchmarks whose datasets are there, before and after one after the other, on a busy machine where `"js"`, unchanged, varied by up to 83%; `tests/bench/README.md`): `mnist-cnn` on `"wasm"` 841 to 504 ms per step on one thread and 216 to 191 on eight, with the same accuracy; `shakespeare`'s reductions, profiled on 8 threads, 21.4 to 10.3 ms of its step. The other benchmarks have no pooling, and their changes are within the noise. `cifar10-cnn` was not measured, and no baseline file was made (CIFAR-10 is downloaded only in WSL, which was not available).
6. **Steps that return Promises (done, 2026-12-01),** so that a page's main thread can use threads and stay free while they compute.
   Measured first (Node 24, a job of no work posted to 2 and to 7 workers): a job's round trip, posting it and waiting until the workers are done, takes as long with `Atomics.waitAsync` as with `Atomics.wait` (37 to 47 µs with 2 workers, 74 to 86 µs with 7, in both), since posting dominates. So each kernel can give its job to the workers and let the calling thread wait asynchronously, without the queue of kernels that the threads section once considered: no step needs to be planned differently.
   As built:
   - **Where:** a pool waits asynchronously where its thread may not block and the runtime has `Atomics.waitAsync` (`waitsAsynchronously()` in `backend/js/threads/start.js`): a browser page's main thread, in Chromium, Safari and Edge. Then it has `threads` workers, which compute every shared job, and the calling thread computes none; elsewhere it has `threads - 1` and the calling thread takes chunks too. `device.threads` stays the computing threads (`listResources()`); `device.slots` counts the thread indices a job can be given (0, the calling thread, which also runs small jobs, and the workers), which the attention kernel's scratch memory is sized by.
   - **The Promise goes up:** `pool.run()` returns one, `runJob()` a Promise of its output, the kernel returns it (every kernel already returned `runJob()`'s result, and generated element-wise code now does too), its step (`steps.js`) finishes after it, and `runHostPlan()` runs the steps after it once it resolves, then copies out the results and gives the variables their new values. A step whose kernels are all below the threads' threshold still runs at once.
   - **Turns:** on such a device (`device.asynchronous`), `Executable.run()` returns a Promise and runs take turns (`inTurn()`, as on a GPU), since two runs of a plan share its buffers; `Model` awaits every step already.
   - **Node.js:** a pending `Atomics.waitAsync` does not keep a process alive, and the workers are unreferenced while idle, so a pool holds them while it waits. Removing the device while a step waits fails it with `ResourceLostError`.
   - **Tests:** `setWaiting("async")` (not public) makes the pools made afterwards wait asynchronously, also where a thread may block: `tests/threads-async.test.js` checks, in Node.js, results bit for bit for every kind of shared kernel, that other work runs while a step computes, runs that overlap, a device removed during a step, a model that trains to the losses of one thread, and that a process stays alive (it ends without the hold). `tests/browser/threads.js` trains on 3 threads on a page's main thread (now asynchronous, to the losses of one thread), and checks from the sources that a step there returns a Promise and lets a timer run while it computes; it passes in Edge 158 through Playwright.
   - **Not done:** a public option to wait asynchronously where a thread may block (a server's event loop could use it); the small kernels still run on the page's thread, so a page that must never wait runs GradWeaver in a worker (open question 3).

Each phase ends with `npm run bench:compare` on the CPU, its results added to `tests/bench/README.md`.

## Testing

- **Bit for bit, as `"js"`:** each kernel against the interpreter, in float32 and float64, on shapes with full blocks, leftover rows and columns, empty dimensions, strides and both paddings, with NaN, infinities and -0, and an infinity at a tap that the border skips. Models train exactly as the interpreter (the tests of `tests/compiler.test.js` that use the `"js"` backend run on `"wasm"` too).
- **Threads:** the same tests with 1, 2 and an odd number of threads, and a test that the results do not depend on the number.
- **Browsers:** a page for `tests/browser.test.js` that runs the cases in Chromium, with and without cross-origin isolation (one thread without it).
- **Speed:** `"wasm"` in `npm run bench` and `npm run bench:compare`, and a CPU counterpart of `tests/bench/kernels/kernels.mjs` that times single kernels (the experiments' scripts are its start).

## Risks

- **Memory growth** makes every typed array over the memory stale; a missed case is a hard-to-find bug. Prepared plans must be the only holders of typed arrays over it.
- **Two CPU backends** with kernels for the same ops: every new op needs a `"js"` kernel, and a `"wasm"` kernel only where it pays.
- **Tuned on one machine:** block sizes were chosen on x86-64 with AVX2. WebAssembly SIMD is 128 bits everywhere, so ARM (Apple silicon, phones) should behave alike, but it needs measuring.
- **Threads in browsers** depend on headers the application controls; most pages will run `"wasm"` on one thread.

## Decisions

- **2026-11-30:** WebAssembly is a backend of its own, `"wasm"`, not kernels inside `"js"`. `"js"` stays plain JavaScript: the reference's twin and the portable fallback.
- **2026-11-30:** `"wasm"` keeps the interpreter's results bit for bit, as `"js"` does: sums in doubles, in the reference's order.
- **2026-11-30, later:** threads come to `"js"` first, not with `"wasm"`: a pool of worker threads on shared memory, set with the resource option `threads` (default 1). `"js"` stays plain JavaScript; `"wasm"` will use the same pool.
- **2026-11-30, later still:** modules are written as WebAssembly text and assembled at run time by a small assembler in `src/`, which takes only what the kernels use; not at build time, not through a builder API, not from another language (see [Kernels](#kernels)).
- **2026-12-01:** on a page's main thread, a resource with threads waits for them asynchronously, and its steps return Promises (phase 6): it costs nothing measurable, and the page stays responsive during the heavy kernels. Running GradWeaver in a worker remains the way to keep every kernel off the page's thread.

## Open questions

1. ~~Writing the modules~~: decided on 2026-11-30, see [Decisions](#decisions).
2. Whether the work that `"webgpu"` places on the host should use `"wasm"` kernels.
3. ~~Whether steps that return Promises (phase 6) are worth it, or whether applications should run GradWeaver in a worker~~: both, decided on 2026-12-01 (see [Decisions](#decisions)).

## Benchmark logs

Moved here from `tests/bench/README.md` on 2026-12-01: the measurements after each step of this plan, each true on its date, on the machine and with the settings of the baselines there. The `.json` files they name are in `tests/bench/baselines/`.

### In WSL, after the register blocks, 2026-11-30

`2026-11-30-wsl-cpu-blocks.json`, from `--devices cpu --frameworks gradweaver --steps 30 --runs 1`: GradWeaver alone, at commit `3fccc5b`, whose `"js"` kernels sum blocks of 4 by 4 results in local variables (still single-threaded JavaScript, still the interpreter's results bit for bit). The same machine and settings as `2026-11-30-wsl-cpu.json`, whose PyTorch column is repeated here. Milliseconds per training step.

| Benchmark | GradWeaver before | GradWeaver after | Speed | PyTorch (1 thread) |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 28.5 | 11.2 | 2.5× | 1.10 |
| `mnist-cnn` | 1,658 | 766 | 2.2× | 58.8 |
| `fashion-mnist` | 27.0 | 11.5 | 2.3× | 0.94 |
| `cifar10` | 424 | 202 | 2.1× | 12.4 |
| `cifar10-cnn` | 3,754 | 1,345 | 2.8× | 77.3 |
| `cifar100` | 431 | 199 | 2.2× | 12.2 |
| `california-housing` | 1.41 | 0.68 | 2.1× | 0.36 |
| `shakespeare` | 1,898 | 861 | 2.2× | 52.8 |

Every benchmark reaches the same accuracy (or error) as before. GradWeaver's products and convolutions now run at 5.2 to 5.7 GFLOP/s, about what scalar JavaScript reaches; it is 10 to 17 times slower than PyTorch on one thread, and 2 times on `california-housing`. Faster CPU training needs vector instructions, which the planned `"wasm"` backend brings ([its plan](#phases)), and threads, which came next (below).

### In WSL, on 8 threads, 2026-11-30

`2026-11-30-wsl-cpu-8-threads.json`, from `--devices cpu --frameworks gradweaver --steps 30 --runs 1 --threads 8`: GradWeaver alone, at commit `33ad48d`, its `"js"` backend on 8 threads (the resource option `threads`). The same machine and settings as the baselines above; the 1-thread column is `2026-11-30-wsl-cpu-blocks.json`, and PyTorch's are from `2026-11-30-wsl-cpu.json`. Milliseconds per training step.

| Benchmark | GradWeaver, 1 thread | GradWeaver, 8 threads | Speed | PyTorch (1 thread) | PyTorch (10 threads) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 11.2 | 3.90 | 2.9× | 1.10 | 0.67 |
| `mnist-cnn` | 766 | 204 | 3.7× | 58.8 | 17.1 |
| `fashion-mnist` | 11.5 | 4.12 | 2.8× | 0.94 | 0.62 |
| `cifar10` | 202 | 51.5 | 3.9× | 12.4 | 5.80 |
| `cifar10-cnn` | 1,345 | 330 | 4.1× | 77.3 | 26.2 |
| `cifar100` | 199 | 52.3 | 3.8× | 12.2 | 6.19 |
| `california-housing` | 0.68 | 0.76 | 0.9× | 0.36 | 0.73 |
| `shakespeare` | 861 | 484 | 1.8× | 52.8 | 16.4 |

Every benchmark reaches the same result as on one thread. The threads share the products and convolutions; the rest of a step (attention, normalization, pooling, the optimizer's update) is not shared yet, which is why `shakespeare` gains least, and `california-housing`'s products are below the 2^20 multiply-adds that threads take. On 8 threads GradWeaver is 3.5 to 4.3 times slower than PyTorch on one thread on the Dense and convolutional networks (9 times on `shakespeare`), and 6 to 13 times slower than PyTorch on its 10 threads.

### In WSL, on 8 threads, every kernel shared, 2026-11-30

`2026-11-30-wsl-cpu-8-threads-all.json`, from the same command as the baseline above: the reductions, max pooling's gradient and normalization now share the slices of their first axis among the threads (a reduction of leading axes only, its columns), and attention and its gradient their heads. Milliseconds per training step.

| Benchmark | GradWeaver, 1 thread | 8 threads, products and convolutions | 8 threads, every kernel | Speed | Against 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 11.2 | 3.90 | 4.39 | 0.9× | 2.6× |
| `mnist-cnn` | 766 | 204 | 130 | 1.6× | 5.9× |
| `fashion-mnist` | 11.5 | 4.12 | 4.14 | 1.0× | 2.8× |
| `cifar10` | 202 | 51.5 | 51.6 | 1.0× | 3.9× |
| `cifar10-cnn` | 1,345 | 330 | 221 | 1.5× | 6.1× |
| `cifar100` | 199 | 52.3 | 52.4 | 1.0× | 3.8× |
| `california-housing` | 0.68 | 0.76 | 0.95 | 0.8× | 0.7× |
| `shakespeare` | 861 | 484 | 246 | 2.0× | 3.5× |

Every benchmark reaches the same result as before. `shakespeare` gains most (attention's gradient went from 157 to 27 ms of its step, attention from 71 to 14, `normalizeGrad` from 44 to 16), then the convolutional networks (max pooling's gradient from 69 to 7.5 ms, its forward from 31 to 4.6). The Dense networks have no work above the threads' threshold in these kernels; `mnist` and `california-housing` measured alone, 3 runs each, take 3.8 to 4.1 and 0.69 to 0.74 ms before and after this change alike, so their numbers here are the noise of a single run. What is left on the CPU is the products and convolutions themselves.

### In WSL, the "wasm" backend's products, 2026-11-30

`2026-11-30-wsl-cpu-wasm-products.json`, from `--devices cpu --steps 30 --runs 1 --frameworks gradweaver`: GradWeaver alone, on both CPU backends, one thread each (`compare.mjs` runs every CPU backend, and its "×" is against `"wasm"`, the faster). `"wasm"` has its matrix products in WebAssembly SIMD (phase 2 of [its plan](#phases)) and runs every other op on the `"js"` kernels. The same machine and settings as the baselines above; PyTorch's column is from `2026-11-30-wsl-cpu.json`. Milliseconds per training step.

| Benchmark | `"js"` | `"wasm"` | Speed | PyTorch (1 thread) |
| --- | ---: | ---: | ---: | ---: |
| `mnist` | 11.4 | 5.54 | 2.1× | 1.10 |
| `mnist-cnn` | 706 | 700 | 1.0× | 58.8 |
| `fashion-mnist` | 11.2 | 5.89 | 1.9× | 0.94 |
| `cifar10` | 193 | 95.2 | 2.0× | 12.4 |
| `cifar10-cnn` | 1,231 | 1,224 | 1.0× | 77.3 |
| `cifar100` | 194 | 93.4 | 2.1× | 12.2 |
| `california-housing` | 0.68 | 0.63 | 1.1× | 0.36 |
| `shakespeare` | 859 | 610 | 1.4× | 52.8 |

Both backends reach the same result on every benchmark: `"wasm"` gives the interpreter's results bit for bit, as `"js"` does. The Dense networks train twice as fast; the convolutional networks do not change until the convolutions come to WebAssembly (phase 3), and `shakespeare` gains from its projections only. On one thread, `"wasm"` is 5 to 8 times slower than PyTorch on the Dense networks.

### In WSL, the "wasm" backend's convolutions, 2026-11-30

`2026-11-30-wsl-cpu-wasm-conv.json`, from the same command as the baseline above: `"wasm"` now also has its convolutions in WebAssembly SIMD (phase 3 of [its plan](#phases)). Milliseconds per training step.

| Benchmark | `"js"` | `"wasm"`, products | `"wasm"`, and convolutions | Against `"js"` | PyTorch (1 thread) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 11.0 | 5.54 | 5.45 | 2.0× | 1.10 |
| `mnist-cnn` | 703 | 700 | 329 | 2.1× | 58.8 |
| `fashion-mnist` | 10.9 | 5.89 | 5.37 | 2.0× | 0.94 |
| `cifar10` | 192 | 95.2 | 92.4 | 2.1× | 12.4 |
| `cifar10-cnn` | 1,231 | 1,224 | 604 | 2.0× | 77.3 |
| `cifar100` | 196 | 93.4 | 94.1 | 2.1× | 12.2 |
| `california-housing` | 0.67 | 0.63 | 0.63 | 1.1× | 0.36 |
| `shakespeare` | 877 | 610 | 621 | 1.4× | 52.8 |

Both backends reach the same result on every benchmark. On one thread, `"wasm"` now trains every network but `shakespeare` and `california-housing` about twice as fast as `"js"`; it is 5 to 8 times slower than PyTorch on one thread on them. What `shakespeare` spends most of its step on (attention, normalization) runs on the `"js"` kernels still (phase 5).

### In WSL, the "wasm" backend on 8 threads, 2026-11-30

`2026-11-30-wsl-cpu-wasm-8-threads.json`, from `--devices cpu --steps 30 --runs 1 --frameworks gradweaver --threads 8`: GradWeaver alone, both CPU backends on 8 threads. `"wasm"`'s products and convolutions are jobs that the threads share now (phase 4 of [its plan](#phases)); its other ops run on the `"js"` kernels, which share theirs. The 1-thread column is `2026-11-30-wsl-cpu-wasm-conv.json`; PyTorch's are from `2026-11-30-wsl-cpu.json`. Milliseconds per training step.

| Benchmark | `"wasm"`, 1 thread | `"js"`, 8 threads | `"wasm"`, 8 threads | Against `"js"` | PyTorch (1 thread) | PyTorch (10 threads) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 5.45 | 3.82 | 2.97 | 1.3× | 1.10 | 0.67 |
| `mnist-cnn` | 329 | 121 | 66.9 | 1.8× | 58.8 | 17.1 |
| `fashion-mnist` | 5.37 | 3.88 | 3.00 | 1.3× | 0.94 | 0.62 |
| `cifar10` | 92.4 | 50.4 | 35.9 | 1.4× | 12.4 | 5.80 |
| `cifar10-cnn` | 604 | 218 | 115 | 1.9× | 77.3 | 26.2 |
| `cifar100` | 94.1 | 51.6 | 37.0 | 1.4× | 12.2 | 6.19 |
| `california-housing` | 0.63 | 0.69 | 0.54 | 1.3× | 0.36 | 0.73 |
| `shakespeare` | 621 | 236 | 211 | 1.1× | 52.8 | 16.4 |

Both backends reach the same result on every benchmark, as on one thread. On 8 threads, `"wasm"` trains the convolutional networks 4.9 and 5.2 times as fast as on one, `mnist-cnn` in 66.9 ms against PyTorch's 58.8 on one thread. It is 3.9 to 6.2 times slower than PyTorch on its 10 threads on the Dense and convolutional networks, and 13 times on `shakespeare`, whose attention and normalization run on the `"js"` kernels (phase 5); on `california-housing`, where PyTorch's threads cost more than they gain, it is faster.

### In WSL, the "wasm" backend's attention, and element-wise code on the threads, 2026-11-30

`2026-11-30-wsl-cpu-wasm-attention-8-threads.json` and `2026-11-30-wsl-cpu-wasm-attention.json`, from the commands of the two baselines above: attention in WebAssembly, and fused element-wise code shared among the threads (two steps of phase 5 of [the plan](#phases)). The machine was busier than for the baselines above: on one thread, `"js"`, whose code did not change, measured up to 27% slower than in them (`mnist` 14.0 ms per step against 11.0), so compare the backends within a file rather than across files. Milliseconds per training step on 8 threads.

| Benchmark | `"js"`, 8 threads | `"wasm"`, before | `"wasm"`, after | Against `"js"` | PyTorch (10 threads) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 3.83 | 2.97 | 2.61 | 1.5× | 0.67 |
| `mnist-cnn` | 125 | 66.9 | 63.0 | 2.0× | 17.1 |
| `fashion-mnist` | 4.19 | 3.00 | 2.54 | 1.6× | 0.62 |
| `cifar10` | 54.2 | 35.9 | 22.0 | 2.5× | 5.80 |
| `cifar10-cnn` | 240 | 115 | 113 | 2.1× | 26.2 |
| `cifar100` | 53.6 | 37.0 | 23.8 | 2.3× | 6.19 |
| `california-housing` | 0.68 | 0.54 | 0.57 | 1.2× | 0.73 |
| `shakespeare` | 175 | 211 | 110 | 1.6× | 16.4 |

Both backends reach the same result on every benchmark. On one thread, `shakespeare` trains in 488 ms per step on `"wasm"` (618 before; 912 on `"js"`). The threads now share the optimizer's update and the other fused element-wise work, which `cifar10` and `cifar100` gain most from (their first layer's weights are 3072 by 512) and `"js"`'s `shakespeare` too (236 to 175 ms). On 8 threads, `"wasm"` is 3.7 to 4.3 times slower than PyTorch on 10 threads on the Dense and convolutional networks, and 6.7 times on `shakespeare`.

### In WSL, the "wasm" backend's normalization, 2026-12-01

`shakespeare` alone, from `--devices cpu --frameworks gradweaver --steps 30 --runs 3` with `--threads 1` and `--threads 8`: normalization (`variance`, `normalize`, `normalizeGrad`) in WebAssembly SIMD (step 3 of phase 5 of [the plan](#phases)), against the commit before, measured one after the other in one session. No other benchmark has a normalization layer, so no baseline file was made. The machine was busier than for the baselines above (`"wasm"` before this change: 896 ms per step on one thread, against 488 in `2026-11-30-wsl-cpu-wasm-attention.json`), so compare within the table. Milliseconds per training step.

| Threads | `"js"` | `"wasm"`, before | `"wasm"`, after |
| --- | ---: | ---: | ---: |
| 1 | 1,733 | 896 | 745 |
| 8 | 695 | 364 | 331 |

Every run reaches the same accuracy (26.3%). `"js"` did not change; its two runs differed by 0.2% on one thread and 6% on eight.

### On Windows, the "wasm" backend's pooling and reductions, 2026-12-01

The benchmarks whose datasets are downloaded on Windows (CIFAR-10 and CIFAR-100 are not), from `--devices cpu --frameworks gradweaver --steps 30 --runs 1` with `--threads 1` and `--threads 8`, Node 24.17: pooling and the reductions in WebAssembly SIMD (step 4 of phase 5 of [the plan](#phases)), against the commit before (`dc88a98`, its committed bundle), one after the other. No baseline file was made: the machine was busy, and `"js"`, whose code did not change, measured up to 83% slower in the second run on one thread (`fashion-mnist` 22.5 to 41.1 ms) and 2 to 12% slower on eight. Milliseconds per training step.

| Benchmark | `"js"`, 1 thread, before / after | `"wasm"`, 1 thread, before | after | `"js"`, 8 threads, before / after | `"wasm"`, 8 threads, before | after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 33.0 / 21.7 | 11.7 | 13.0 | 12.8 / 13.8 | 6.77 | 6.57 |
| `mnist-cnn` | 1,886 / 2,744 | 841 | 504 | 498 / 533 | 216 | 191 |
| `fashion-mnist` | 22.5 / 41.1 | 12.8 | 16.1 | 12.6 / 14.4 | 6.53 | 6.82 |
| `california-housing` | 1.50 / 2.49 | 1.29 | 1.77 | 2.19 / 2.38 | 1.18 | 1.24 |
| `shakespeare` | 1,772 / 1,873 | 766 | 851 | 681 / 697 | 293 | 313 |

Every run reaches the same result. `mnist-cnn`, the one with max pooling, is the change that stands out from the noise: its max pooling and its gradient took 133 ms of its 1,179 on one thread before, and 10 after (profiled kernel by kernel). Profiled the same way on 8 threads, `shakespeare`'s reductions (its bias gradients and the means of rows) take 10.3 ms of its step instead of 21.4.
