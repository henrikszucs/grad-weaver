# Plan: WebAssembly backend ("wasm")

**Status:** phases 1 to 4 of 6 implemented, and two steps of phase 5 (2026-11-30): the backend, its memory and its variables, the assembler, the matrix products, convolutions and attention in WebAssembly SIMD, on one thread or several, and generated element-wise code shared among the threads. Networks train about twice as fast as on `"js"` on one thread, and 1.2 to 2.5 times as fast on eight; normalization, pooling and the reductions still run on the `"js"` kernels. `"auto"` picks it where there is no GPU. See [Phases](#phases).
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
- **SIMD with double sums:** blocks of 4 rows by 8 columns of `f64x2` sums, products added in the reference's order. Summing in float32 (`f32x4`) would do twice the work per instruction but would not give the reference's results, so it is not offered; a precision policy could allow it later (see [Precision optimization](core-architecture.md#precision-optimization)).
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
- **Waiting:** the calling thread sleeps in `Atomics.wait` until the workers are done, which keeps steps synchronous. Node.js, Deno, Bun and browser workers allow it; a browser page's main thread does not, so there it spins while the workers compute, which keeps that core busy for the step as computing on it would. (A later option: a device that queues kernels and hands the queue to the pool at `submit()`, so that steps return Promises as on a GPU and the page's thread is free meanwhile.)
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

`"webgpu"` is out of reach of these measurements (WSL has no WebGPU adapter); its next steps are measured on a machine with one, with `tests/bench/kernels.mjs`.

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
5. **The next bottlenecks:** pooling, normalization, attention and reductions in WebAssembly (they have threads on `"js"` already), and the optimizer's update (generated code over ranges of elements).
   Measured first (a profile of every kernel and of the generated code, on `"wasm"`): on 8 threads, half of `shakespeare`'s step was generated element-wise code, which ran on one thread (its GELU and GELU's gradient: 96 of 211 ms), and on one thread, attention and its gradient were 243 of 617 ms, all on the `"js"` kernels. `cifar10-cnn` is still mostly its convolutions; max pooling and its gradient come next. So the steps, by what they save: element-wise code on the threads, attention, normalization, pooling and the reductions.
   As built (steps 1 and 2 of 4, 2026-11-30):
   - **Element-wise code on the threads** (`backend/js/emit.js`): the emitted function computes a range of elements, and on a device with a pool a fused group is a job of kind `elementwise`, whose elements the threads share in grains of 256; each worker gets the function's source once (`pool.share()`, which now gives a key once) and compiles it itself, and broadcast index maps go on shared memory once. It stays JavaScript: `Math.exp` and `Math.tanh` are the engine's, as the reference's, and WebAssembly has neither. Each element is computed on its own, so any split gives the same results. It serves `"js"` too, but there the pool would copy every input that is not on shared memory for every job (its variables and the batches it is fed), which costs what the few operations of an element do: a group goes to the threads only where every such input is a single value. Measured on `"js"` on 8 threads before that rule: `cifar10` 34% slower (the optimizer's update copying its weights), after it as before.
   - **Attention** (`kernels/attention.js`, `attention-heads.js`): a head of a sample at a time, as the `"js"` kernels, whose arithmetic it does step by step: the head's products in WebAssembly, with the products' functions (its scores, the weights times the values, and the gradient's five products, all of whose terms the `"js"` loops add in the order of a product's), and softmax and the scores' gradient in JavaScript, with `Math.exp`. Each thread gets scratch memory of its own (the plan allocates a part per thread; the pool now tells a job's `run()` its thread's index), for the head's key and value as columns and its scores, weights and gradients in the dtype. The JavaScript loops work on float64 arrays that one native copy fills from the memory and gives back: loops that read the memory's float32 and float64 arrays directly ran at half the speed once both dtypes had run in a process. Bit for bit the `"js"` kernels' (`tests/wasm-attention.test.js`: 144 forms, self- and cross-attention, keys and values of other sizes, masks of every shape that broadcasts, causal or not, both dtypes, on 1 and 3 threads; a causal mask that let a step see one position more fails them all). At `shakespeare`'s shapes, on one thread: attention 42.5 to 18.9 ms, attention and its gradient 138 to 49 ms.
   - **A worker's view of the memory:** a worker's JavaScript reads the memory through its own `memory.buffer`, which can lag behind a growth on another thread (V8 tells a worker between tasks); once, in a busy full test run, a worker failed in an attention job, which reruns did not reproduce. A job now carries the memory's size, and a view that is too short is refreshed with `grow(0)`, or fails saying so. A worker's failure now reaches the calling thread's error with the worker's message (written into the control block), which until then said only that a thread had failed.
   - **Speed** (`npm run bench:compare`, ms per step): on 8 threads (baseline `2026-11-30-wsl-cpu-wasm-attention-8-threads.json`, after phase 4 in brackets, `"js"` on 8 threads after the slash): `shakespeare` 110 (211) / 175, `cifar10` 22.0 (35.9) / 54.2, `cifar100` 23.8 (37.0) / 53.6, `mnist` 2.61 (2.97) / 3.83, `fashion-mnist` 2.54 (3.00) / 4.19, `mnist-cnn` 63.0 (66.9) / 125, `cifar10-cnn` 113 (115) / 240, `california-housing` 0.57 (0.54) / 0.68. On one thread (`2026-11-30-wsl-cpu-wasm-attention.json`): `shakespeare` 488 (618 after phase 3), the others as before. Each with the same accuracy as `"js"`. On 8 threads, still 3.7 to 4.3 times slower than PyTorch on 10 threads on the Dense and convolutional networks, 6.7 times on `shakespeare`.
   - **Next:** normalization (`normalize`, `normalizeGrad`, `variance`), then max pooling (`reduceMax`, `reduceMaxGrad`) and the reductions, in WebAssembly: they have arbitrary axes and broadcasts in `"js"` (`groups.js`), and need the common layouts first (a layer's last axis, a batch's channels, pooling windows).
6. **Optional:** steps that return Promises, so that a page's main thread can use threads.

Each phase ends with `npm run bench:compare` on the CPU, its results added to `tests/bench/README.md`.

## Testing

- **Bit for bit, as `"js"`:** each kernel against the interpreter, in float32 and float64, on shapes with full blocks, leftover rows and columns, empty dimensions, strides and both paddings, with NaN, infinities and -0, and an infinity at a tap that the border skips. Models train exactly as the interpreter (the tests of `tests/compiler.test.js` that use the `"js"` backend run on `"wasm"` too).
- **Threads:** the same tests with 1, 2 and an odd number of threads, and a test that the results do not depend on the number.
- **Browsers:** a page for `tests/browser.test.js` that runs the cases in Chromium, with and without cross-origin isolation (one thread without it).
- **Speed:** `"wasm"` in `npm run bench` and `npm run bench:compare`, and a CPU counterpart of `tests/bench/kernels.mjs` that times single kernels (the experiments' scripts are its start).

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

## Open questions

1. ~~Writing the modules~~: decided on 2026-11-30, see [Decisions](#decisions).
2. Whether the work that `"webgpu"` places on the host should use `"wasm"` kernels.
3. Whether steps that return Promises (phase 6) are worth it, or whether applications should run GradWeaver in a worker.
