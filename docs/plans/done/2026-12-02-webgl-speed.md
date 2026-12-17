# Plan: WebGL speed

**Status:** implemented (2026-12-02), all five steps: the profiling tools, the packed kernel gradient, packed products, shorter chunks for split reductions, scratch textures shared among kernels, convolutions and kernel gradients in blocks of results a pixel, products in blocks, and products of transposes read as they are.
**Date:** 2026-12-02

## Goal

Close as much as WebGL allows of the gap to WebGPU on the same GPU. On a laptop's AMD Radeon Vega 10 in headless Edge, after [the WebGL backends](2026-12-01-webgl-backends.md#benchmarks), `"webgl2"` took 88.5 ms a training step of `mnist-cnn` where `"webgpu"` took 17.8, and 139 ms a step of `shakespeare` (the Transformer) where `"webgpu"` took 27.5. WebGL has no shared memory and no compute shaders, so it will not match WebGPU; what can change is how much memory each kernel reads for each product, and how many pixels a draw keeps busy.

## Measuring

Two tools, from the sources (`src/`), in Chromium or Edge, whose WebGL has timer queries (Firefox and WebKit have none):

- `tests/bench/browser/browser-profile.mjs <benchmark>` trains a benchmark and times each draw on the GPU: the step's time, the GPU's time over all draws, the CPU's time making them, and the GPU time per program (each kernel labels its programs: op, result shape, pass) and per op. `--kernels op=kernel` forces kernels, `--sequence` lists a step's draws in order, `--serial` waits for each draw.
- `tests/bench/browser/browser-kernels.mjs` times single kernels at `mnist-cnn`'s shapes, as `kernels.mjs` does for WebGPU in Node.

Two findings about measuring, each of which misled a first reading:

1. **Draws run side by side.** A draw that does not depend on the one before it starts before that one ends, and a timer query then counts part of one draw's time towards another. In a step of `mnist-cnn`, the second convolution's input gradient seemed to take 30 to 40 ms and its kernel gradient 9 to 13; alone they took 11 and 35. The sum is right; `--serial` (`gl.finish()` after each draw) gives each its share.
2. **Zeros are cheap.** The AMD GPU compresses textures, and a texture of zeros compresses well: the packed kernel gradient's second draw took 9 ms on variables of zeros and 23 ms on random values. `browser-kernels.mjs` fills its operands with random values.

## Where the time went

`mnist-cnn` on `"webgl2"`, `--serial`, 93 ms of GPU time a step (102.8 ms a step; 87.5 ms without `--serial`, of which the CPU made 75 draws in under 1 ms: the step is the GPU's):

| Op | GPU ms | Share |
| --- | ---: | ---: |
| `conv2dKernelGradient` (layer 2 direct 43.8, layer 1 split 10.1) | 53.9 | 58% |
| `conv2dBias` (layer 2 packed 9.3) | 11.6 | 12% |
| `conv2dTranspose` (layer 2 packed 9.3) | 10.1 | 11% |
| everything else (pooling gradients, products of the Dense layers, element-wise groups, reductions, copies) | 17.5 | 19% |

`shakespeare` on `"webgl2"`, `--serial`, 128.5 ms of GPU time a step (396 draws, 5 ms of CPU):

| Op | GPU ms | Share |
| --- | ---: | ---: |
| `matmul` (the weight gradients `[64, 64]` and `[64, 256]`: 4,096 and 16,384 results, each a sum over 4,096 positions) | 68.5 | 53% |
| `dense` (the layers' products with bias) | 23.0 | 18% |
| `reduceSum`, element-wise groups, `transpose` | 27.1 | 21% |
| attention's `softmax`, normalization, the rest | 9.9 | 8% |

So the products are what is left: the convolutions in one model, `matmul` and `dense` in the other. Each direct kernel draws a pixel per result and fetches two values per product, one value a texel.

## Steps

1. **The tools, and the packed kernel gradient** (implemented). Each program has a label (`device.program(source, inputs, label)`, in compile errors too). A `passesKernel()` may have several textures of its own (`scratch: [{ count, packed }, ...]`, named "scratch0", "scratch1": a draw cannot read the texture it writes), which the plan allocates as one buffer of parts (`scratchLayout: { parts }`). `conv2dKernelGradient` has a packed kernel (`shaders/kernel-gradient-packed.js`): a draw packs the result's gradient, four output channels a texel; a draw writes the vec4 partial sums of a chunk of the gradient's rows for a kernel element and four output channels, one fetch of the image and one of the gradient per four products; a draw adds up the chunks. Neighbouring pixels take neighbouring input channels, so that they read neighbouring words of the image and the same texel of the gradient: with the output channels first, each pixel read a word of its own cache line, and the draw took twice as long (23 against 10.5 ms). Chunks are as long as leaves the second draw about 131,072 pixels (524,288 took as long, with four times the memory).
2. **Products** (implemented): `matmul` and `dense` with four values per texel along the sum (`shaders/products-packed.js`): a draw packs `a`'s rows and `b`'s columns, each group of four after another, so that neighbouring pixels (neighbouring columns) read neighbouring texels of `b`; a draw sums the `dot()` of texel pairs, with `dense`'s bias and activation; where the results are too few to keep a GPU busy (the weight gradients), the sum is cut into chunks of at least 16 texel pairs, as many as leave about 131,072 pixels, and a third draw adds them up. The profile then showed `shakespeare`'s bias gradients (64 sums of 4,096 values, 20 a step) taking 9 ms: the split reduction's chunks of 1,024 left its first draw 256 pixels. A reduction's chunks are now about the square root of a result's elements (from 32 to 1,024), and that sum took a tenth of the time (1.94 → 0.19 ms alone). The packed kernels' own textures raised `shakespeare`'s peak memory from 92 to 224 MB, a texture each for the plan's life; kernels now share them (`device/scratch.js`, `allocateScratch()`), which brought it to 99 MB.
3. **Convolutions** (implemented): blocks of 16 results a pixel, whose partial sums go to four textures at once through draw buffers (`output` of a pass may be an array), so that a fetch serves several results. The kernel gradient, for images of 4 channels or more (`shaders/kernel-gradient-blocked.js`): the image packed too, four channels a texel, and a pixel per chunk, tap, 4 input channels and 4 output channels, 16 products from a fetch of each (the packed kernel: 4); the second layer's took 7.1 ms in all where the packed kernel took 12.8. The chunks aim at 32,768 pixels: at that layer, 32,768 (chunks of 63 rows) and 131,072 (15 rows) took 6.1 to 6.4 ms for the second draw, and 65,536 (31 rows) 12.7 to 13.5, run after run, for no reason found. `conv2d`, `conv2dBias` and `conv2dTranspose` (`shaders/conv-blocked.js`): the packed kernels' pack, then a pixel per 4 positions along a row and 4 output channels, whose 4 kernel texels make a `mat4` and whose 4 image texels each add a `vec4 * mat4` (64 products from 8 fetches; the packed kernel: 4 from 2), then a draw of the result from the four textures, with the bias and activation; at the second layer 6.8 ms where the packed kernel took 10.9, and the input gradient 6.7 where it took 11.3. With neighbouring pixels on neighbouring channels instead of positions, the second draw took 10 to 25% longer. The blocked kernels run where a device's draws write four textures (their `supports`), so a device of WebGL 1 without `WEBGL_draw_buffers` keeps the packed ones. Four textures drawn at once have to be of one size (WebGL 2 keeps WebGL 1's rule there, unlike OpenGL ES 3.0; a step failed with `INVALID_FRAMEBUFFER_OPERATION` where they were shared at different heights), so shared textures of one class are all as large as the largest of them needs.

4. **Products in blocks** (implemented): `matmul` and `dense` as the convolutions (`shaders/products-blocked.js`), where a draw writes four textures and the product has 4 rows and 4 columns or more: the packed products' pack, then a pixel per block of 4 rows x 4 columns (and per chunk of the sum, aiming at 32,768 pixels, where the blocks are few), whose 4 texels of `b` make a `mat4` and whose 4 texels of `a` each add a `vec4 * mat4`, into four textures, from which a last draw adds up the chunks and draws the result with `dense`'s bias and activation. 1.1 to 2.3 times as fast as the packed kernels at `shakespeare`'s and `mnist-cnn`'s shapes, all draws included (`[4096, 64] x [64, 256]` 2.8 against 3.9 ms; a weight's gradient `[64, 4096] x [4096, 64]` 1.3 against 1.9); with rows rather than columns first, some took longer and some shorter, 5% longer in all. `shakespeare` went from 64.9 to 56.8 ms a step on `"webgl2"` (`"webgpu"`: 26.4); its products now take 36 of its 64 ms of GPU time with `--serial` (43 packed), of which packing each operand on every use and the `transpose` ops before the weight gradients (6 ms) are a good part: a pack that read its operand transposed would need the compiler to give `matmul` the transpose, which it does not.

5. **Products of transposes** (implemented). The compiler already had the op for them: the rewrite rule `matmul-transposed` (`ops/rewrites.js`) puts `matmulTransposed` where a transpose feeds a `matmul` (a weight's gradient, attention's keys), on a backend with a general kernel for it, which WebGL lacked, so its steps transposed in a draw of its own and then packed. Now `matmulShader` reads a product's operands through the transposes' axes (`productOperands()` in `shaders/products.js`: an operand's shape as read and the steps in its input; element (p, m, k) of a is k steps of its last dimension past (p, m, 0), and b's likewise), and so does the packed products' pack, which the blocked products use: `matmulTransposed` has a direct kernel (the general one, in the dtypes `matmul` runs in; `LONG_SUMS` in `dtypes.js` lists it), a packed and a blocked one. The packed and blocked kernels of every op now say with `supports` that they do not run on bytes (packed kernels ran on bytes only if forced, which gave wrong values; `matmulTransposed` would have had no other kernel). On `"webgl2"`: `shakespeare` 56.8 → 46.4 ms a step (`"webgpu"`: 23.6), `mnist` 3.73 → 2.95, `fashion-mnist` 3.85 → 2.86, `mnist-cnn` 35.3 → 32.3; `"webgl"`'s `shakespeare` 179 → 161.

## Results

Step 1, at `mnist-cnn`'s shapes alone (`browser-kernels.mjs`, random values, GPU ms):

| Kernel gradient | Direct | Split | Packed |
| --- | ---: | ---: | ---: |
| layer 1 `[3, 3, 1, 32]` | 56.4 | 10.5 | 5.5 (pack 1.8, sums 3.2, chunks 0.5) |
| layer 2 `[3, 3, 32, 64]` | 37.5 | — | 12.8 (pack 0.9, sums 11.6, chunks 0.3) |

A training step of `mnist-cnn` on `"webgl2"` went from 87.5 to 55.4 ms (`browser-profile.mjs`; the GPU drew for 53.5 ms).

Step 2, alone (`browser-kernels.mjs`, GPU ms, the pack included):

| Product | Direct | Packed |
| --- | ---: | ---: |
| `[4096, 64] x [64, 256]` (a Dense layer of `shakespeare`) | 5.9 | 3.1 |
| `[4096, 256] x [256, 64]` | 4.9 | 3.2 |
| `[64, 4096] x [4096, 64]` (a weight's gradient, 32 chunks) | 4.1 | 1.4 |
| `[256, 4096] x [4096, 64]` (8 chunks) | 7.2 | 3.9 |
| `[64, 4, 64, 16] x [64, 4, 16, 64]` (attention's scores) | 2.8 | 1.4 |
| `[64, 4, 64, 64] x [64, 4, 64, 16]` | 2.3 | 1.8 |
| `[128, 3136] x [3136, 64]` (`mnist-cnn`'s Dense layer, 2 chunks) | 3.2 | 2.1 |
| `[3136, 128] x [128, 64]` | 2.8 | 2.0 |

`tests/bench/browser/browser.mjs` after step 2, the median of three passes (ms a step; peak memory of the training step):

| Benchmark | `"webgl2"` | `"webgl"` | `"webgpu"` |
| --- | ---: | ---: | ---: |
| `mnist` | 4.05 (3.5 MB) | 10.1 (11.8 MB) | 2.01 (1.6 MB) |
| `mnist-cnn` | 52.1 (90 MB) | 129 (320 MB) | 16.6 (71 MB) |
| `shakespeare` | 65.4 (99 MB) | 187 (400 MB) | 27.4 (105 MB) |

Before this plan: `mnist-cnn` 88.5 and 241 ms, `shakespeare` 139 and 340 ms (`"webgl2"`, `"webgl"`). So `"webgl2"` is now 2 to 3 times slower than `"webgpu"` on these models, where it was 1.4 to 5 times.

After step 3, every benchmark on every backend, one timed pass (`tests/bench/baselines/2026-12-02-browser-gpu.json`):

| Benchmark | `"webgl2"` | `"webgl"` | `"webgl"`, bytes | `"webgpu"` | `"wasm"` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mnist` | 3.55 | 11.7 | 12.5 | 2.81 | 12.9 |
| `mnist-cnn` | 35.4 | 80.6 | 416 | 16.2 | 644 |
| `fashion-mnist` | 3.65 | 12.1 | 13.3 | 2.17 | 11.9 |
| `california-housing` | 2.79 | 4.69 | 4.94 | 2.38 | 0.87 |
| `shakespeare` | 64.9 | 192 | 513 | 27.8 | 838 |

So `"webgl2"` is 1.2 to 2.3 times slower than `"webgpu"` on the same GPU, where it was 1.4 to 5 times: `mnist-cnn` 88.5 → 35.4 ms, `shakespeare` 139 → 64.9 ms. A step of `mnist-cnn` with `--serial` still spends 13 ms of GPU time on kernel gradients, 13 on the convolutions and 4.5 on the pooling gradients; `shakespeare`'s products are about half of its time. On bytes nothing packs, which leaves `"webgl"` without float rendering where it was.

## Decisions

Made on 2026-12-02, from the profiles:

1. **Products first, then the convolutions**: the products are most of the Transformer's time, and of what is left of `mnist-cnn`'s.
2. **A kernel may take about its inputs' size in memory of its own**: a packed copy of its operands and bounded partial sums, which `plan()` counts in `peakMemory`.
3. **The tools stay in `tests/bench/`**, beside `browser.mjs`, and read the sources, so that a kernel's change is measured without a build.
4. **Kernels share their scratch textures**, as the device decides (`allocateScratch()`): a texture each for the plan's life made the packed kernels cost more memory than decision 2 allows. Nothing promised a kernel that its scratch memory keeps its contents from one run to the next, so the backend interface version stays; the declarations now say it holds what a kernel writes in a run, for that run.
