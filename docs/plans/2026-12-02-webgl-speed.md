# Plan: WebGL speed

**Status:** step 1 implemented (2026-12-02): the profiling tools and the packed kernel gradient. Steps 2 and 3 open.
**Date:** 2026-12-02

## Goal

Close as much as WebGL allows of the gap to WebGPU on the same GPU. On a laptop's AMD Radeon Vega 10 in headless Edge, after [the WebGL backends](done/2026-12-01-webgl-backends.md#benchmarks), `"webgl2"` took 88.5 ms a training step of `mnist-cnn` where `"webgpu"` took 17.8, and 139 ms a step of `shakespeare` (the Transformer) where `"webgpu"` took 27.5. WebGL has no shared memory and no compute shaders, so it will not match WebGPU; what can change is how much memory each kernel reads for each product, and how many pixels a draw keeps busy.

## Measuring

Two tools, from the sources (`src/`), in Chromium or Edge, whose WebGL has timer queries (Firefox and WebKit have none):

- `tests/bench/browser-profile.mjs <benchmark>` trains a benchmark and times each draw on the GPU: the step's time, the GPU's time over all draws, the CPU's time making them, and the GPU time per program (each kernel labels its programs: op, result shape, pass) and per op. `--kernels op=kernel` forces kernels, `--sequence` lists a step's draws in order, `--serial` waits for each draw.
- `tests/bench/browser-kernels.mjs` times single kernels at `mnist-cnn`'s shapes, as `kernels.mjs` does for WebGPU in Node.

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
2. **Products**: `matmul` and `dense` with four values per texel along the sum, as the convolutions have it, and split into chunks where few results sum long rows (the weight gradients), as the kernel gradient is.
3. **Convolutions**: four results per pixel, through draw buffers (each result a texture of its own, which the draw writes at once), so that a fetch of the image serves four output channels.

## Results

Step 1, at `mnist-cnn`'s shapes alone (`browser-kernels.mjs`, random values, GPU ms):

| Kernel gradient | Direct | Split | Packed |
| --- | ---: | ---: | ---: |
| layer 1 `[3, 3, 1, 32]` | 56.4 | 10.5 | 5.5 (pack 1.8, sums 3.2, chunks 0.5) |
| layer 2 `[3, 3, 32, 64]` | 37.5 | — | 12.8 (pack 0.9, sums 11.6, chunks 0.3) |

A training step of `mnist-cnn` on `"webgl2"` went from 87.5 to 55.4 ms (`browser-profile.mjs`; the GPU drew for 53.5 ms).

## Decisions

Made on 2026-12-02, from the profiles:

1. **Products first, then the convolutions**: the products are most of the Transformer's time, and of what is left of `mnist-cnn`'s.
2. **A kernel may take about its inputs' size in memory of its own**: a packed copy of its operands and bounded partial sums, which `plan()` counts in `peakMemory`.
3. **The tools stay in `tests/bench/`**, beside `browser.mjs`, and read the sources, so that a kernel's change is measured without a build.
