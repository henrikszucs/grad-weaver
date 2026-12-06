# Plan: Nearest in fromPixels()

**Status:** implemented (2026-12-03). Open: the questions below.
**Date:** 2026-12-03

## Goal

`fromPixels()` resizes bilinearly ([the resizing plan](2026-12-03-resizing-pixels.md)), which mixes neighbouring pixels: right for photos, wrong for a mask or a map of labels, whose values must stay the ones it has. This is that plan's first open question, for its nearest half.

```js
// A mask of class numbers made 64 x 64 for a model: every value one of the mask's own.
const labels = await gw.data.Tensor.fromPixels([mask], { resource, "channels": 1, "size": [64, 64], "interpolation": "nearest" });
```

## Design

- **`interpolation: "bilinear" | "nearest"`** (decision 1), `"bilinear"` the default. With `size` and `fit` as they are; without `size`, the image's own pixels either way.
- **The pixel under the centre** (decision 2): target pixel `t` takes the source pixel that contains its centre, `floor(x0 + (t + 0.5) * s)` along each axis, in the geometry of the bilinear resize (half-pixel centres, `fit`'s crop or margin); a centre on the edge between two pixels takes the later one. This is PyTorch's `"nearest-exact"`, TensorFlow 2's `"nearest"` and OpenCV's `INTER_NEAREST_EXACT`; halving takes the same pixel of every 2 by 2 block. `"contain"` pads with 0 where the centre is outside the image.
- **Exact on the GPU and the host alike.** A centre falls on an edge exactly where the scale makes it (4 pixels to 3: the second centre at 2.0), and there float32 and float64 can round to different sides. So the index is whole-number arithmetic: with the scale `s = A / B` (`W / w` or `H / h`, the axis `fit` takes it from), it is `floor(((2t + 1 - w) * A + W * B) / (2B))`, in `i32` on WebGPU and GLSL ES 3.00; on GLSL ES 1.00 in floats, exact while the numbers stay below 2^24 (images of a few thousand pixels a side). The value is the source pixel's own, so the GPU's tensors equal the host's.
- `resizing()` (`core/tensor/resize.js`) gives the two axes' `[A, B]` beside the bilinear numbers; `sampleImage()` and the shaders take them.

## Steps

1. The option and its check, the host and both GPUs, the declarations and docs. Tests: in Node, values worked out by hand (a 2 by 2 image made 4 by 4 repeats each pixel; halving takes the later pixel of each pair; 4 pixels to 3, a centre on an edge; `cover` and `contain`), the image's own size as without `size`, an unknown `interpolation` refused; the GPUs' tensors equal to the host's, exactly, for every `fit`, larger and smaller, edges included, from an ImageData, a canvas, an 8-bit texture and a float texture; in Node on WebGPU, in Edge, Firefox and WebKit. Done: `resizing()` gives each axis's scale as `[A, B]` (`"cover"` and `"contain"` take both axes' from the side the fit chooses), `nearestIndex()` and the shaders' `pixelFloorDivide()` the index. The cases pass in Node on WebGPU, in Edge on the GPU and SwiftShader (WebGL's three configurations and WebGPU), Firefox and WebKit. Whole numbers matter: 14 pixels made 11, 23 or 31 wide put a centre on an edge where float32 rounds to the earlier pixel (11 and 31 without a fused multiply-add, 23 with one); the cases have them, and with `floor(x * s + b + 0.5)` in f32 the WebGPU case fails at 11 here.

## Decisions

Made on 2026-12-03, before the work:

1. **`interpolation`**, rather than `method`.
2. **The pixel under the centre**, rather than PyTorch's legacy `"nearest"` (`floor(t * s)`), or both.

## Open questions

1. Area averaging, for shrinking much without aliasing: done in [2026-12-03-area-pixels.md](2026-12-03-area-pixels.md).
2. PyTorch's legacy `"nearest"`, if a model trained with it needs its exact pixels.

## Note of 2026-12-03 (the review's fixes)

The limit of GLSL ES 1.00 ("exact while the numbers stay below 2^24") is gone: 3,179 pixels made 2,649 wide took a neighbouring pixel at column 2,646 in float32. The scales are now in lowest terms (3,000 made 2,000 is 3 to 2), and where a number of an axis's arithmetic could still pass 2^24, the `"webgl"` shader reads that axis's indices from a table that the host works out with `nearestIndex()` (an RGBA8 texture, `glsl/sampling.js`), so the pixel is the host's at any size. Splitting the quotient into smaller terms was not enough: with a target of up to 2^24 pixels a side the terms pass 2^24 however they are split. `"contain"`'s pixels outside the image are told as for the other interpolations (see the note in [2026-12-03-resizing-pixels.md](2026-12-03-resizing-pixels.md)). See [docs/plans/done/2026-12-03-review-fixes.md](2026-12-03-review-fixes.md), step 6.
