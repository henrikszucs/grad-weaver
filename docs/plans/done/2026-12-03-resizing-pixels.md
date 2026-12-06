# Plan: Resizing in fromPixels()

**Status:** implemented (2026-12-03), both steps. Open: the questions below.
**Date:** 2026-12-03

## Goal

`Tensor.fromPixels()` makes a tensor of an image's size; a model takes one size, and a camera's frames rarely have it. Until now a canvas's `drawImage()` scaled first, through the host's canvas or the browser's resampling. This is the first open question of [the plan of tensors on a resource](2026-12-03-tensors-on-resources.md): resizing while converting, on the GPU where the tensor is made there.

```js
// A 640 x 480 camera frame as the [1, 224, 224, 3] a model takes: its middle 480 x 480, scaled.
const frame = await gw.data.Tensor.fromPixels([video], { resource, "size": [224, 224], "fit": "cover" });
```

## Design

- **`size: [height, width]`** (decision 1), in the order of the tensor's shape: the tensor is `[height, width, channels]`, or `[n, height, width, channels]`. Without it, the image's own size, as now.
- **`fit`** (decision 2), as CSS's `object-fit`: `"fill"` (the default) stretches the image to the size; `"cover"` scales it to cover the size, the middle kept and the rest of the longer side cut off; `"contain"` scales it to fit inside, in the middle, and the rest of the tensor is 0 (every channel, alpha too).
- **Bilinear, with half-pixel centres** (decision 3), as PyTorch's `interpolate(align_corners=False)`, TensorFlow 2's `resize` and OpenCV: target pixel (x, y) samples the source at `(x0 + (x + 0.5) * sx - 0.5, y0 + (y + 0.5) * sy - 0.5)`, in source pixels whose centres are whole numbers, where `sx`, `sy` are source pixels per target pixel and `(x0, y0)` the corner of the source region (`cover`'s crop, `contain`'s negative margin); the four nearest pixels are weighted by distance, the edges clamped. Each channel is interpolated on its own, alpha too (not premultiplied). The shader reads the four pixels (`texelFetch`, `textureLoad`) and weighs them itself, with the formula of the host, so that the GPU and the host agree within float32: a GPU's own linear filtering keeps only a few bits of the weights. At the image's own size and `"fill"`, every weight is 0 and each value the pixel's own, so the result is what it is without `size`.
- **Integer dtypes take the nearest integer** (half up) of a value, resized or not: interpolated values are not whole, and a float texture's values need not be (until now they were truncated, as a cast does).
- **`toPixels()` does not resize** (decision 4): it keeps requiring the target's size.
- Where it is computed: the geometry (`resizing()`, the size, scales and offsets) once, in `core/tensor/resize.js`, for the host (`pixels.js`, on the RGBA bytes) and the shaders, which take its numbers as literals.

## Steps

1. **The host, WebGL and WebGPU**: `size` and `fit`, their checks and errors, `resize.js`, the host's bilinear sampling, the WebGL and WebGPU shaders (WebGPU came into this step: without it, a `size` there would have made a tensor of the wrong shape); the declarations and docs. Tests: in Node, on an `ImageData`, against values worked out by hand (a 2 by 2 image made 4 by 4; halving as the mean of each 2 by 2 block; `cover` and `contain` of a wide image), and that the image's own size gives what no `size` gives, for every `fit`; the GPU's tensors against the host's within float32 (integers within one, where the two round a value near a half differently), larger and smaller, every `fit`, from an ImageData, a canvas (WebGL), an 8-bit texture and a float one (against `sampleImage()` itself). Done: in Node on WebGPU, in Edge on the GPU and SwiftShader (WebGL's three configurations and WebGPU), Firefox and WebKit (WebGL); a sampling shifted by 0.01 of a pixel fails the WebGPU case.
2. **The example**: the live filter's page makes every frame 320 by 240 as it goes in (`"fit": "cover"`), so that one network serves the animation and the camera, and `main.mjs` shows a frame resized; the plan done. Done: checked in Node and in Edge, Firefox and WebKit.

## Decisions

Made on 2026-12-03, before the work:

1. **`size: [height, width]`**, in the order of the shape, rather than `width` and `height` options.
2. **`fit` as CSS's `object-fit`**: `"fill"`, `"cover"` and `"contain"`, rather than stretching only, or a crop rectangle too.
3. **Bilinear, computed** with half-pixel centres, rather than also nearest or area averaging; in the shader, rather than the GPU's filtering.
4. **`fromPixels()` only**; `toPixels()` does not resize.

## Open questions

1. Nearest (masks, labels): done in [2026-12-03-nearest-pixels.md](2026-12-03-nearest-pixels.md). Area averaging (shrinking much without aliasing): done in [2026-12-03-area-pixels.md](2026-12-03-area-pixels.md).
2. A crop rectangle of the source (a region of interest).
3. Resizing in `toPixels()`.

## Note of 2026-12-03 (the review's fixes)

`"contain"` no longer tells what is outside the image from the sampled coordinate in floats (`px < -0.5`): where a target pixel's centre is on the image's edge (28 pixels made 9 wide in the middle of 12), float64 on the host and float32 on a GPU rounded to different sides, one giving 0 and the other the edge's pixel. `resizing()` now gives the columns and rows whose centres are inside (`inside`, from `insideRange()`: whole numbers, the later side on an edge, as nearest takes it), which the host and the shaders of both GPUs compare a pixel's column and row with, for every interpolation. See [docs/plans/done/2026-12-03-review-fixes.md](2026-12-03-review-fixes.md), step 6.
