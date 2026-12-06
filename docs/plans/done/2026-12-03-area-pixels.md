# Plan: Area in fromPixels()

**Status:** implemented (2026-12-03). Open: the question below.
**Date:** 2026-12-03

## Goal

Bilinear reads the four pixels around a centre: shrinking much (a 1920 by 1080 frame to 224 by 224, a ratio near 8), it skips most pixels, and fine patterns alias. Area averaging reads every pixel a target pixel covers. This is the last half of the first open question of [the resizing plan](2026-12-03-resizing-pixels.md).

```js
const frame = await gw.data.Tensor.fromPixels([video], { resource, "size": [224, 224], "fit": "cover", "interpolation": "area" });
```

## Design

- **`interpolation: "area"`**, beside `"bilinear"` and `"nearest"`.
- **Coverage, both ways** (decision 1), as TensorFlow's `"area"`: target pixel `t` covers the source interval `[x0 + t * s, x0 + (t + 1) * s)` along each axis (`s` source pixels per target pixel, `x0` the corner of `fit`'s region), and takes the mean of the source pixels it covers, each weighted by how much of it it covers. Shrinking, that averages blocks of pixels; enlarging, most target pixels lie inside one source pixel and take it whole, and those across an edge mix the two.
- **"contain"** keeps the centre rule of the others: a target pixel whose centre is outside the image is 0; one across the image's edge averages the part inside.
- **Computed alike on the GPU and the host**, within float32: the shader loops over the covered pixels, at most `ceil(s) + 1` along each axis, a bound fixed per size, adding the weighted values in the order the host adds them; integer dtypes take the nearest integer, within one of the host's.
- `resizing()` gives `x0` and `y0` and the interpolation by name, which `sampleImage()` and the shaders read.

## Steps

1. The option, the host and both GPUs, the declarations and docs. Tests: in Node, values worked out by hand (4 pixels to 3: thirds; 2 to 3: a soft edge; 4 by 4 to 2 by 2: block means), the image's own size as without `size`, `"contain"`; the GPUs against the host for every `fit`, larger and smaller, from an ImageData, a canvas, an 8-bit and a float texture; in Node on WebGPU, in Edge, Firefox and WebKit. Done: `sampleArea()` and the shaders' `areaLines()`, the latter looping over at most `ceil(s) + 1` pixels an axis with a `break` past the square; a 40 by 24 image made 5 by 3 (64 or more pixels a value) in every `fit` beside the cases of the other interpolations. In Node on WebGPU and in Edge on the GPU and SwiftShader (WebGL's three configurations and WebGPU), Firefox and WebKit; with a bound one short, the WebGPU case fails.

## Decisions

Made on 2026-12-03, before the work:

1. **Coverage both ways**, rather than bilinear when enlarging (OpenCV's `INTER_AREA`).

## Open questions

1. A shrinking so large that the loop reads thousands of pixels a value (an image made a few pixels): a pyramid of halvings first.

## Note of 2026-12-03 (the review's fixes)

`"contain"` tells what is outside the image by the target pixel's column and row, in whole numbers, not by its centre in floats: see the note in [2026-12-03-resizing-pixels.md](2026-12-03-resizing-pixels.md).
