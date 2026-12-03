# Plan: WebGL 2 buffers in fromBuffer() and toBuffer()

**Status:** implemented (2026-12-03).
**Date:** 2026-12-03

## Goal

`Tensor.fromBuffer()` and `tensor.toBuffer()` copy a tensor's values from and to the application's `GPUBuffer` on WebGPU ([the plan of tensors on a resource](2026-12-03-tensors-on-resources.md), its second open question). An application on WebGL 2 keeps its data in `WebGLBuffer`s (vertex data, particle positions, the output of its own transform feedback); now a tensor on a `"webgl2"` resource in the application's context reads and writes them there too, without the host.

```js
const resource = await gw.backend.addResource({ "backend": "webgl2", "device": gl });
const positions = await gw.data.Tensor.fromBuffer(glBuffer, [1000, 3], { resource });   // float32 words
const moved = await model.predict(positions);
await moved.toBuffer(glBuffer);                                                           // drawn next frame
```

## Design

- **The same methods** (decision 1): `fromBuffer(buffer, shape, { resource, dtype, offset })` takes a `WebGLBuffer` of the resource's context where WebGPU takes a `GPUBuffer`; `toBuffer(buffer, { offset })` likewise. The values are 32-bit words, as `"webgl2"`'s textures hold them: float32, int32, uint32, and bool as 0 or 1, 4 bytes each; offsets are multiples of 4. On `"webgl2"` only: WebGL 1 has no pixel buffers and no transform feedback. A buffer of the resource's own context cannot be the application's, so this is for a resource in the application's context (`device: gl`).
- **Into the texture through the pixel unpack buffer**: `texSubImage2D` of `RED_INTEGER` and `UNSIGNED_INT` from the buffer at the offset, the full rows of the texture and then the last, partial one, as `uploadTexels()` does from the host.
- **Into the buffer by transform feedback** (decision 2): a vertex shader reads word `gl_VertexID` of the tensor's texture (`texelFetch`) and transform feedback writes it into the buffer from the offset (`bindBufferRange`), with the rasterizer off, 4 bytes a value on every WebGL 2 GPU. A pixel pack buffer would take a texture of words one value a texel only where the driver reads `RED_INTEGER`; otherwise RGBA, 16 bytes a value.
- **The context's rules**: a buffer that transform feedback writes may be bound to no other target meanwhile, so the copy unbinds the generic bindings (array, copy, pixel and uniform buffers; its own vertex array is bound) and the application binds its buffer again; a draw needs a complete framebuffer even with the rasterizer off, so it binds the canvas's. The size of the application's buffer comes from `getBufferParameter(BUFFER_SIZE)`.
- Both GPU devices have `bufferCopies` (`require()`, `from()`, `to()`), which `core/tensor/exchange.js` calls; WebGPU's is its `copy()` at offsets and the checks of a `GPUBuffer` that were in its `pixels`.

## Steps

1. All of it, with the declarations and docs. Tests (`tests/webgl-cases/pixels.js`, on `"webgl2"` in the application's context): float32 (NaN and -0 among them), int32, uint32 and bool from the buffer at offset 8 and into it at offset 24, 35 values across five rows of the texture, the buffer left bound as the application's vertex data and the rasterizer left off between the calls; the errors (an offset not a multiple of 4, more than the buffer holds, int8, a buffer of another context, a tensor on the host); `"webgl"` refuses. Done: in Edge on the GPU and SwiftShader, Firefox and WebKit; without unbinding the array buffer, transform feedback fails with `INVALID_OPERATION` and so does the case.

## Decisions

Made on 2026-12-03, before the work:

1. **The same methods as WebGPU**, rather than a descriptor (`{ buffer, size }`): WebGL tells a buffer's size when it is bound.
2. **Transform feedback** for `toBuffer()`, rather than a pixel pack buffer, which is compact only where a driver reads `RED_INTEGER`.
