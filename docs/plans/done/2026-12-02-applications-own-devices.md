# Plan: An application's own GPU device

**Status:** implemented (2026-12-02), both steps. Its open question, tensors from and to the application's textures and buffers, is answered by [the plan of tensors on a resource](2026-12-03-tensors-on-resources.md) (2026-12-03).
**Date:** 2026-12-02

## Goal

A resource can compute in a GPU device that the application already has, rather than open one of its own: a WebGL context (or the canvas it is on) for `"webgl2"` and `"webgl"`, a `GPUDevice` for `"webgpu"`. This was the second open question of [the WebGL plan](2026-12-01-webgl-backends.md#open-questions): "whether a `WebGlDevice` should take an existing context from the application (a canvas it draws on), as WebGPU's `device` option is meant to".

```js
const canvas = document.querySelector("canvas");
const gl = canvas.getContext("webgl2");                  // the application draws with it
const resource = await gw.backend.addResource({ "backend": "webgl2", "device": gl });   // or "device": canvas
// ... the model trains and predicts in the application's context ...
renderer.resetState();                                   // three.js: its state again, before it draws
await gw.backend.removeResource(resource);               // the context stays open

const gpuDevice = await adapter.requestDevice();         // the application's WebGPU device
await gw.backend.addResource({ "backend": "webgpu", "device": gpuDevice });
```

What it gives: one context fewer (browsers keep only a few, about 16, and lose the oldest), the context the application asked for (its attributes, `xrCompatible`, its handling of context loss), and the ground for the next step, which this one leaves out: tensors from and to the application's textures and buffers (a video frame as an input, an output drawn without reading it back), which needs public API of its own.

## What the APIs require

- **WebGL state is the context's, not a program's.** The device's draws rely on state it never sets in a context of its own, where WebGL's defaults hold: no blending, depth or stencil test, scissor test, face culling or rasterizer discard; every color channel written; no vertex attribute that points into a short buffer (the draws read none on WebGL 2, and attribute 0 on WebGL 1); no buffer bound for pixel transfers (`PIXEL_UNPACK_BUFFER`, `PIXEL_PACK_BUFFER`, where a typed array then means an offset); the pixel store's defaults (no `UNPACK_FLIP_Y_WEBGL` or `UNPACK_PREMULTIPLY_ALPHA_WEBGL`, which apply to typed arrays too; no row length or skips; a pack alignment of 4). An application changes all of these, and is not told when the library runs. The device itself changes the framebuffer, program, texture units, viewport and pixel store, and on WebGL 1 attribute 0 and the array buffer.
- **A context made by someone else is not the library's to close.** `removeResource()` must not lose it (`WEBGL_lose_context`), and the library must not call `preventDefault()` on its `webglcontextlost` event, which tells the browser that the application restores the context.
- **WebGPU has no global state**, but a device's error scopes are shared: a scope catches every error of the device made while it is open, whoever made it. The device keeps its scopes open from its first call until `submit()`, across awaits, and listens to `uncapturederror`. On an application's device the library would then report the application's errors as its own, and hide them from the application.
- **A `GPUDevice` has the limits it was made with.** The library asks for the adapter's limits for its own devices; an application's device may have WebGPU's defaults (8 storage buffers per shader stage rather than the adapter's 16 here, 128 MB bound at once). The device reads its limits from the `GPUDevice` already, and fused groups are split to fit `maxStorageBuffersPerShaderStage`. Measured: every case of `tests/webgpu-cases/` (56 in Node) passes with the library's own devices made with WebGPU's default limits, so none of the kernels needs more.

## Design

- **`device`** (`ResourceOptions`), an index or a name of a listed GPU so far, also takes the application's own device object: a `GPUDevice` for `"webgpu"`; a WebGL 2 context for `"webgl2"` and a WebGL 1 context for `"webgl"`, or a canvas (`HTMLCanvasElement`, `OffscreenCanvas`), whose context of that version the resource uses, or opens there with its usual attributes. Told apart by what they have (a `queue` and `createBuffer()`, `drawArrays()`, `getContext()`), not by `instanceof`, which fails across realms. A context of the other WebGL version, a canvas with a context of another kind, or an object of another backend rejects with a `TypeError` that says which backend takes it; with `"auto"`, an object rejects too (the object decides the backend: name it). The declarations describe the objects by what the library uses of them, as `ChannelSource` does, so that no DOM or WebGPU types are needed.
- **The resource does not own it**: `removeResource()` frees what the library made in it (textures, programs, framebuffers, its vertex array; buffers and staging buffers) and leaves the context or device open; losing it makes the resource lost, as for its own.
- **WebGL: the state is set on entry** (decision 2). A device on an application's context sets the state its work relies on before each draw (its own vertex array, the capabilities off, the color mask, no sampler object on the units it reads), each upload (`allocate()` and `write()`: no unpack buffer, the unpack store) and each read (no pack buffer, the pack store), in `device/state.js`. It leaves its own objects bound: the application sets its state again before it draws, as three.js's `renderer.resetState()` is for. Per draw rather than once per stretch of work: no stretch can be told apart reliably (an application may draw between two calls in the same task), and the calls are cheap where the browser keeps the state on its side (measured in step 1). On a context of its own the device sets the state once, as now. WebGL 2 draws with an empty vertex array of the device's own; WebGL 1 with a vertex array of its own where it has `OES_vertex_array_object` (nearly every WebGL 1), else it sets attribute 0 and disables the others before each draw.
- **WebGL's errors are the context's**: `getError()` in `submit()` also returns an error the application left pending. A correct application leaves none; the error then says that in an application's context it may be the application's. Taking the flags before the device's work (`getError()` until none) would hide the application's errors from it, and is a round trip to the GPU process each time.
- **WebGPU: scopes around each call** (on an application's device only). Each call that can report an error (making a buffer, a shader module or a bind group; writing a buffer; sending the recorded work) runs inside scopes it pushes and pops in the same synchronous code, so nothing the application does falls into them; the errors are collected for `submit()`. No `uncapturederror` listener on an application's device. On a device of its own, as now.
- **The name** (`listResources()`): a WebGL context's renderer; a `GPUDevice`'s `adapterInfo` named as `listDevices()` names an adapter, or "GPU" where the runtime gives none.

## Steps

1. WebGL: `device` takes a context or a canvas; `device/state.js`; not closing or preventing the loss of an application's context; the declarations, the README and the docs. Tests in the browser (`tests/webgl-cases/shared.js`): models train in an application's context as on the CPU, with the state an application leaves (blending, culling, a scissor box, depth and stencil tests, the color mask off, rasterizer discard, a program, a texture, a vertex array whose attributes point into a buffer of one byte, a sampler with linear filtering, pixel store flags, buffers bound for pixel transfers) set again before each call on the model and after each batch; a canvas without a context, and with one; the context still draws after the resource is removed; the errors. Done: the cases pass on `"webgl2"`, `"webgl"` and `"webgl"` on bytes, in Edge on the GPU and on SwiftShader, Firefox and WebKit; without `state.js`'s work in an application's context they fail on each (`INVALID_OPERATION` on `"webgl2"`, zeros on `"webgl"`). The overhead (`node tests/bench/browser/browser.mjs --backend webgl2,webgl2:shared`, Edge on the AMD Radeon Vega 10, ms a step): `mnist-cnn` 35.7 in the device's own context, 35.2 in an application's; `shakespeare` 47.5 and 47.4; `mnist` and `fashion-mnist`, whose steps are about 40 short draws, 1 to 5% slower (2.79 and 2.92, 2.93 and 2.96; one run of five 3.17 and 3.59).
2. WebGPU: `device` takes a `GPUDevice`; scopes around each call on it; not destroying it; its declarations and docs; the WebGL plan's open question. Tests (`tests/webgpu-cases/device.js`, in Node and in browsers): a model trains on an application's device with WebGPU's default limits as on the CPU, while the application makes errors in scopes of its own between the steps; the device still computes for the application after the resource is removed, and is not destroyed; errors the application makes between the resource's calls and its submit reach the application's `uncapturederror` listener and do not fail the resource's step, while the resource's own (a shader that is not WGSL) fail it; the errors of the option. Done: the cases pass in Node (on the AMD Radeon Vega 10, the adapter Dawn gives by default here) and in Edge on the GPU and on SwiftShader; with the scopes of a device of its own on an application's device, the application's invalid buffer fails the resource's step ("Buffer usages must not be 0").

## Decisions

Made on 2026-12-02, before the work:

1. **The `device` option takes the object**, rather than a backend option (`options: { context }`): "which GPU" becomes "this one", and listResources() still names the GPU.
2. **The state is set on entry and the application resets its own**, rather than the library saving the application's state and restoring it: no queries, the usual way (TensorFlow.js asks the same of an application that shares its context), and no rule about microtasks that see the library's state.
3. **The context only**: tensors from and to textures (inputs from a texture, a video or an `ImageBitmap`; outputs as a texture) are the next step, with their own API design.
4. **WebGPU too**, in the same option: a `GPUDevice` of the application.

## Open questions

1. Tensors from and to the application's textures and buffers (decision 3): done in [2026-12-03-tensors-on-resources.md](2026-12-03-tensors-on-resources.md).
