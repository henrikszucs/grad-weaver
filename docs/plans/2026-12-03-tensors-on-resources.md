# Plan: Tensors on a resource: pixels, textures and buffers in and out

**Status:** in progress: steps 1 to 4 done.
**Date:** 2026-12-03

## Goal

A tensor can live on a GPU resource, not only in host memory, so that values the GPU makes or has stay there: a video frame becomes a model's input without a trip through JavaScript, an output is drawn into the application's texture or canvas without being read back, one model's output is another's input, and a dataset whose samples are on the GPU trains without host copies. This is the open question of [the plan of an application's own device](done/2026-12-02-applications-own-devices.md) (its decision 3): the resource already computes in the application's WebGL context or `GPUDevice`; now its tensors meet the application's textures and buffers.

```js
const resource = await gw.backend.addResource({ "backend": "webgl2", "device": gl });
const frame = await gw.data.Tensor.fromPixels([video], { resource });   // [1, h, w, 3] on the GPU
const mask = await model.predict(frame);                                // on the GPU too
await mask.toPixels({ "texture": maskTexture, "width": w, "height": h });   // the application draws it
frame.dispose();
mask.dispose();

const copy = await tensor.to(resource);                 // a copy on the resource; "host" back
const values = await mask.data();                        // read back, as for any tensor
```

## What exists, and what it requires

- **A tensor lives in host memory** (`core/tensor.js`: "what is on a device is a compiled step's, not a tensor's"). A step's run writes its inputs to the device and reads its results back (`core/runtime/executable/device-run.js`); a dataset stacks samples on the host (`data/stack.js`); a model on several resources splits batches by rows on the host (`model/parallel.js`). Each reads a tensor's values synchronously (`tensor[VALUES]`).
- **A device's work takes turns** (`inTurn()`, device-run.js): a step's run holds the device until its last submit, so that no other work reads the step's buffers meanwhile, and its reads are resolved by its own submit. Work on a tensor on the device (a read, a copy, a conversion) takes a turn too.
- **WebGL can tell neither a texture's size nor its format**, and reads a texture of another context as an error; the application says what its texture is. A `GPUTexture` has `width`, `height`, `format` and `usage`; a `GPUBuffer` has `size` and `usage`.
- **Orientation**: an image uploaded to WebGL without `UNPACK_FLIP_Y_WEBGL` (the device's state) has its top row at row 0 of the texture, as WebGPU's `copyExternalImageToTexture` puts it; a WebGL framebuffer's row 0 is its bottom.

## Design

### A tensor's place

- **`tensor.resource`**: `"host"`, or the id of the GPU resource (`"webgpu"`, `"webgl2"`, `"webgl"`) whose memory holds the values, in the layout the device keeps the dtype in (its texels, its widened storage). A CPU resource's memory is the host's: a tensor "on" `"js"` or `"wasm"` is a host tensor. A `"remote"` resource holds none (a `TypeError` says so); its runs read back as now.
- **`await tensor.to(resource)`**: a new tensor on that resource (`"host"` for host memory), the original kept: an upload, a read back, or a copy on the device. A dtype the resource cannot hold (`float64` on a GPU, `canStore()`) is refused with a `TypeError`.
- **`data()` and `bytes()`** read back, in a turn of the device; `dispose()` frees the device memory, and a tensor collected without it frees it too (the finalizer, as for host tensors). `gw.memory()` counts the tensor in `tensors` and its bytes under the resource's id.
- **A removed or lost resource**: its tensors' `data()`, `to()` and the rest reject with `ResourceLostError`; `dispose()` stays safe.
- **The constructor stays synchronous and on the host**; everything that touches a device returns a Promise, as the API's conventions say.

### Models

- **`predict()`: outputs are where the inputs are.** When every input is on the model's primary resource, the step copies them on the device into its input buffers (no upload), and its outputs stay there: each is copied from the step's memory into a tensor of its own, or uploaded where the host computed it. Otherwise inputs on another resource are read back first, and the outputs come to the host, as now. Like PyTorch, no option: `await output.data()` reads back either way.
- **An input that host work of the step also reads** (an op the device has no kernel for on its dtype) is read back for it, in the step's turn.
- **Datasets**: when every sample's k-th tensor of a batch is on one GPU resource, the batch's tensor is stacked there, by copies on the device; else on the host, reading back what is on a device. `fit()` and `evaluate()` then take the batch as `predict()` takes inputs. On several resources, a batch on a GPU is read back and split on the host, as a host batch is (the shares go to different devices, and a step must not wait inside its turn for another). `cacheMemory` counts a sample's bytes wherever they are.

### Pixels

- **`await Tensor.fromPixels(source, { resource, channels, dtype })`**: one source gives `[height, width, channels]` (a dataset's sample), an array of sources of one size gives `[n, height, width, channels]` (a batch, as `predict()` takes). `resource` defaults to `"host"`, `channels` to 3 (the first of R, G, B, A), `dtype` to `"float32"`.
- **Values are the stored numbers** (decision 2): 0 to 255 for 8-bit formats (images, video, canvases, `rgba8unorm`), the values themselves for float formats; exact on every device, whatever the dtype. Dividing by 255 is the model's (an op in its first layer, fused on a GPU). Rows in the source's order, the top of an image first; alpha as stored, not premultiplied.
- **Sources**: `HTMLImageElement`, `HTMLVideoElement`, `HTMLCanvasElement`, `OffscreenCanvas`, `ImageBitmap`, `VideoFrame`, and `ImageData` or any `{ data, width, height }` of RGBA bytes (the one source in Node); on a WebGL resource, a texture of its context, as `{ texture, width, height, format }` (`format` in WebGPU's names, `"rgba8unorm"` by default, or `"rgba16float"`, `"rgba32float"`, `"r32float"`, ...); on a WebGPU resource, a `GPUTexture` of its device. On the host (or a CPU resource), an image source is drawn into a 2D canvas and its `getImageData()` read; on a GPU, it is uploaded (`texImage2D`, `copyExternalImageToTexture`) and converted by a draw or a compute shader, without the host.
- **`await tensor.toPixels(target)`**: a tensor `[height, width, c]` or `[1, height, width, c]`, `c` from 1 to 4: 1 is gray (`v, v, v`), 2 gray and alpha, 3 opaque color, 4 color and alpha; into an 8-bit format as `round(clamp(v, 0, 255))` (NaN as 0), a float format as the values. Targets: a WebGL resource's texture (`{ texture, width, height, format }`, one it can render into) or its canvas (its drawing buffer, the top row at the top); a WebGPU resource's `GPUTexture` (one it can render into, the canvas's current texture included); and, from any tensor, a 2D canvas (`putImageData()`) or an `ImageData` (`{ data, width, height }`), filled in place.

### Buffers (WebGPU)

- **`await Tensor.fromBuffer(gpuBuffer, shape, { resource, dtype, offset })`** and **`await tensor.toBuffer(gpuBuffer, { offset })`**: the raw values of a dtype the device holds natively (`float32`, `int32`, `uint32`; `bool` as 0 or 1 in a `u32`), copied on the device (`copyBufferToBuffer`; the buffer needs `COPY_SRC` or `COPY_DST`, offsets are multiples of 4). WebGL 2's buffers (pixel pack and unpack buffers) are left open.

### The device interface

Kernels see none of this: the interface version stays. A device with memory of its own gains offsets in `copy(from, to, bytes, fromOffset, toOffset)` (bytes, multiples of the bytes of a value), for stacking and splitting by rows; the GPU devices gain `fromPixels()`, `toPixels()` and, on WebGPU, `fromBuffer()` and `toBuffer()`, which the `Tensor` methods call in a turn of the device. A copy that WebGPU cannot make with `copyBufferToBuffer` (a `float16` stored in 2 bytes at an offset not a multiple of 4) is made on the host.

## Steps

1. **Tensors on a resource**: the tensor's place (`resource`, `to()`, reading back, freeing, `gw.memory()`, a removed resource); `predict()` with inputs on its resource and outputs there; the declarations, the README, the docs. Tests: in Node on WebGPU (`tests/webgpu-cases/tensors.js`) and in browsers on WebGL (`tests/webgl-cases/tensors.js`, the same cases): values round-trip in every dtype the device holds; `predict()` on device inputs gives what it gives on host inputs, with outputs on the resource; chained models; inputs on another resource; host work that reads an input; memory counted and freed; a removed resource. On the CPU backends in Node. Done: `core/tensor.js` became `core/tensor/` (`storage.js`, the host's; `device.js`, the device's), the turns of a device moved to `core/runtime/turns.js` and the resources to `backend/resources.js`, so that a tensor reaches a device without loading the backends; a step copies a fed tensor on its device into the input's buffer (`device.copy()`), and `run({ keep: true })` prepares a plan whose results stay on the device (`model/places.js` decides, before the step starts). The cases pass in Node on WebGPU and in Edge on the GPU and SwiftShader on all three WebGL configurations; without the read back of an input that host work reads, its case fails. On the way, the bundle trained to NaN on "js" in WebKit (the threads page of `tests/browser-engines.test.js`), though the sources did not: UglifyJS had inlined the 4 by 4 block of the "js" products into their loop, whose variables became `var`s reset first (`q = void 0`), and where such a name was also a top-level `let` of the bundle, WebKit's optimizing compiler (FTL) took the wrong one (`epilogue.bias[column]` with a wrong column: NaN). Without FTL or DFG (`JSC_useFTLJIT=false`) it trained right, with the variable renamed too; the change of `device-run.js` had only moved the mangled names. The build now inlines only functions without variables (`inline: 2`, same size), and `tests/dist.test.js` fails on such a reset (the bundle before had 32).
2. **Datasets of tensors on a resource**: copies with offsets on WebGL and WebGPU; stacking on the device, the cache, several resources, `fit()` and `evaluate()`. Tests: training on samples on the resource gives what training on host samples gives (within float32 on a GPU); a mixed batch; two resources. Done (`tests/webgpu-cases/tensor-datasets.js`, run on WebGL too): `device.copy()` takes offsets (WebGPU: `copyBufferToBuffer`'s; WebGL: `device/copies.js`, a draw over the target's rows that hold the range, the bounds as uniforms); `stackAll()` is asynchronous and stacks on the device where every sample's tensor is on one and follows the one before without a gap (`device.byteLength()` of the batch is the samples'), else on the host; the runner places each batch before its step (`placeBatch()`), so it is not uploaded where it is on the GPU of a model on one resource. Training on samples on the resource gives the same losses as on host samples, bit for bit (the same device computes either way), on one resource and on a GPU with the CPU; no batch of inputs is uploaded then (the case counts the writes); a batch of samples on two resources or partly on the host is stacked on the host; the cache loads each sample once. In Node on WebGPU, in Edge on the GPU and SwiftShader on the three WebGL configurations; with batches always read back, or never stacked on the device, the cases fail.
3. **Pixels on WebGL and on the host**: `fromPixels()` and `toPixels()` with every source and target above. Tests in browsers (Edge on the GPU and SwiftShader, Firefox, WebKit): an `ImageData`, a canvas, an `ImageBitmap`, a video (a canvas's `captureStream()` or a data URL), the application's texture of `rgba8unorm` and of `rgba32float`, as the host path gives them; `toPixels()` into a texture read back with `readPixels()`, into the canvas, into an `ImageData`; in Node the `ImageData` path. Done: `core/tensor/pixels.js` (sources and targets told apart by what they have; the host's way through a 2D canvas, a page's canvas where there is no `OffscreenCanvas`, as in WebKit on Windows); the WebGL device's `pixels` (`device/pixels.js`, the shaders in `glsl/pixels.js`, which start with `glsl/heads.js` as the copies' now do, moved out of the dialect to `glsl/copies.js`); `draws.js` draws into the canvas. The cases (`tests/webgl-cases/pixels.js`) pass on the three configurations in Edge on the GPU and SwiftShader, Firefox and WebKit: the GPU's tensors equal the host's for every source and channel count, the application's textures (8-bit and `rgba32float`) give their stored numbers and keep their filtering and edges, and a tensor draws into a texture (8-bit and `rgba32float`) and the canvas as the host draws into an `ImageData`. The video and the `VideoFrame` run in Edge and Firefox; WebKit on Windows has neither a `VideoFrame` nor a video from `captureStream()`. The browser runners now report an error's message with its stack (WebKit's stack holds none).
4. **Pixels and buffers on WebGPU**: `GPUTexture` and external images in, `GPUTexture` out (a render pass, so that the canvas's `bgra8unorm` works), `GPUBuffer` in and out. Tests in Node (textures and buffers) and in Edge (external images, the canvas). Done: the WebGPU device's `pixels` (`device/pixels.js`, `shaders/pixels.js`; its reads moved to `device/reads.js` to make room), and `core/tensor/exchange.js`, where the four exchanges now live for both GPUs (the Tensor class passes how it makes tensors, so that the module does not import it). The cases (`tests/webgpu-cases/pixels.js`, on a resource of the application's GPUDevice) pass in Node and in Edge on the GPU and SwiftShader: an ImageData and rgba8unorm, bgra8unorm, r8unorm and rgba32float GPUTextures give the host's tensor in five dtypes, a batch of three included (with the images' offsets broken, that case fails); a tensor draws into rgba8unorm, bgra8unorm and rgba32float textures as the host into an ImageData; float32, int32, uint32 and bool go from and to a GPUBuffer at offsets; in Edge, a canvas, an ImageBitmap and a VideoFrame too, and a canvas's current texture as a target.
5. **An example**: `examples/video/`: a webcam (or a video file) through a small model, drawn on a canvas, without reading back; the READMEs and CI.

## Decisions

Made on 2026-12-03, before the work:

1. **A tensor may live on a resource**, rather than only `predict()` taking textures and writing into them: models chain, outputs stay on the GPU between calls, as in TensorFlow.js, ONNX Runtime Web and PyTorch.
2. **Pixels are their stored numbers** (0 to 255 for 8-bit formats, float formats as they are), rather than floats in 0 to 1: exact on every device, and the same rule in both directions.
3. **Datasets too**: a loader may return tensors on a resource, and batches are stacked there.

## Open questions

1. Resizing while converting (`fromPixels(video, { size: [224, 224] })`); until then a canvas's `drawImage()` scales.
2. WebGL 2's pixel buffers as `fromBuffer()` and `toBuffer()` there.
3. A step that reads its inputs from the tensor's memory rather than a copy of it.
