# Plan: GPU backends and remote resources

**Status:** Phase 0 done; Phase 1 met in Chromium, and in Firefox on Linux on Mesa's lavapipe, a software Vulkan driver (2026-12-08; Safari not tested, and headless Firefox gives no WebGPU adapter on Windows); Phase 1b done; Phase 2 works in Node on Windows with NVIDIA and AMD GPUs, and the `device` option chooses among them (on Linux it is tested on lavapipe only, since 2026-12-08: a GPU through Vulkan is open); Phase 4 is implemented, and tested between instances on one machine; Phase 3, narrowed on 2026-12-15 to two native backends, `"cuda"` and `"vulkan"`, each with a plan of its own ([decision 15](#decisions); ROCm, oneAPI, DirectX and Metal are not planned), is done for NVIDIA on Windows: `"vulkan"` on Windows and Linux (2026-12-15) and `"cuda"` on Windows (2026-12-16), which `"auto"` takes first there; `"cuda"` runs on Linux too, in WSL (2026-12-16: a native Linux is its plan's step 7, waiting for one), and other GPUs are its step 8. Each phase below has its own status.
**Date:** 2026-11-27

## Goal

Let GradWeaver train and run models on desktop GPUs (NVIDIA, AMD and others) when it runs outside the browser, in Node.js or Deno. The only user-facing change should be choosing a different `backend`:

```js
await gw.backend.addResource({ "id": "gpu0", "backend": "webgpu" });
```

## Constraints

- Browsers cannot reach CUDA or ROCm. Native GPU APIs exist only in a desktop runtime (Node.js, Deno), so every native backend must be optional and must never end up in the browser bundle.
- When this plan was written, no backend existed, not even `"js"`, so it also defines what the core must provide before any GPU backend can be added ([Phase 0](#phase-0-core-prerequisites)). That core now exists.
- The extension point already exists: `backend.addResource({id, backend})` registers a resource, and `model.create({resources})` binds a model to resources by id.

## Options considered

| Option | GPUs covered | Native code we write | Performance | Main risk |
|---|---|---|---|---|
| **A.** WebGPU in Node via Dawn (`webgpu` npm package); built into Deno | NVIDIA, AMD, Intel, Apple (via Vulkan, D3D12, Metal) | None | Good; no tensor cores through standard WebGPU | WGSL feature gaps |
| **B.** Node addon wrapping libtorch (PyTorch's C++ library) | NVIDIA (CUDA), AMD (ROCm builds) | Thin binding | Best (cuBLAS, cuDNN, MIOpen) | Multi-GB binaries; CUDA/ROCm version matrix |
| **C.** Node addon wrapping ggml (the tensor library behind llama.cpp) | NVIDIA, AMD, Vulkan, Metal, SYCL | Thin binding | Good | Built mainly for inference; verify backward-pass op coverage first |
| **D. (chosen)** Our own kernels, generated at run time (PTX for NVIDIA, HIP C++ for AMD), with no vendor math libraries; see [Phase 3](#phase-3-native-cuda--rocm-with-our-own-kernels) | NVIDIA, AMD | All kernels | Can be the best for our fused ops and dtypes; matching vendor matmul speed is hard | Largest effort; ROCm on Windows lags Linux |
| **E.** Remote resource: another GradWeaver instance owns the GPU and offers it over the network | Whatever the other instance supports | None (protocol only) | Good when whole graphs are sent; poor per op | Latency, serialization, securing an exposed endpoint |

Precedent: `@tensorflow/tfjs-node-gpu` took approach B with TensorFlow's C library. It was last published in January 2025, and keeping up with CUDA versions was a large part of its upkeep. Options B–D are a long-term maintenance commitment.

## Decision

Work in phases:

1. Build the kernel generator and one WebGPU backend, and use the backend in both the browser and the desktop (option A).
2. Add WebGL backends as the fallback for browsers without WebGPU: `"webgl2"` on WebGL 2, and `"webgl"` on WebGL 1 for devices without WebGL 2.
3. Add our own native CUDA/ROCm backend (option D) once profiling shows WebGPU is the bottleneck for target workloads, and the same for Intel GPUs through oneAPI ([below](#intel-gpus-oneapi)).
4. Add the remote resource (E) together with distributed training.

## Phase 0: Core prerequisites

These are needed before any GPU backend, and they are cheapest to do now, while nothing is implemented.

[2026-11-27-core-architecture.md](2026-11-27-core-architecture.md) designs this phase in detail (op and kernel registries, compiler, compatibility). Where the two plans differ, that one takes precedence.

### Tensors as device handles

`Tensor(Float32Array, shape)` implies the data lives in JavaScript memory. GPU data must stay on the device and be read back asynchronously. Proposed additions to the declarations (`src/types/data.d.ts`):

```ts
export class Tensor {
    constructor(data: Float32Array, shape: number[]);
    readonly shape: number[];
    data(): Promise<Float32Array>;   // async readback from whichever device holds it
    dispose(): void;                 // frees device memory immediately
}
```

### Memory management

JavaScript's garbage collector cannot see GPU memory, so device memory is freed explicitly. The design is in [2026-11-27-core-architecture.md](2026-11-27-core-architecture.md#memory-and-dispose): `dispose()` and `using` for tensors the user owns, `model.dispose()`, `removeResource`, and a `FinalizationRegistry` safety net. Backends pool their allocations.

### Backend module interface (internal)

Every backend is a module that implements the same internal interface: device creation, byte buffers (allocate, write, read, free), one work submission per step, and teardown. The interface is defined in [2026-11-27-core-architecture.md](2026-11-27-core-architecture.md#backend-interface).

### Kernel registry

Each backend registers kernels per op: matmul, convolution, element-wise operations, reductions and activations. Gradients are built from ops, so there are no separate backward kernels; a backend only adds one when it wants a faster backward op. If a kernel is missing, `model.create()` fails with a clear error when it compiles the graph, rather than partway through training.

### Whole-graph execution

`.connect()` builds the full layer graph before `model.create()` runs. Compile that graph per backend, merging element-wise operations and submitting one batch of GPU work per training step. That way the JavaScript-to-native and JavaScript-to-GPU overhead is paid once per step instead of once per operation.

### Resource options and lifecycle

Extend `ResourceOptions` and add a way to remove a resource:

```ts
export interface ResourceOptions {
    id?: string;
    backend: string;                    // "auto" | "js" | "wasm" | "webgpu" | "webgl2" | "webgl" | "cuda" | "rocm" | "directx" | "vulkan" | "metal" | "remote"
    device?: number | string | object;  // GPU index or adapter name, or the application's own device (done/2026-12-02-applications-own-devices.md)
    options?: Record<string, unknown>;  // backend-specific settings
}
export function removeResource(id: string): Promise<void>;
```

A resource does not choose a precision. It reports which dtypes it supports, and the model's `compile.precision` and precision plan decide (see [2026-11-27-core-architecture.md](2026-11-27-core-architecture.md#data-types)).

`removeResource` is required. The `webgpu` package keeps the Node process alive for as long as a reference to its GPU object exists (see the "Lifetime" note in its README), so the library needs explicit teardown.

### Loading backends lazily

`addResource` maps each backend name to an `await import(...)`, so a backend's code loads only when someone requests it. Native backends ship as separate npm packages.

- Give the browser and Node separate entry points using conditions in the `package.json` `exports` field. Browser bundlers then never see `import("webgpu")` or the native packages.
- In `src/build.js`, pass `external` to `rollup()` for `webgpu` and `@gradweaver/backend-*`, so they stay runtime imports instead of being bundled.
- The built-in backends (`"js"`, `"wasm"`, `"webgpu"`, `"webgl2"`, `"webgl"`, `"remote"`) are part of the single-file bundle. Only their set-up is lazy, so the build keeps producing one file per module format.

### Conformance tests

One operation-level test suite, using `node:test`, runs against every available backend and compares results with the `"js"` backend. Tolerances depend on the data type, since float16 is less precise than float32 and GPUs sum numbers in a different order.

**Phase 0 is done when:** the `"js"` backend implements the interface, `Tensor` has `data()` and `dispose()`, and the conformance suite runs against `"js"`.

## Phase 1: WebGPU backend in the browser

- Build the kernel generator first (kernel IR, element-wise fusion) with a WGSL emitter. It supplies the kernels for element-wise ops, reductions and fused chains. See [2026-11-27-core-architecture.md](2026-11-27-core-architecture.md#generated-and-hand-tuned-kernels).
- Hand-tune WGSL kernels for the heavy ops: `matmul` first, convolution when the op catalog adds it. (Done for `matmul` and the convolutions, as tiled products with several results per invocation, whose long sums are split into chunks; see "GPU speed" in milestone 3 of the core plan.)
- Backward passes are made of the same ops, so they need no kernels of their own.
- Use optional WebGPU features when the adapter offers them, such as `shader-f16` and subgroups.

**Done when:** the README "Getting started" example trains with `"backend": "webgpu"` in Chrome, and the conformance suite passes in a browser (for example, driven by Puppeteer).

**Status (2026-11-28):** the condition is met in Chromium. The backend, its WGSL emitter and the hand-written kernels exist (see milestone 3 in [2026-11-27-core-architecture.md](2026-11-27-core-architecture.md#milestones)). The README example trains with `"backend": "webgpu"`, and the conformance cases (`tests/cases/webgpu/`) pass in Chromium, driven by Playwright rather than Puppeteer, on the GPU and on SwiftShader. They also pass in Node through Dawn. `shader-f16` is used to store float16 and FP8 in 16 bits, but not yet to calculate in float16; subgroups are not used. Firefox and Safari are not tested.

## Phase 1b: WebGL fallback backends

WebGL is two backends of their own: the fast fallbacks for browsers and devices without WebGPU. Like every backend, they support training.

- **`"webgl2"` targets WebGL 2**, with no extension: its textures hold 32-bit words (R32UI), which WebGL 2 renders to ([the WebGL plan](done/2026-12-01-webgl-backends.md) chose this over float textures, which need `EXT_color_buffer_float`).
- **`"webgl"` targets WebGL 1**, for the older devices (phones above all) that have no WebGL 2: float textures (`OES_texture_float`), rendered to where `WEBGL_color_buffer_float` allows it; where it does not, results are packed into the bytes of ordinary textures, which is slower. GLSL ES 1.00 has no integer textures and no loops of a length known only when it runs, so kernels are generated for each shape. `isAvailable()` is false only without float32 in fragment shaders, and `"auto"` then takes `"wasm"` or `"js"`.
- **Shared code:** both backends live in one folder and share most of it: the texture layout, the GLSL emitter (with a dialect for each version) and the hand-tuned kernels.
- **Kernels** are fragment shaders (GLSL ES 3.00 for `"webgl2"`, 1.00 for `"webgl"`): a tensor is a texture, and a kernel draws its output texture, computing one output element per pixel. Most come from the kernel generator through a GLSL emitter; `matmul` and convolution are hand-tuned.
- **Dtypes:** integers and bools are 32-bit words on `"webgl2"`, calculated as integers, and floats on `"webgl"`, which has no integers (exact up to 2^24; int32 and uint32 run on the host). Narrow dtypes are held widened and rounded as the host rounds them, as the [conversion rules](2026-11-27-core-architecture.md#data-types) allow.
- **Limits to design around:** no compute shaders and no shared memory, so tiled kernels do not apply; texture size limits, so large tensors are folded into 2D; reading results back is slow, so it happens only where the user asks for data.

**Done when:** the README example trains with `"backend": "webgl2"` in a browser with WebGPU disabled, and with `"backend": "webgl"` in one with WebGL 2 disabled too, and the conformance suite passes on both.

**Status (2026-12-02):** done, as designed in [2026-12-01-webgl-backends.md](done/2026-12-01-webgl-backends.md): both backends run every dtype they can hold on the GPU, train the same models as every other backend, and pass their cases in Edge on a GPU and on SwiftShader, and in Firefox and WebKit, `"webgl"` also where it packs values into bytes. On a laptop's integrated GPU, `"webgl2"` trains 1.1 to 2.4 times slower than `"webgpu"` and 4 to 20 times faster than `"wasm"` on one thread, since [WebGL speed](done/2026-12-02-webgl-speed.md) (1.4 to 5 times slower before); `"webgl"` 2 to 3.5 times slower than `"webgl2"`.

## Phase 2: WebGPU on the desktop

- **Node:** use the `webgpu` package (Dawn, prebuilt for Windows x64, macOS Intel/Arm and Linux) as an optional peer dependency. Its documented usage is:

  ```js
  import { create, globals } from "webgpu";

  const gpu = create([]);  // Dawn options, e.g. "backend=vulkan", "adapter=<name>"
  const adapter = await gpu.requestAdapter({ "powerPreference": "high-performance" });
  ```

  The package README also runs `Object.assign(globalThis, globals)`. A library should not change globals: take the constants the backend needs (such as `GPUBufferUsage`) directly from `globals`.
- **Deno:** `navigator.gpu` is built in, so no dependency is needed.
- Map `ResourceOptions.device` to Dawn's `adapter=` option or to `powerPreference`.

**Done when:** the same example trains in Node on an NVIDIA and an AMD GPU on both Windows and Linux, the conformance suite passes in Node, and the process exits cleanly after `removeResource`.

**Status (2026-11-28, 2026-12-02):** works in Node on Windows with an NVIDIA GPU (D3D12), and the process exits cleanly after `removeResource`. Since 2026-12-02, `ResourceOptions.device` chooses the GPU ([2026-12-02-choosing-a-gpu.md](done/2026-12-02-choosing-a-gpu.md)): an index or a name from `gw.backend.listDevices()`, through `powerPreference` and Dawn's `adapter=`; on a laptop with an NVIDIA GTX 1660 Ti and an AMD Radeon Vega 10, a training case runs on each, so AMD on Windows is tested too. `webgpu` is an optional peer dependency of the package, and a dev dependency of this repository (for the tests). The backend constants come from the WebGPU specification, so no globals are needed. On Linux it runs on Mesa's lavapipe, which CI installs (2026-12-08); a GPU through Vulkan there is open.

## Phase 3: Native CUDA / ROCm with our own kernels

**Status (2026-12-16):** done for NVIDIA on Windows. [`"vulkan"`](2026-12-15-vulkan-backend.md) runs every op on Windows and Linux (on Linux tested on lavapipe), and [`"cuda"`](2026-12-15-cuda-backend.md) on Windows through NVIDIA's driver alone, its kernels `"vulkan"`'s written as PTX, about as fast as `"vulkan"` and faster than `"webgpu"` on seven of the eight benchmarks; both took 1.6 to 1.9 times PyTorch's step (cuBLAS, cuDNN) on large networks on the same GPU. Linux for `"cuda"`, other GPUs, tensor cores and matrix units are their plans' later steps. *Since (2026-12-22):* `"cuda"` runs on Linux too (in WSL), and both use the GPU's matrix units for bfloat16 and float16; on the same GPU ResNet-50 trains faster than PyTorch in float32 and bfloat16, GPT-2 small at its pace in bfloat16 and in 1.2 times its step in float32 ([faster than PyTorch](done/2026-12-16-faster-than-pytorch.md)).

**Since 2026-12-15 ([decision 15](#decisions)):** this phase is carried out by two backends, each with a plan of its own: [`"cuda"`](2026-12-15-cuda-backend.md) for NVIDIA, and [`"vulkan"`](2026-12-15-vulkan-backend.md) for every vendor's GPU, the native backend of AMD and Intel GPUs in place of ROCm and oneAPI, which are not planned. Both keep this phase's approach (our own kernels, generated at run time, the driver alone, no vendor libraries) and change one thing: the driver is reached through FFI (`node:ffi` in Node 26, Deno's and Bun's), not an addon, so that nothing native is built or shipped. The sections below on AMD, oneAPI, the addon and packaging are kept as the record of the first design.

**Start when** profiling on Phase 2 shows that the GPU backend, not data loading, limits target workloads, and that the gap to PyTorch on the same hardware is large enough to matter.

**Approach: option D, with no vendor math libraries.** Every kernel is ours; we do not use cuBLAS, cuDNN, hipBLAS, rocBLAS or MIOpen. Reasons:

- no third-party dependencies to ship or keep up with;
- no third-party licences to comply with;
- kernels shaped to our own ops, fusions and dtypes, including custom formats that vendor libraries do not cover.

One dependency cannot be avoided: the GPU driver. Users install NVIDIA's driver or AMD's ROCm runtime; we call it, but never ship it.

### Supported GPUs

- **NVIDIA: Maxwell and newer** (compute capability 5.0 and up). This covers the GeForce 900 series (compute capability 5.2), and the GTX 750 / 750 Ti (5.0) at little extra cost.
  - NVIDIA's R580 driver branch is the last one that supports Maxwell, Pascal and Volta, and NVIDIA supports it until about 2028. Users of these GPUs stay on R580 drivers, so the PTX we generate for them must use a PTX version the R580 driver accepts.
  - From CUDA 13, NVIDIA's toolkit can no longer compile ahead of time for GPUs older than compute capability 7.5. That does not affect us, because we generate PTX at run time and the driver compiles it.
  - Maxwell has no tensor cores and no fast float16 arithmetic. On these GPUs, narrow dtypes are storage-only and kernels compute in float32, as the [conversion rules](2026-11-27-core-architecture.md#data-types) allow.
- **AMD** (not planned since 2026-12-15: `"vulkan"` reaches AMD GPUs): the GPUs that current ROCm supports ([open question 1](#open-questions)). Older AMD GPUs are reachable only through the WebGPU backend (Phase 2), which runs on any GPU with a recent enough Vulkan driver.

### Intel GPUs: oneAPI

**Not planned since 2026-12-15** ([decision 15](#decisions)): `"vulkan"` reaches Intel GPUs, their matrix engines through `VK_KHR_cooperative_matrix`. Kept as the record of the first design.

A third native backend, `"oneapi"`, for Intel GPUs: Arc first (discrete), then the integrated Xe GPUs that the same driver supports. Added 2026-12-08 so that Intel Arc cards get native speed later; until then they train through `"webgpu"` (Phase 2), as any GPU with a Vulkan or Direct3D 12 driver does.

- **The same approach as NVIDIA and AMD:** option D, kernels of our own generated at run time, no vendor math libraries (no oneMKL, no oneDNN), nothing of Intel's redistributed.
- **The runtime:** Level Zero, oneAPI's low-level interface, which Intel's GPU driver installs on Windows and Linux (`ze_loader.dll`, `libze_loader.so`). The addon declares the few functions it calls and loads the loader at run time, as it does the CUDA driver; without it, `addResource` says the driver is missing.
- **Kernels:** Level Zero creates a module from SPIR-V and the driver compiles it for the GPU, as NVIDIA's driver does PTX. The kernel IR would get a SPIR-V emitter (a binary format: a writer of our own, no compiler needed). Arc's matrix engines (XMX) are reached, where the driver exposes them, through SPIR-V's cooperative-matrix extension, as tensor cores are through `mma`.
- **Packaging:** `@gradweaver/backend-oneapi`, with Windows and Linux x64 from the start, since Arc cards are used on both.
- **Open:** see [open question 2](#open-questions).

### Runtime and build dependencies

| | NVIDIA | AMD |
|---|---|---|
| Our addon calls | the CUDA driver API (`libcuda.so` / `nvcuda.dll`), installed with the NVIDIA driver | the HIP runtime (`libamdhip64`) and its runtime compiler, hipRTC, installed with ROCm (MIT-licensed) |
| Kernels | generated at run time as PTX (NVIDIA's portable GPU assembly), which the driver compiles for the user's GPU | generated at run time as HIP C++, which hipRTC compiles for the user's GPU |
| Needed to build the addon | a C compiler only | a C compiler only |

The addon declares the few driver functions it uses itself and loads the driver library at run time. As a result:

- building it needs neither the CUDA toolkit nor ROCm;
- it loads even on machines without the driver, and `addResource` then reports clearly that the driver is missing;
- we redistribute nothing from NVIDIA or AMD.

### Kernel generation

Native kernels are generated at run time for the exact shapes, dtypes and GPU of each graph node; none are precompiled. This is required for native performance: specialized code can fix tile sizes, unroll loops and use the instructions of the actual GPU.

The batch dimension is the exception. By default it stays a run-time argument, so a smaller last batch does not regenerate every kernel. A kernel that gains from a fixed batch size asks for it with `"fixedBatch": true` and is generated once per batch size (see the [kernel registry](2026-11-27-core-architecture.md#kernel-registry)).

- **Where it plugs in:** a kernel's `create(node, device)` in the [kernel registry](2026-11-27-core-architecture.md#kernel-registry) receives exact shapes, dtypes and device properties. Native backends generate code there instead of loading a prebuilt kernel.
- **Kernel generator in JavaScript:** a small kernel IR (loops, tiles, loads and stores, math), with one emitter per target. The generator and its WGSL emitter already exist from Phase 1; this phase adds the PTX emitter for NVIDIA and the HIP C++ emitter for AMD, and extends the IR with what tiled `matmul` and convolution templates need. The addon stays a thin bridge to the driver (allocate, copy, load a module, launch). All kernel logic lives in JavaScript, where it is easy to change and extend.
- **GPU-specific paths:** emitters use the best instructions the device has, such as tensor-core `mma` instructions on NVIDIA GPUs that have them, or matrix-core instructions on AMD. On older GPUs such as Maxwell they fall back to plain arithmetic.
- **Compile cost and caching:** compiling a generated kernel takes milliseconds through the NVIDIA driver, and can take around a second through hipRTC. Compiled kernels are cached on disk, keyed by the generated code, the GPU model and the driver or ROCm version. Kernels for a new model are compiled in parallel. The NVIDIA driver also keeps its own cache of compiled PTX.

### Packaging

- Two packages: `@gradweaver/backend-cuda` and `@gradweaver/backend-rocm` (and a third, `@gradweaver/backend-oneapi`, for Intel GPUs: [above](#intel-gpus-oneapi)). The kernel IR lives in the core package; each backend package contains its emitter and its addon. They are separate because they call different runtimes and support different platforms, and users install only the one for their GPU.
- The addon uses Node-API's C interface directly, so one binary works across Node versions without extra packages (not even `node-addon-api`).
- Prebuilt addon binaries per platform ship as `optionalDependencies` (the pattern `esbuild` and `sharp` use). Building from source is a fallback that needs only a C compiler.
- Platform scope: CUDA on Linux and Windows x64 first; ROCm on Linux x64 first.
- Document the minimum NVIDIA driver and ROCm versions. If the driver is missing or too old, or the GPU is not supported, `addResource` fails with a clear message.

### Performance

- Matrix multiplication and convolution dominate training time, and they are where vendor libraries are hardest to match. Build up in steps: tiled kernels using shared memory; then tensor-core (NVIDIA) and matrix-core (AMD) variants for GPUs that have them; then autotuning, which generates several variants (tile sizes, unrolling) per shape and GPU, measures them, and caches the fastest.
- Our advantage is specialization: kernels for our exact fused ops, shapes and dtypes, which general-purpose libraries cannot offer.
- Open designs such as CUTLASS (BSD-3-Clause) and Triton (MIT) document how fast GPU matmul kernels are structured. We reuse their ideas, not their code.

**Done when:**

- the conformance suite passes on every supported platform, including a GeForce 900-series GPU;
- benchmarks show a meaningful speed-up over Phase 2 on the same hardware;
- the packages install and train on a machine that has only the GPU driver (NVIDIA) or the ROCm runtime (AMD), with no CUDA toolkit.

## Phase 4: Remote resource (with distributed training)

The remote side is always **another GradWeaver instance** (a *peer*), never a different kind of server. Both ends run the same library, so they can compare versions, ops and dtypes directly. How data parallelism and the compatibility check work is in [2026-11-27-core-architecture.md](2026-11-27-core-architecture.md#multiple-resources); this phase adds the network part.

**The library does not send or receive data itself.** It contains no sockets, servers or network dependencies. The application opens the connection, with whatever transport it likes (WebSocket, WebRTC, a worker's `postMessage`), and hands each side a *channel*. GradWeaver only produces and consumes messages.

Sketch:

```js
// A Channel is independent of the transport. The application tells it how to send,
// and hands it every message that arrives. Messages must arrive complete and in order.
const channel = new gw.backend.Channel({
    "send": (bytes) => socket.send(bytes),         // bytes: Uint8Array; may return a Promise
    "close": () => socket.close(),                 // optional: the library ended the channel
    "onClose": (reason) => { /* optional */ },
    "onError": (error) => { /* optional */ }
});
socket.onmessage = (event) => channel.receive(event.data);
socket.onclose = () => channel.close();

// Shortcut for common connection types: a WebSocket (browser, Node or the "ws" package),
// a Worker or a MessagePort.
const same = gw.backend.createChannel(socket);

// On the machine with the GPU:
await gw.backend.addResource({ "id": "gpu0", "backend": "webgpu" });
gw.backend.offerResources(channel, { "resources": ["gpu0"] });

// On the machine that trains:
await gw.backend.addResource({
    "id": "desktop",
    "backend": "remote",
    "options": { "channel": channel, "resource": "gpu0" }
});
```

- **The channel object:** `send`, `onClose` and `onError` are plain properties, set in the constructor and replaceable later. The application calls `receive(bytes)` for each incoming message and `close(reason?)` when the connection ends.
- **Flow control:** the library waits for the Promise that `send` returns before sending the next message, so a slow connection is not flooded.
- **Errors:** a message the library cannot use is reported through `onError` and ends the channel. There is no separate error state: every failure ends in a close.
- **`createChannel(socket)`** builds the same object for a known connection type. It sets binary mode on a `WebSocket`, and if the socket is still opening it holds messages until it is open.
- **Handshake:** over the channel, the peers exchange library version, wire protocol version, ops, dtypes and device features. `addResource` fails if the wire protocol versions differ; `model.create()` fails if the peer lacks an op or dtype the model uses, and lists what is missing.
- **What is sent:** the hardware-neutral graph once, in the saved-model format; the peer compiles it for its own device. Then, per step, a share of the batch one way and gradients the other way, and updated weights back. Never one message per op.
- **Messages:** a small JSON header followed by raw little-endian bytes, the same layout as the saved-model format, so tensors are not re-encoded.
- **Security is the application's job.** Whoever opens the connection decides who may connect and whether it is encrypted. The library trusts the channel it is given, and documents that a peer should only be offered to trusted parties.
- **Closed channel:** treated like a lost device: `fit` rejects with a `ResourceLostError`, and the primary resource keeps the weights.
- **Testing:** the test suite needs a real connection, so it uses a WebSocket server package (`ws`) as a `devDependency`, and a loopback channel inside one process for fast tests. Neither ships with the library.

**Done when:** a browser tab trains a model on a GPU in another machine on the same network, over a WebSocket the example application opens, and connecting to a peer that lacks one of the model's ops fails with a message that names the op.

**Status (2026-12-01):** implemented as sketched (see milestone 8, part 2, in [2026-11-27-core-architecture.md](2026-11-27-core-architecture.md#milestones)); a peer's resource can be used alone or with local ones, and a model goes on without a lost peer once it is removed. Tested between instances on one machine: a loopback channel and a worker thread in Node, a Web Worker for a page in Chromium, and the example's child process over IPC; a model that uses an op the peer lacks is refused with the op named. The tests need no `ws` package: `createChannel()` is tested on a WebSocket of their own making, so a real WebSocket between two machines (`examples/getting-started/05-distributed/`) is not tested yet.

## Testing and CI

- Standard GitHub-hosted runners have no GPU. CI runs the WebGPU conformance cases in Chromium on SwiftShader, Chromium's software GPU (`tests/browser/browser-webgpu.test.js`, through Playwright). This checks correctness only, not speed. The Node path through Dawn could run on a software Vulkan driver (lavapipe), which the `webgpu` README points to; it is skipped on CI for now. *Since (2026-12-26):* CI runs it: the `gpu` category, the WebGPU cases in Node through Dawn, on the lavapipe the workflow installs (since 2026-12-08, the runs whole since the repository went public), and again with `"wasm"` as the CPU backend; the `vulkan` category runs on it too.
- Real GPU tests (CUDA, ROCm, hardware WebGPU) need GPU runners, either paid GitHub GPU runners or self-hosted machines. Run them nightly or on demand.
- Keep a Maxwell GPU (e.g. a GeForce GTX 970) in the self-hosted test machines: it is the oldest supported NVIDIA target, has no tensor cores, and runs the R580 driver.
- Benchmarks: a fixed set of models per backend, such as the Dense network from the README and a small convolutional network. Track step time and peak memory.

## Risks

- **Native version matrix:** smaller with our own kernels, since we track the driver API and GPU generations rather than CUDA library versions, but still ongoing work (see the tfjs-node-gpu precedent above).
- **Kernel performance:** matching vendor libraries with our own matmul and convolution kernels is hard (see [Phase 3, Performance](#performance)).
- **First-run compile time:** a new model compiles all its kernels on first use, which can take a while on AMD because hipRTC is slower than the NVIDIA driver. Mitigated by parallel compilation and the disk cache.
- **Maxwell end of support:** NVIDIA supports the R580 driver branch until about 2028; after that, 900-series users get no driver updates. Our support can continue for as long as R580 drivers keep working.
- **GPU memory leaks** when users forget `dispose()`. Mitigate with `using` declarations and the `FinalizationRegistry` safety net, and have tests check that no device allocations are still live after each test.
- **WebGPU performance ceiling:** no tensor cores. Accepted for Phases 1 and 2.
- **Numerical differences between backends:** handled by per-dtype tolerances; a deterministic mode can come later.
- **ROCm on Windows** remains behind Linux.

## Decisions

Made on 2026-11-27:

1. **Training is required:** every backend must support training. Inference-only backends (for example, ONNX Runtime for `predict`) are out of scope.
2. **Memory API:** `dispose()` and `using` declarations, plus a `FinalizationRegistry` safety net; a scope helper only if eager mode is added. See [Memory and dispose](2026-11-27-core-architecture.md#memory-and-dispose).
3. **Data types:** any dtype, including 4-bit, block-scaled and arbitrary-precision formats, through a dtype registry; types without a matching typed array are packed into a `Uint8Array`. Choosing narrower dtypes to shrink models is a separate component. See [Data types](2026-11-27-core-architecture.md#data-types) and [Precision optimization](2026-11-27-core-architecture.md#precision-optimization).
4. **Node version floor:** Node >= 24 (set in `package.json` `engines`). Node 20 has reached end of life, and Node 22 lacks `using` declarations and `Float16Array`.
5. **Native backend: our own kernels (option D)**, with no vendor math libraries (cuBLAS, cuDNN, hipBLAS, MIOpen). Reasons: no dependencies, no third-party licences, and full control over kernels, fusions and dtypes. Users need only the GPU driver (NVIDIA) or the ROCm runtime (AMD). Shipped as two packages. See [Phase 3](#phase-3-native-cuda--rocm-with-our-own-kernels).
6. **Oldest NVIDIA GPUs: Maxwell, including the GeForce 900 series.** On these GPUs, narrow dtypes are storage-only and kernels compute in float32. See [Supported GPUs](#supported-gpus).
7. **Native kernels are generated at run time**, specialized for exact shapes, dtypes and GPU, because native performance requires it. For NVIDIA we generate PTX, which the driver compiles; for AMD we generate HIP C++ and compile it with hipRTC from the user's ROCm installation. NVIDIA's runtime compiler (NVRTC) is not used, because it comes with the CUDA toolkit rather than the driver. No precompiled kernels ship. See [Kernel generation](#kernel-generation).
8. **Remote resources are other GradWeaver instances.** No other kind of server is supported, so compatibility is checked by comparing versions, ops and dtypes in a handshake. See [Phase 4](#phase-4-remote-resource-with-distributed-training).
9. **The library has no networking.** Sending and receiving is the application's job; GradWeaver works over a channel it is given. A WebSocket server is only a test dependency. `createChannel` wraps a connection the application opened; it opens nothing itself.
13. **The option that selects a backend is named `backend`**, not `protocol`, and `"auto"` picks the fastest local backend available. `"remote"` is the backend for distributed computing.
10. **WebGL is a backend**, the fast fallback where WebGPU is missing. See [Phase 1b](#phase-1b-webgl-fallback-backends). (2026-11-30: two backends, `"webgl2"` on WebGL 2 and `"webgl"` on WebGL 1.)
11. **CPU:** `"js"` is the default backend. A WebAssembly backend can be added later as another backend; it is not in focus now. (2026-11-30: planned, see [WebAssembly backend](done/2026-11-30-webassembly-backend.md).)
12. **Kernels are hybrid:** the heavy ops (`matmul`, convolution, later attention) are hand-tuned per backend; everything else, including fused element-wise chains, comes from one kernel generator with an emitter per backend (WGSL, GLSL, PTX, HIP C++). The generator is built before Phase 1. See [Generated and hand-tuned kernels](2026-11-27-core-architecture.md#generated-and-hand-tuned-kernels).
14. **Native graphics APIs too** (2026-11-30): besides CUDA and ROCm, backends on DirectX 12 (`"directx"`, Windows), Vulkan (`"vulkan"`: Linux, Windows, Android) and Metal (`"metal"`: macOS, iOS, iPadOS) are planned. WebGPU already runs on these APIs through Dawn, so what they add is to be shown before they are built: JavaScript apps without a browser (Android and iOS apps, which have no WebGPU of their own), and hardware that WebGPU does not expose yet (such as matrix units). They are not designed yet; the README's [Backends and platforms](../../README.md#backends) lists them. (2026-12-15: replaced by decision 15. `"directx"` had [a plan](done/2026-12-15-directx-backend.md), kept as the record of what was checked.)
15. **The native backends are `"cuda"` and `"vulkan"`** (the owner, 2026-12-15), each with a plan of its own ([CUDA](2026-12-15-cuda-backend.md), [Vulkan](2026-12-15-vulkan-backend.md)); `"rocm"`, `"oneapi"`, `"directx"` and `"metal"` are not planned. Why, from what was measured on the development machine (an RTX 3090) that day: `"webgpu"` already runs on Direct3D 12, Vulkan and Metal through Dawn, and in browsers and Electron windows WebGPU is the only way to the GPU anyway; a native backend pays only where it reaches what WebGPU does not expose. CUDA does (tensor cores, float64 and 64-bit integers, 64-bit addressing; checked: driver 13.5, PTX compiled and run from JavaScript). Vulkan does for every vendor (`VK_KHR_cooperative_matrix` on NVIDIA, AMD and Intel, float64, int64, buffers past Dawn's 2 GiB; checked: Vulkan 1.4, a device made and work submitted from JavaScript), which covers AMD and Intel without ROCm or oneAPI. Direct3D 12 adds float64 and fewer limits but no matrix units outside a preview, and needs calls through function pointers that Node cannot make yet (its [plan](done/2026-12-15-directx-backend.md) is kept as the record); Metal adds nothing that Dawn and Safari do not give (Apple GPUs have no float64). Each costs a shader language, a port of every kernel and its own tests, so the two that add hardware are the ones built. `"vulkan"` first, as the native backend of the desktop for every vendor; `"cuda"` after it, as the extra for NVIDIA (the owner, the same day).

## Open questions

1. **Oldest AMD GPUs:** which `gfx` targets do we support? The lower bound is whatever current ROCm supports. (Settled by decision 15: ROCm is not planned; `"vulkan"` takes any AMD GPU with a Vulkan 1.3 driver.)
2. (Settled by decision 15: oneAPI is not planned.) **Intel GPUs through oneAPI:** which GPUs besides Arc (the integrated Xe GPUs, Data Center GPUs), and which driver versions; whether SPIR-V emitted directly is enough, or kernels are better written as OpenCL C for the driver's compiler; and how far the matrix engines are exposed on each platform. To settle on an Arc card before the design.