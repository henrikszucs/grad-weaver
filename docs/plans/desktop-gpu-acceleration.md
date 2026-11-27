# Plan: Desktop GPU acceleration (CUDA / ROCm)

**Status:** Proposed, nothing implemented yet
**Date:** 2026-11-27

## Goal

Let GradWeaver train and run models on desktop GPUs (NVIDIA, AMD and others) when it runs outside the browser, in Node.js or Deno. The only user-facing change should be choosing a different `protocol`:

```js
await gw.backend.addResource({ "id": "gpu0", "protocol": "webgpu" });
```

## Constraints

- Browsers cannot reach CUDA or ROCm. Native GPU APIs exist only in a desktop runtime (Node.js, Deno), so every native backend must be optional and must never end up in the browser bundle.
- No backend exists yet, not even `"js"`. This plan therefore also defines what the core must provide before any GPU backend can be added ([Phase 0](#phase-0-core-prerequisites)).
- The extension point already exists: `backend.addResource({id, protocol})` registers a resource, and `model.create({resources})` binds a model to resources by id.

## Options considered

| Option | GPUs covered | Native code we write | Performance | Main risk |
|---|---|---|---|---|
| **A.** WebGPU in Node via Dawn (`webgpu` npm package); built into Deno | NVIDIA, AMD, Intel, Apple (via Vulkan, D3D12, Metal) | None | Good; no tensor cores through standard WebGPU | WGSL feature gaps |
| **B.** Node addon wrapping libtorch (PyTorch's C++ library) | NVIDIA (CUDA), AMD (ROCm builds) | Thin binding | Best (cuBLAS, cuDNN, MIOpen) | Multi-GB binaries; CUDA/ROCm version matrix |
| **C.** Node addon wrapping ggml (the tensor library behind llama.cpp) | NVIDIA, AMD, Vulkan, Metal, SYCL | Thin binding | Good | Built mainly for inference; verify backward-pass op coverage first |
| **D. (chosen)** Our own kernels, generated at run time (PTX for NVIDIA, HIP C++ for AMD), with no vendor math libraries; see [Phase 3](#phase-3-native-cuda--rocm-with-our-own-kernels) | NVIDIA, AMD | All kernels | Can be the best for our fused ops and dtypes; matching vendor matmul speed is hard | Largest effort; ROCm on Windows lags Linux |
| **E.** Remote resource: a separate process owns the GPU (e.g. a Python + PyTorch server) | Whatever the server supports | Protocol + server | Good when whole graphs are sent; poor per op | Latency, serialization, securing an exposed endpoint |

Precedent: `@tensorflow/tfjs-node-gpu` took approach B with TensorFlow's C library. It was last published in January 2025, and keeping up with CUDA versions was a large part of its upkeep. Options B–D are a long-term maintenance commitment.

## Decision

Work in phases:

1. Build one WebGPU backend and use it in both the browser and the desktop (option A).
2. Add our own native CUDA/ROCm backend (option D) once profiling shows WebGPU is the bottleneck for target workloads.
3. Add the remote resource (E) together with distributed training.

## Phase 0: Core prerequisites

These are needed before any GPU backend, and they are cheapest to do now, while nothing is implemented.

[core-architecture.md](core-architecture.md) designs this phase in detail (op and kernel registries, compiler, compatibility). Where the two plans differ, that one takes precedence.

### Tensors as device handles

`Tensor(Float32Array, shape)` implies the data lives in JavaScript memory. GPU data must stay on the device and be read back asynchronously. Proposed additions to `src/index.d.ts`:

```ts
export class Tensor {
    constructor(data: Float32Array, shape: number[]);
    readonly shape: number[];
    data(): Promise<Float32Array>;   // async readback from whichever device holds it
    dispose(): void;                 // frees device memory immediately
}
```

### Memory management

JavaScript's garbage collector cannot see GPU memory, so device memory is freed explicitly. The design is in [core-architecture.md](core-architecture.md#memory-and-dispose): `dispose()` and `using` for tensors the user owns, `model.dispose()`, `removeResource`, and a `FinalizationRegistry` safety net. Backends pool their allocations.

### Backend module interface (internal)

Every backend is a module that implements the same internal interface. Sketch:

```js
// src/backend/<protocol>/index.js
export default {
    "protocol": "webgpu",
    async isAvailable() { /* true if this runtime can use the backend */ },
    async createDevice(options) { /* resolves to a Device */ }
};

// Device:
//   allocate(shape, dtype) -> handle
//   write(handle, Float32Array)
//   read(handle) -> Promise<Float32Array>
//   free(handle)
//   compile(graph) -> executable     preferred: whole graph, see below
//   run(op, inputs, attrs) -> outputs  fallback: single op
//   destroy()
```

### Kernel registry

Each backend registers forward and backward kernels per operation: matmul, convolution, element-wise operations, reductions and activations. If a kernel is missing, `model.create()` fails with a clear error when it compiles the graph, rather than partway through training.

### Whole-graph execution

`.connect()` builds the full layer graph before `model.create()` runs. Compile that graph per backend, merging element-wise operations and submitting one batch of GPU work per training step. That way the JavaScript-to-native and JavaScript-to-GPU overhead is paid once per step instead of once per operation.

### Resource options and lifecycle

Extend `ResourceOptions` and add a way to remove a resource:

```ts
export interface ResourceOptions {
    id?: string;
    protocol: string;                   // "js" | "webgpu" | "cuda" | "rocm" | "remote"
    device?: number | string;           // GPU index or adapter name
    precision?: "float32" | "float16" | "bfloat16";
    options?: Record<string, unknown>;  // backend-specific settings
}
export function removeResource(id: string): Promise<void>;
```

`removeResource` is required. The `webgpu` package keeps the Node process alive for as long as a reference to its GPU object exists (see the "Lifetime" note in its README), so the library needs explicit teardown.

### Loading backends lazily

`addResource` maps each protocol to an `await import(...)`, so a backend's code loads only when someone requests it. Native backends ship as separate npm packages.

- Give the browser and Node separate entry points using conditions in the `package.json` `exports` field. Browser bundlers then never see `import("webgpu")` or the native packages.
- In `src/build.js`, pass `external` to `rollup()` for `webgpu` and `@gradweaver/backend-*`, so they stay runtime imports instead of being bundled.

### Conformance tests

One operation-level test suite, using `node:test`, runs against every available backend and compares results with the `"js"` backend. Tolerances depend on the data type, since float16 is less precise than float32 and GPUs sum numbers in a different order.

**Phase 0 is done when:** the `"js"` backend implements the interface, `Tensor` has `data()` and `dispose()`, and the conformance suite runs against `"js"`.

## Phase 1: WebGPU backend in the browser

- Write WGSL kernels for every operation in the registry, forward and backward.
- Use optional WebGPU features when the adapter offers them, such as `shader-f16` and subgroups.

**Done when:** the README "Getting started" example trains with `"protocol": "webgpu"` in Chrome, and the conformance suite passes in a browser (for example, driven by Puppeteer).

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

## Phase 3: Native CUDA / ROCm with our own kernels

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
  - Maxwell has no tensor cores and no fast float16 arithmetic. On these GPUs, narrow dtypes are storage-only and kernels compute in float32, as the [conversion rules](core-architecture.md#data-types) allow.
- **AMD:** the GPUs that current ROCm supports ([open question 1](#open-questions)). Older AMD GPUs are reachable only through the WebGPU backend (Phase 2), which runs on any GPU with a recent enough Vulkan driver.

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

- **Where it plugs in:** a kernel's `create(node, device)` in the [kernel registry](core-architecture.md#kernel-registry) receives exact shapes, dtypes and device properties. Native backends generate code there instead of loading a prebuilt kernel.
- **Kernel generator in JavaScript:** a small kernel IR (loops, tiles, loads and stores, math), with one emitter per target: PTX for NVIDIA and HIP C++ for AMD. The addon stays a thin bridge to the driver (allocate, copy, load a module, launch). All kernel logic lives in JavaScript, where it is easy to change and extend.
- **GPU-specific paths:** emitters use the best instructions the device has, such as tensor-core `mma` instructions on NVIDIA GPUs that have them, or matrix-core instructions on AMD. On older GPUs such as Maxwell they fall back to plain arithmetic.
- **Compile cost and caching:** compiling a generated kernel takes milliseconds through the NVIDIA driver, and can take around a second through hipRTC. Compiled kernels are cached on disk, keyed by the generated code, the GPU model and the driver or ROCm version. Kernels for a new model are compiled in parallel. The NVIDIA driver also keeps its own cache of compiled PTX.

### Packaging

- Two packages: `@gradweaver/backend-cuda` and `@gradweaver/backend-rocm`. The kernel IR lives in the core package; each backend package contains its emitter and its addon. They are separate because they call different runtimes and support different platforms, and users install only the one for their GPU.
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

- `"protocol": "remote"`, with the server address in `options.url`. The server owns the GPU.
- Send compiled graphs and whole batches, and keep weights on the server. Never make one network call per operation.
- Require authentication before the server accepts connections from anything other than localhost.

**Done when:** a browser tab trains a model on a GPU in another machine on the same network.

## Testing and CI

- Standard GitHub-hosted runners have no GPU. Run the WebGPU conformance suite in CI on a software Vulkan driver (lavapipe), which the `webgpu` README points to. This checks correctness only, not speed.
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
2. **Memory API:** `dispose()` and `using` declarations, plus a `FinalizationRegistry` safety net; a scope helper only if eager mode is added. See [Memory and dispose](core-architecture.md#memory-and-dispose).
3. **Data types:** any dtype, including 4-bit, block-scaled and arbitrary-precision formats, through a dtype registry; types without a matching typed array are packed into a `Uint8Array`. Choosing narrower dtypes to shrink models is a separate component. See [Data types](core-architecture.md#data-types) and [Precision optimization](core-architecture.md#precision-optimization).
4. **Node version floor:** Node >= 24 (set in `package.json` `engines`). Node 20 has reached end of life, and Node 22 lacks `using` declarations and `Float16Array`.
5. **Native backend: our own kernels (option D)**, with no vendor math libraries (cuBLAS, cuDNN, hipBLAS, MIOpen). Reasons: no dependencies, no third-party licences, and full control over kernels, fusions and dtypes. Users need only the GPU driver (NVIDIA) or the ROCm runtime (AMD). Shipped as two packages. See [Phase 3](#phase-3-native-cuda--rocm-with-our-own-kernels).
6. **Oldest NVIDIA GPUs: Maxwell, including the GeForce 900 series.** On these GPUs, narrow dtypes are storage-only and kernels compute in float32. See [Supported GPUs](#supported-gpus).
7. **Native kernels are generated at run time**, specialized for exact shapes, dtypes and GPU, because native performance requires it. For NVIDIA we generate PTX, which the driver compiles; for AMD we generate HIP C++ and compile it with hipRTC from the user's ROCm installation. NVIDIA's runtime compiler (NVRTC) is not used, because it comes with the CUDA toolkit rather than the driver. No precompiled kernels ship. See [Kernel generation](#kernel-generation).

## Open questions

1. **Oldest AMD GPUs:** which `gfx` targets do we support? The lower bound is whatever current ROCm supports.
2. **One kernel generator for WebGPU too:** should WebGPU kernels also come from the kernel IR, through a WGSL emitter? That gives one kernel definition for every GPU backend, but means building the generator before Phase 1 instead of in Phase 3.
