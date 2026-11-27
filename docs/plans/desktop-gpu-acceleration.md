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
| **D.** Our own kernels in HIP, plus hipBLAS/MIOpen (cuBLAS/cuDNN on NVIDIA) | NVIDIA, AMD | All kernels | Best, fully under our control | Largest effort; ROCm on Windows lags Linux |
| **E.** Remote resource: a separate process owns the GPU (e.g. a Python + PyTorch server) | Whatever the server supports | Protocol + server | Good when whole graphs are sent; poor per op | Latency, serialization, securing an exposed endpoint |

Precedent: `@tensorflow/tfjs-node-gpu` took approach B with TensorFlow's C library. It was last published in January 2025, and keeping up with CUDA versions was a large part of its upkeep. Options B–D are a long-term maintenance commitment.

## Decision

Work in phases:

1. Build one WebGPU backend and use it in both the browser and the desktop (option A).
2. Add a native CUDA/ROCm backend (B, C or D) only if profiling shows WebGPU is the bottleneck for target workloads.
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

## Phase 3: Native CUDA / ROCm (only if needed)

**Start only if** profiling on Phase 2 shows that the GPU backend, not data loading, limits target workloads, and that the gap to PyTorch on the same hardware is large enough to matter.

Choose between B (libtorch), C (ggml) and D (own HIP kernels) by:

- **Install size:** libtorch binaries are gigabytes.
- **Training support (required):** every backend must train, so ggml qualifies only if its backward pass covers our op set.
- **Maintenance capacity:** writing our own kernels costs the most.
- **PyTorch export:** wrapping libtorch fits that goal best.

Packaging:

- Separate packages, e.g. `@gradweaver/backend-cuda` and `@gradweaver/backend-rocm`, or a single `@gradweaver/backend-hip` if we choose D.
- Build on Node-API (`node-addon-api`), so one binary works across Node versions.
- Ship prebuilt binaries per platform as `optionalDependencies` (the pattern `esbuild` and `sharp` use), with building from source as a fallback.
- Platform scope: CUDA on Linux and Windows x64 first; ROCm on Linux x64 first.
- Document the supported CUDA/ROCm versions. If the driver is missing or too old, `addResource` must fail with a clear message.

**Done when:** the conformance suite passes on every supported platform, and benchmarks show a meaningful speed-up over Phase 2 on the same hardware.

## Phase 4: Remote resource (with distributed training)

- `"protocol": "remote"`, with the server address in `options.url`. The server owns the GPU.
- Send compiled graphs and whole batches, and keep weights on the server. Never make one network call per operation.
- Require authentication before the server accepts connections from anything other than localhost.

**Done when:** a browser tab trains a model on a GPU in another machine on the same network.

## Testing and CI

- Standard GitHub-hosted runners have no GPU. Run the WebGPU conformance suite in CI on a software Vulkan driver (lavapipe), which the `webgpu` README points to. This checks correctness only, not speed.
- Real GPU tests (CUDA, ROCm, hardware WebGPU) need GPU runners, either paid GitHub GPU runners or self-hosted machines. Run them nightly or on demand.
- Benchmarks: a fixed set of models per backend, such as the Dense network from the README and a small convolutional network. Track step time and peak memory.

## Risks

- **Native version matrix:** native backends must track CUDA/ROCm and driver releases (see the tfjs-node-gpu precedent above).
- **GPU memory leaks** when users forget `dispose()`. Mitigate with the scope helper, and have tests check that no device allocations are still live after each test.
- **WebGPU performance ceiling:** no tensor cores. Accepted for Phases 1 and 2.
- **Numerical differences between backends:** handled by per-dtype tolerances; a deterministic mode can come later.
- **ROCm on Windows** remains behind Linux.

## Decisions

Made on 2026-11-27:

1. **Training is required:** every backend must support training. Inference-only backends (for example, ONNX Runtime for `predict`) are out of scope.
2. **Memory API:** `dispose()` and `using` declarations, plus a `FinalizationRegistry` safety net; a scope helper only if eager mode is added. See [Memory and dispose](core-architecture.md#memory-and-dispose).
3. **Data types:** any dtype, including 4-bit, block-scaled and arbitrary-precision formats, through a dtype registry; types without a matching typed array are packed into a `Uint8Array`. Choosing narrower dtypes to shrink models is a separate component. See [Data types](core-architecture.md#data-types) and [Precision optimization](core-architecture.md#precision-optimization).

## Open questions

1. **Node version floor:** `package.json` `engines` says Node >= 14, but the dev tooling already needs Node >= 20.19. Which version do we support?
2. **Package split:** one HIP package or separate CUDA and ROCm packages? This only matters if we choose option D.
