# Plan: the `"directx"` backend

**Status:** not planned (2026-12-15): the owner chose `"cuda"` and `"vulkan"` as the native backends the same day ([the GPU backends plan](../2026-11-27-desktop-gpu-acceleration.md#decisions), decision 15). Nothing was built; this plan is kept as the record of what was checked on the development machine (Direct3D 12 compute from JavaScript, Shader Model 6.8, DXC's signed DXIL, WARP) and of what a DirectX backend would add, should matrix units leave preview and Node's FFI call function pointers.
**Date:** 2026-12-15
**Related:** [GPU backends and remote resources](../2026-11-27-desktop-gpu-acceleration.md), whose decision 14 plans `"directx"` and asks that what it adds over `"webgpu"` be shown before it is built; [the `"cuda"` backend](../2026-12-15-cuda-backend.md) (the same way of reaching a native API: FFI, no addon; Windows on this machine first); [webgpu.md](../../architecture/webgpu.md) (the WGSL kernels this backend's HLSL follows); [backend-features.md](../../architecture/backend-features.md).

## Goal

`gw.backend.addResource({ "backend": "directx" })` on Windows trains and runs every model on any GPU through Direct3D 12 compute shaders: NVIDIA, AMD, Intel and Qualcomm, with nothing installed but Windows and the GPU's driver (and, for now, DXC: [decision 3](#decisions)), and on WARP, Windows' software Direct3D 12 device, where CI has no GPU.

**What it adds over `"webgpu"`**, which reaches the same Direct3D 12 through Dawn (the `webgpu` package) and has run there since Phase 2:

- **float64 and 64-bit integers on the GPU.** WebGPU has neither, so the losses' and metrics' float64 sums and a float64 layer run on the host; Shader Model 6 has both (this machine's GPU: yes, below).
- **No Dawn.** The `webgpu` package is 33 MB of native code for Windows x64 (Dawn 12 MB, and the DXC and FXC it carries); this backend calls `d3d12.dll` and `dxgi.dll`, which every Windows has, and DXC.
- **Fewer limits:** WebGPU allows a shader 8 storage buffers by default, and Dawn 16 on this GPU (fusion splits groups at it), and checks every access (Tint's robustness: a clamp on each index); Direct3D 12 binds as many as a root signature holds (about 30 root descriptors, or unbounded descriptor tables on resource-binding tier 3), and our kernels check what needs checking.
- **Less in the way:** no WebGPU validation, no WGSL-to-HLSL translation; how much a step gains is [step 1](#steps)'s measurement.
- **What WebGPU does not reach yet,** when Direct3D 12 ships it: matrix units (cooperative vectors in Shader Model 6.9, still in preview; "DirectX Linear Algebra" in a later shader model), through the Agility SDK.
- **Every Windows GPU natively**, where `"cuda"` reaches NVIDIA alone, ROCm on Windows lags, and `"oneapi"` is a plan: AMD's, Intel's and Qualcomm's (Windows on Arm) GPUs.

Not a goal: Direct3D 11, graphics, DirectML (Microsoft's machine-learning library, in sustained engineering since Windows ML replaced it, and a vendor library: [decision 7](#decisions)), Xbox.

## This machine

Checked on 2026-12-15:

| | Found | Needed? |
| --- | --- | --- |
| Windows | 11 Pro, build 26300 | yes |
| Direct3D 12 | `d3d12.dll` and `D3D12Core.dll` 10.0.26100.10068, `dxgi.dll`; no debug layer (`d3d12SDKLayers.dll`: the optional feature "Graphics Tools") | yes, present; the debug layer optional |
| Shader compilers | FXC (`d3dcompiler_47.dll`, Shader Model 5.1) in Windows; DXC (`dxcompiler.dll`, Shader Model 6) not in Windows, but in `node_modules/webgpu/dist/win32-x64/` (17.1 MB, with its licence), without `dxil.dll` | DXC ([decision 3](#decisions)) |
| DirectML | 1.15.6, in Windows | no ([decision 7](#decisions)) |
| GPU | NVIDIA GeForce RTX 3090, driver 621.01 | — |
| Node.js | 26.13: `node:ffi` calls a library's exported functions by name, not a function at an address | not for COM yet ([decision 1](#decisions)) |
| Deno, Bun | 2.9.9 (`Deno.UnsafeFnPointer`), 1.4.5 (`CFunction`): both call a function at an address | Deno for the probe |

**A probe** (a scratch script in Deno, through its FFI, nothing installed) did on this machine what the backend's first steps need:

- DXGI listed two adapters: the RTX 3090 (23.8 GiB) and the Microsoft Basic Render Driver (WARP, software).
- Direct3D 12 made a device on each (feature level 11_0), and `CheckFeatureSupport` told, for both: **Shader Model 6.8**, float64 shader operations, 64-bit integers, native 16-bit types, wave operations (32 lanes on the RTX 3090, 4 on WARP), resource-binding tier 3, and no wave matrix (tier 0).
- One compute shader (a `RWStructuredBuffer<float>` written by 256 threads) was compiled by FXC (`cs_5_1`, DXBC) and by DXC (`cs_6_0`, DXIL: 2,896 bytes); **this DXC signs its DXIL itself**, without `dxil.dll` (the container's hash is set), and Direct3D 12 made a compute pipeline of each.
- A root signature of one root UAV, a compute queue, a command list, a dispatch, a barrier, a copy to a read-back heap, a fence polled to its value, `Map`: both read back right (the first dispatch 1.3 ms, the second 0.09).

**So the machine is supported:** its GPU and WARP both reach Shader Model 6.8 through Windows' own Direct3D 12. What Node lacks is the one thing COM needs: calling a function at an address (every Direct3D 12 method is reached through its object's table of functions).

## What to install

| Who | What | Why |
| --- | --- | --- |
| A user of the backend | Windows 10 (1909) or 11 and a GPU driver with Shader Model 6.0; a runtime that calls function pointers ([decision 1](#decisions)); DXC, one DLL ([decision 3](#decisions), [open question 1](#open-questions)) | Direct3D 12 and DXGI are Windows'; DXC compiles our HLSL to DXIL |
| This machine, to build the backend | nothing (DXC from the `webgpu` package; Deno now, and Node when it has `toFunction`) | |
| This machine, optional | "Graphics Tools" (Settings, Optional features): the debug layer, which validates every call and reports misuse; PIX on Windows, to capture a step and see each dispatch's time | debugging and speed work; never a dependency |
| Not needed | the Windows SDK, Visual Studio or any compiler, `dxil.dll`, the Agility SDK (until [step 6](#steps)), DirectML | |

## How it is built

### Reaching Direct3D 12: COM through FFI

Direct3D 12 and DXGI are COM: a few exported functions (`CreateDXGIFactory2`, `D3D12CreateDevice`, `D3D12SerializeRootSignature`, `DxcCreateInstance`) give objects, and every method is the n-th function of the object's table, called with the object as its first argument. `src/backend/directx/com/`:

- **One module per runtime's FFI**, behind one shape (`call(object, index, signature, ...arguments)`): `Deno.UnsafeFnPointer` and Bun's `CFunction` now; Node's `library.toFunction(pointer, signature)`, which Node 28's nightly documentation lists (November 2026) and no Node release has yet. Functions are made once per (table entry, signature) and kept.
- **The interfaces as tables of method indices** (`ID3D12Device`, `ID3D12GraphicsCommandList`, `ID3D12CommandQueue`, `ID3D12Resource`, `ID3D12Fence`, `IDXGIFactory6`, `IDXGIAdapter4`, `IDxcCompiler3`, `IDxcResult`), each from the Windows SDK's headers, with the IIDs; `Release` called where an object's JavaScript owner is disposed.
- **Structs by value**: FFI passes none, and a few methods return one (`GetCPUDescriptorHandleForHeapStart`, `GetDesc`, `GetResourceAllocationInfo`). In Windows' x64 calling convention such a method takes a hidden pointer to the result after the object and returns it, so it is called as `(object, result) → pointer`, the form the C headers give.
- **No callbacks and no blocking:** a fence is polled (`GetCompletedValue`) between tasks, as WebGL's device polls its fences (`waiting.js`), not waited for through a Win32 event, which would block the page's thread.

### The device

`src/backend/directx/device/`, after WebGPU's (`backend/interface.js`):

- **Adapters** from DXGI (`EnumAdapterByGpuPreference`, high performance first), named and chosen by `device` as on WebGPU (index or name); WARP is a software adapter, which `"auto"` passes over as it passes over WebGL's software renderers, and which the tests use where there is no GPU.
- **A device and a compute queue;** one command list a submit, closed and executed; a fence a submit.
- **Memory:** buffers placed in heaps of the device's own (default heaps for values, an upload ring and read-back heaps for transfers), so that an allocation is not a call to the driver each time; `E_OUTOFMEMORY` is `OutOfMemoryError`; `addResource({ memory })` as on the other GPUs.
- **Binding:** a kernel's buffers as root descriptors (raw UAVs and SRVs: 2 of the root signature's 64 words each), its sizes as root constants, so that a batch size is a parameter and compiles nothing; `maxBindings` about 30, twice what Dawn gives here.
- **Reads and writes** through the upload and read-back heaps, mapped once and seen from JavaScript without a copy; a read resolves once its fence has passed.
- **Assignments in place** (`inPlace: true`), as on WebGPU.
- **Every dtype on the device**, float64 and int64 too where the device says it has them (`DoublePrecisionFloatShaderOps`, `Int64ShaderOps`: every desktop GPU of Shader Model 6 here); float16 and the narrow dtypes as on WebGPU, native 16-bit arithmetic where `Native16BitShaderOpsSupported`.
- **A removed device** (`DXGI_ERROR_DEVICE_REMOVED`, `_HUNG`, `_RESET`: also a dispatch past Windows' 2 s) is lost: every call a `ResourceLostError`, the resource added again.
- **The probe** (`gpu/probe.js`) runs as on the other GPUs.

### Kernels: HLSL generated at run time, compiled by DXC

`src/backend/directx/hlsl/`: a builder of HLSL source in JavaScript, as `webgpu/wgsl/` builds WGSL; the two languages are close (compute shaders, groupshared memory, barriers, structured and raw buffers), so the WGSL kernels are ported family by family:

- **The dialect:** types per dtype (`float`, `double`, `int64_t`, `float16_t` with `-enable-16bit-types`), loads and stores of every dtype from raw buffers, the math functions of `gpu/math.js` (as WGSL's, so that results agree as on WebGPU), the rounding to narrow dtypes of `gpu/formats.js`, wave intrinsics where a kernel gains from them (`WaveActiveSum` for reductions and softmax, as WGSL's subgroups).
- **The element-wise emitter:** an `EXPRESSION` table for HLSL beside the others (AGENTS.md: a new element-wise op needs an entry in each), and the generator of fused groups, split at `maxBindings`.
- **The ops**, in the order WebGPU's came, and with WebGPU's kernels as their model: copies and shape ops; reductions (split); products and convolutions (tiled, in blocks); softmax, normalization; attention; `gather`, `scatterAdd`/`indexAdd` (listed); `cumulativeSum`; `argMax`; Philox; `resample`; quantized products; float64 versions where WebGPU sent them to the host.
- **Compiling:** DXC through `IDxcCompiler3::Compile`, to `cs_6_0` (or the lowest shader model a kernel needs: `cs_6_2` for 16-bit types), with its errors; a pipeline per kernel source, kept by the device, and on disk as Direct3D 12's pipeline library (`ID3D12PipelineLibrary`) if first runs ask for it.
- **Shader models:** the device's highest (`CheckFeatureSupport`) decides which kernels it can take, each saying the model it needs; 6.0 is the floor ([decision 4](#decisions)).

## Steps

Each step ends with its findings written here, its tests, `npm run features`, a rebuild where `src/` changed, and a commit.

1. **What it adds, measured** (the core GPU plan's decision 14). On this machine, from a prototype on the probe's code: a tiled `matmul` of `cifar10-cnn`'s and GPT-2's shapes and a fused element-wise group, in HLSL on Direct3D 12 and in WGSL on Dawn (`tests/bench/kernels/kernels.mjs`'s cases), with the same algorithm; the time a dispatch and a submit take on each; a float64 sum on the GPU against the host's. **Done when** the numbers are written here and the owner decides: go on, or stop with what was learned.
2. **The device, on Windows, through Deno's FFI and Node's when it has `toFunction`.** The COM module, DXGI adapters, WARP, a device, memory, transfers, submits, fences, a removed device, the probe. A test category `directx` (`tests/directx/`, cases in `tests/cases/directx/`), on this machine's GPU and on WARP, which needs no GPU, so CI runs it on its Windows runner. **Done when** tensors go to the device and back in every dtype, on the GPU and on WARP.
3. **HLSL and element-wise ops.** The dialect, DXC's loading ([decision 3](#decisions)), the `EXPRESSION` table, fused groups; the conformance sweep's element-wise cases, float64 included. **Done when** every element-wise op agrees in every dtype on both adapters.
4. **Every op, correct.** The kernels ported from WGSL, float64 versions where WebGPU has none; the conformance sweep; the GPU cases that train models (`tests/cases/webgpu/training.js` and `tests/helpers/`) on `"directx"`. **Done when** the sweep passes and the benchmarks' models and the large networks train as on the CPU, with no float64 on the host.
5. **Fast.** Wave intrinsics, 16-bit arithmetic, tiles tuned per GPU, root constants, heaps; `bench:compare` and `large.mjs` get `"directx"`. **Done when** it is at least as fast as `"webgpu"` on every benchmark on this machine, and where faster, by how much, is written here.
6. **Later:** matrix units through the Agility SDK (`ID3D12SDKConfiguration1::CreateDeviceFactory` loads its `D3D12Core.dll` from a path, so no executable has to export its version) once Direct3D 12's linear algebra leaves preview; the owner's GTX 1660 Ti; AMD, Intel and Qualcomm GPUs where one is at hand; Arm64 Windows.
7. **Users.** Where `"auto"` puts it ([open question 3](#open-questions)); `addResource({ "backend": "directx" })` in the README and an example; the README's tables, the website's backends and Ops pages, `backend-features.md`, `docs/architecture/directx.md`. **Done when** the plan moves to `done/`.

## Decisions

Proposed; each is the owner's to change.

1. **COM through FFI, no addon**, as `"cuda"` reaches its driver: the backend is JavaScript alone. It needs a runtime whose FFI calls a function at an address: Deno and Bun now; Node from the release that has `library.toFunction()` (in Node 28's nightlies). Developed on Deno until then, its tests written for both (free of Node's own modules, as the WebGPU cases are).
2. **HLSL, generated at run time;** not WGSL through Tint, not DXBC or DXIL written by us. HLSL is text, as WGSL and GLSL are here, and DXC turns it into signed DXIL.
3. **DXC is required, FXC is not used.** FXC is in Windows but stops at Shader Model 5.1: no wave operations, no native 16-bit types, no 64-bit integers, which the kernels need. DXC (open source, Microsoft's, 17 to 19 MB a platform) signs its own DXIL now, so `dxil.dll` is not needed. Where it comes from is [open question 1](#open-questions); the backend finds it at a path given (`options.dxc`, `GRADWEAVER_DXC`), else where it is installed, and says how to get it where it is not.
4. **Shader Model 6.0 and newer**, which every GPU with a Direct3D 12 driver of the last years has (NVIDIA Maxwell and later, AMD GCN and later, Intel Gen9 and later, Qualcomm's Windows GPUs); kernels of later models (6.2 for 16-bit types) chosen where the device has them. Windows' own Direct3D 12, no Agility SDK, until a feature needs one ([step 6](#steps)).
5. **Every dtype on the device**, float64 and int64 included where the device has them; otherwise as on WebGPU.
6. **Results as on the other GPUs:** within float32 precision of the CPU (`agreement.js`).
7. **No DirectML** (a vendor library, in sustained engineering), no vendor extensions (NVAPI, AGS): one code path for every vendor.
8. **WARP for CI:** the backend's cases run on Windows' software device where there is no GPU, as WebGPU's run on SwiftShader.
9. **Windows on this machine first**, as `"cuda"`: the RTX 3090 and WARP; other GPUs later ([step 6](#steps)).

## Testing

- `tests/cases/directx/` (device, kernels, edge cases) and the shared groups that take a backend (the step, math and precision edge cases, the fallback, the conformance sweep through `tests/cases/conformance/gpu.js`), run by `tests/directx/*.test.js`: on the GPU, and on WARP, which every Windows has.
- What needs no Direct3D: `tests/unit/backends/directx.test.js` (the interfaces' tables against the SDK's method counts, the HLSL builder's sources).
- `tests/categories.js`: the category `directx`, and `COVERS` for `src/backend/directx/`. CI runs it on its Windows runner, on WARP; it skips on Linux and macOS.

## Risks

- **No Node release calls a function at an address yet:** until one has `toFunction`, the backend runs in Deno and Bun only, and Node's users keep `"webgpu"`. Mitigated by writing for the shape of all three and testing on Deno.
- **`toFunction` and `node:ffi` are experimental**, as for `"cuda"`.
- **The gain may be small** where WebGPU already runs the same algorithm on the same Direct3D 12: step 1 measures before anything is built.
- **COM by hand:** a wrong method index or signature crashes the process. Mitigated by tables taken from the SDK's headers, a unit test of their counts, and the debug layer in development.
- **WDDM's 2 s:** a dispatch past it removes the device, as on WebGL and `"cuda"`: long kernels are split.
- **DXC's shipping:** a native DLL per platform where the other backends ship none ([open question 1](#open-questions)).
- **Matrix units are preview** in Direct3D 12 (cooperative vectors, then DirectX Linear Algebra): the advantage over WebGPU that would matter most is not there yet.

## Open questions

1. **Where DXC comes from:** an optional package of the project's (`@gradweaver/dxc`, Microsoft's release DLLs for x64 and Arm64, under DXC's licence); downloaded on first use from DXC's GitHub releases, checked by hash, into a cache (as `npm run dependency` gets the datasets); or the `webgpu` package's copy where it is installed? Proposed: the optional package, with a path option.
2. **The runtime to develop on:** Deno until Node has `toFunction`, or a Node 28 nightly?
3. **Where `"auto"` puts it:** after `"cuda"` (on NVIDIA, CUDA's tensor cores win) and before `"webgpu"` on Windows, if step 5 shows it at least as fast; or after `"webgpu"` until then?
4. **Other vendors' GPUs:** is an AMD, Intel or Qualcomm GPU at hand for step 6?
