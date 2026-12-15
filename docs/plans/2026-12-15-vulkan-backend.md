# Plan: the `"vulkan"` backend

**Status:** in progress: step 1 is done (2026-12-15, [its findings](#step-1-the-device-on-windows-what-was-found)); step 2 is next. The owner chose the native backends the same day: `"cuda"` and `"vulkan"` are planned, `"rocm"`, `"oneapi"`, `"directx"` and `"metal"` are not ([the GPU backends plan](2026-11-27-desktop-gpu-acceleration.md#decisions), decision 15). It is the first of the two, `"cuda"` the second ([decision 11](#decisions)). Linux comes right after Windows ([the Linux plan](2026-12-15-linux-native-backends.md)). The other [decisions](#decisions) stand as proposed until the owner changes them.
**Date:** 2026-12-15
**Related:** [GPU backends and remote resources](2026-11-27-desktop-gpu-acceleration.md) (the approach: our own kernels generated at run time, the driver alone); [the `"cuda"` backend](2026-12-15-cuda-backend.md) (the same way of reaching a driver: FFI, no addon; Windows on this machine first); [webgpu.md](../architecture/webgpu.md) (the WGSL kernels this backend's follow); [backend-features.md](../architecture/backend-features.md).

## Goal

`gw.backend.addResource({ "backend": "vulkan" })` in Node.js trains and runs every model on a GPU of any vendor through Vulkan compute, with the GPU's matrix units where its driver exposes them (`VK_KHR_cooperative_matrix`: NVIDIA's tensor cores, AMD's WMMA, Intel's XMX), with nothing installed but the GPU's driver. It is the native backend for AMD and Intel GPUs, in place of the ROCm and oneAPI backends that were planned; on NVIDIA, `"cuda"` comes first. First on Windows, on this machine's GPU ([decision 9](#decisions)); Linux, Deno and Bun follow on the same code.

**What it adds over `"webgpu"`**, measured on this machine (Dawn in Node, and Vulkan through `vulkaninfo` and the probe below):

| | `"webgpu"` (Dawn on Direct3D 12) | Vulkan |
| --- | --- | --- |
| Matrix units | no | `VK_KHR_cooperative_matrix`, released, on NVIDIA (RTX 20 and later), AMD (RDNA 3 and later) and Intel (Arc) |
| float64, int64 in kernels | no (the losses' float64 sums run on the host) | yes |
| The largest buffer a kernel reads | 2 GiB (`maxBufferSize`: GPT-2 small at a batch of 12 stopped at a 2.47 GB buffer) | 4 GiB a binding (`maxStorageBufferRange`), and any size through buffer device addresses |
| Buffers a kernel reads | 16 | as many as its push constants hold addresses (256 bytes: 32), or descriptors without a small limit |
| float16, subgroups | yes | yes |

Dawn runs on Vulkan too (on Linux, and on Windows where its Vulkan path loads, which it did not here), but WebGPU exposes none of the first four.

Not a goal: Vulkan graphics, Android apps (they would need a JavaScript runtime with FFI on Android), vendor libraries.

## This machine

Checked on 2026-12-15:

| | Found | Needed? |
| --- | --- | --- |
| Vulkan | the loader `vulkan-1.dll` 1.4.357 in `System32`, and `vulkaninfo.exe`, both from the GPU driver | yes, present |
| GPU, driver | NVIDIA GeForce RTX 3090, driver 621.01: Vulkan 1.4.357 | — |
| Its features | `VK_KHR_cooperative_matrix` (and NVIDIA's `VK_NV_cooperative_matrix2`), float64, int64, int16, float16, int8, 8-bit storage, buffer device addresses, timeline semaphores; subgroups of 32; `maxStorageBufferRange` 4,294,967,295; 256 bytes of push constants | — |
| Vulkan SDK | not installed (no validation layers, no `spirv-val`) | no ([below](#what-to-install)) |
| Node.js | 26.13, `node:ffi`: calls the loader's exported functions by name, which is every core function of Vulkan | yes, present |
| A software Vulkan device | none on Windows; Mesa's lavapipe on Linux, which CI installs already (for Dawn) | for CI later |

**A probe** (a scratch script, plain JavaScript through `node:ffi`, nothing installed) did on this machine what the backend's first step needs:

- `vkCreateInstance` (Vulkan 1.3), the physical devices, their properties through `vkGetPhysicalDeviceProperties2` (with the driver's and the subgroups' structures chained) and features through `vkGetPhysicalDeviceFeatures2` (Vulkan 1.2's and the cooperative matrix's chained): the values above;
- `vkCreateDevice` with a compute queue and `VK_KHR_cooperative_matrix` enabled;
- a buffer in host-visible memory, mapped and seen from JavaScript without a copy (`toArrayBuffer`); a command pool and buffer; `vkCmdFillBuffer` of 1 MiB; `vkQueueSubmit` with a fence, polled with `vkGetFenceStatus` (0.29 ms); the values read back right.

**So the machine is supported, and nothing has to be installed to start.** Unlike Direct3D 12 (COM) and like CUDA, Vulkan needs no calls through function pointers for its core, which Node's FFI cannot make yet; only extension functions (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, which lists the matrix shapes a GPU takes) are reached through `vkGetInstanceProcAddr`, and need a runtime that calls function pointers ([below](#vulkan-versions-and-extensions)).

## What to install

| Who | What | Why |
| --- | --- | --- |
| A user of the backend | a GPU driver with Vulkan 1.3 ([decision 3](#decisions)); Node 26.9 or later | the driver compiles our SPIR-V and runs it; `node:ffi` reaches the loader |
| This machine, to build the backend | nothing | |
| This machine, optional | the Vulkan SDK (LunarG): its validation layers, which check every call and report misuse, and `spirv-val` and `spirv-dis`, which check and show the SPIR-V we generate; RenderDoc or Nsight Graphics to capture a step | debugging; never a dependency of the library or its tests |
| Not needed | glslang, DXC, Tint, shaderc or any compiler; Visual Studio | |

## Platforms

Where the backend runs: a JavaScript runtime with FFI (Node 26.9 or later, Deno, Bun), on a system whose GPU driver gives Vulkan 1.3 or later through the system's loader. Browsers and Electron's windows have no Vulkan (`"webgpu"` and WebGL are their GPU); Electron's main process has Node 24.23 in Electron 45, without `node:ffi`, until an Electron bundles Node 26.9 or later.

| | System, runtime | GPUs | State |
| --- | --- | --- | --- |
| **First** | Windows 10 and 11, x64; Node 26.9 or later | this machine's NVIDIA RTX 3090 (Vulkan 1.4, cooperative matrices: checked) | steps 1 to 5 |
| **Later** ([step 7](#steps)) | Windows, x64 | NVIDIA: Maxwell and later on current drivers (cooperative matrices on RTX 20 and later: the owner's GTX 1660 Ti has none); AMD: Polaris (RX 400) and later on Adrenalin (cooperative matrices on RDNA 3, RX 7000, since Adrenalin 23.7.1); Intel: Gen9 and later, Arc (whether Intel's Windows driver exposes cooperative matrices is not confirmed) | when such GPUs are at hand |
| **Next** ([the Linux plan](2026-12-15-linux-native-backends.md), part A) | Linux, x64; Node | Mesa's drivers (RADV for AMD, ANV for Intel, NVK for NVIDIA) and NVIDIA's own; lavapipe (software, Mesa: Vulkan 1.4, float64, no cooperative matrices; checked in WSL), on which CI runs it without a GPU | right after Windows |
| | Deno and Bun, on the systems above | the same | their FFI modules |
| **Possible, not planned** | Windows on Arm (Snapdragon X: Adreno X1 with Vulkan 1.3); Node for Windows arm64 | Qualcomm | no device at hand |
| | macOS on Apple silicon, through KosmicKrisp (Mesa's Vulkan on Metal, conformant to Vulkan 1.4 in 2026, macOS 26), installed by the user | Apple | adds little over `"webgpu"` on Metal: Apple GPUs have no float64; Metal is not planned ([the GPU backends plan](2026-11-27-desktop-gpu-acceleration.md#decisions), decision 15) |
| | WSL2, through Mesa's Dozen (Vulkan on Direct3D 12) | the Windows GPU | not tested; `"cuda"` and `"webgpu"` reach the GPU there more directly |
| **Not** | browsers, Electron's windows | — | no Vulkan: `"webgpu"`, WebGL |
| | Android and iOS apps (React Native and the like) | — | no FFI in their JavaScript runtimes |
| | Electron's main process | — | until it bundles Node 26.9 or later with `node:ffi` |

## Vulkan versions and extensions

- **The floor: Vulkan 1.3** (January 2022), whose core has what the backend uses: timeline semaphores, buffer device addresses, 8- and 16-bit storage, float16 and int8 arithmetic (where the device has them), subgroup size control, synchronization 2. Every GPU of the last years has a driver for it (NVIDIA Maxwell and later on current drivers, AMD GCN 4 and later, Intel Gen9 and later, Qualcomm's Windows GPUs). A device below it is refused by name, with its version and `"webgpu"` as what runs instead.
- **SPIR-V 1.6**, which Vulkan 1.3 takes; a kernel's capabilities (`Float64`, `Int64`, `Float16`, `CooperativeMatrixKHR`, ...) asked only where the device has them.
- **Optional features by query:** `vkEnumerateDeviceExtensionProperties` and the feature structures (core functions) say what a device has; kernels that need a feature (float64, cooperative matrices) say so, and are not chosen where it is missing.
- **Cooperative matrices:** the shapes and types a GPU takes come from `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, an extension function. Where the runtime cannot call function pointers (Node 26: `toFunction` is only in Node 28's nightlies), the backend uses the shapes of a table by vendor and architecture (NVIDIA's 16 × 16 × 16 of float16 into float32, AMD's and Intel's by their documentation), checked by compiling a pipeline at device creation; Deno and Bun query the driver.
- **The loader's version** (`vkEnumerateInstanceVersion`) and the device's (`apiVersion`) are both checked; the instance asks for 1.3.

## How it is built

### Reaching Vulkan: FFI, no addon

`src/backend/vulkan/driver/`: the runtime's FFI behind one shape, as `"cuda"`'s: `node:ffi` now, `Deno.dlopen` and `bun:ffi` later; the core functions by name from the loader (`vulkan-1.dll`, `libvulkan.so.1`); structures written into `ArrayBuffer`s by tables of their layouts (offsets and `sType`s from the Vulkan headers), with `pNext` chains of addresses (`getRawPointer`). Handles are bigints; results are `VkResult`, mapped to errors. No callbacks: fences and timeline semaphores are polled between tasks.

### The device

`src/backend/vulkan/device/`, after WebGPU's (`backend/interface.js`):

- **Physical devices** listed and chosen by `device` (index or name); a software device (lavapipe, `VK_PHYSICAL_DEVICE_TYPE_CPU`) is passed over by `"auto"` and used by the tests.
- **A device with one compute queue;** a command buffer a submit; a timeline semaphore that each submit signals, polled.
- **Memory:** blocks of device-local memory, each holding many buffers (an allocator of our own, as AMD's VMA does), host-visible blocks for transfers, mapped once; `VK_ERROR_OUT_OF_DEVICE_MEMORY` is `OutOfMemoryError`; `addResource({ memory })` as on the other GPUs.
- **Binding by address:** a kernel's buffers as 64-bit device addresses in its push constants (`PhysicalStorageBuffer64`), with its sizes, so a kernel needs no descriptor sets, a batch size is a parameter and compiles nothing, and a buffer may pass 4 GiB. `maxBindings` is what the push constants hold.
- **Assignments in place** (`inPlace: true`).
- **Every dtype on the device**, float64 and int64 too where the device has them; float16 and the narrow dtypes as on WebGPU.
- **A lost device** (`VK_ERROR_DEVICE_LOST`, also a dispatch past Windows' 2 s) is lost: every call a `ResourceLostError`, the resource added again.
- **The probe** (`gpu/probe.js`) runs as on the other GPUs.
- **Pipelines** kept by the device by their SPIR-V; a `VkPipelineCache` saved to disk if first runs ask for it.

### Kernels: SPIR-V generated at run time

`src/backend/vulkan/spirv/`: a builder of SPIR-V in JavaScript. SPIR-V is a binary list of 32-bit words, documented in full, so it is written directly, without a compiler: types and constants declared once, functions of blocks of instructions in SSA form, structured control flow (loops and branches with their merge blocks), the capabilities and the memory model.

- **The dialect:** loads and stores of every dtype through physical addresses, the math functions of `gpu/math.js` (as WGSL's, so that results agree as on WebGPU), the rounding to narrow dtypes of `gpu/formats.js`, subgroup operations (`OpGroupNonUniform...`), workgroup memory and barriers.
- **The element-wise emitter:** an `EXPRESSION` table for SPIR-V beside the others (AGENTS.md: a new element-wise op needs an entry in each), and the generator of fused groups.
- **The ops**, in the order WebGPU's came, with WebGPU's kernels as their model; then products and convolutions on cooperative matrices (`OpCooperativeMatrixMulAddKHR`) where the device has them.
- **Checking:** `spirv-val` validates every kernel's SPIR-V in a test where the Vulkan SDK is installed, and skips where it is not; the driver's pipeline creation checks it everywhere.
- **With `"cuda"`:** PTX and SPIR-V are both low-level and in SSA-like form, so the two builders may share a kernel description ([open question 1](#open-questions)).

## Steps

Each step ends with its findings written here, its tests, `npm run features`, a rebuild where `src/` changed, and a commit.

1. **The device, on Windows.** First, before anything else is built, a compute shader of SPIR-V written by hand (a few dozen words: a buffer address in push constants, each invocation writing its element) dispatched on this machine's GPU and read back: SPIR-V is this plan's largest risk, and the probe stopped short of it. Then the FFI module and the structure tables; instance, physical devices, device, memory, transfers, submits, timeline semaphores, a lost device, the probe. A test category `vulkan` (`tests/vulkan/`, cases in `tests/cases/vulkan/`), skipped without a Vulkan device; unit tests in Node of what needs no GPU (the structures' layouts against the headers' sizes). **Done when** tensors go to the device and back in every dtype, in Node on this machine.
2. **SPIR-V and element-wise ops.** The builder, its math and rounding; the `EXPRESSION` table, fused groups; the conformance sweep's element-wise cases. **Done when** every element-wise op agrees in every dtype, float64 included.
3. **Every op, correct.** The kernels ported from WGSL, float64 versions where WebGPU has none; the conformance sweep; the GPU cases that train models (`tests/cases/webgpu/training.js` and `tests/helpers/`). **Done when** the sweep passes and the benchmarks' models and the large networks train as on the CPU, with no float64 on the host and no 2 GiB limit.
4. **Fast.** Products and convolutions on cooperative matrices, subgroups, tiles tuned per GPU; `bench:compare` and `large.mjs` get `"vulkan"`. **Done when** it is faster than `"webgpu"` on every benchmark on this machine, and how it stands against `"cuda"` on the same GPU is written here.
5. **Users.** `"auto"` takes it after `"cuda"` and before `"webgpu"` where it is faster ([open question 3](#open-questions)); `addResource({ "backend": "vulkan" })` in the README and an example; the README's tables, the website's backends and Ops pages, `backend-features.md`, `docs/architecture/vulkan.md`. **Done when** the steps above are done; the plan moves to `done/` after step 7, or with it left to a plan of its own.
6. **Linux, right after Windows:** [the Linux plan](2026-12-15-linux-native-backends.md), part A (`libvulkan.so.1`; every case on lavapipe in WSL and on CI; a real GPU under a native Linux).
7. **Later, each when its machine is there:** the owner's GTX 1660 Ti (Turing without tensor cores: no cooperative matrices, the plain kernels); AMD and Intel GPUs; Deno and Bun (their FFI modules, which also query the matrix shapes).

### Step 1, the device on Windows: what was found

Done on 2026-12-15, on this machine (the RTX 3090, NVIDIA's driver 621.01, Vulkan 1.4; Node 26.13).

- **The hand-written shader first:** a compute shader of 204 words of SPIR-V, its buffer's address in its push constants, compiled in 85 ms and run over 2^20 invocations in 0.44 ms, its values right. SPIR-V written directly works; the builder (`spirv/module.js`) writes the probe's shader now.
- **`node:ffi`:** the loader exports every function used, so all are opened by name with one `dlopen`; a handle passes as a `uint64`, a pointer as a typed array or an address (a bigint). It is reached by `process.getBuiltinModule("node:ffi")`, which a bundler leaves alone; where there is none (Node 24, a browser) the backend says why and `isAvailable()` resolves to false. Node prints an ExperimentalWarning when it loads, once. Memory passed to Vulkan is always an `ArrayBuffer` of its own (`owned()`, `Structure`), never a small typed array that the garbage collector may keep in its heap and move.
- **Structures from tables:** `driver/structures.js` lists each structure's members as the header does, and `layouts.js` computes the offsets by C's rules; the sizes and the offsets the backend uses are tested against the header's (`tests/unit/backends/vulkan-driver.test.js`), and the driver's own answers (work group counts of 2147483647, 65535 and 65535; a timestamp period of 1) confirm them.
- **Memory in blocks:** a buffer is a range of a block (64 MiB, a larger buffer a block of its own) with one `VkBuffer` over the block, so a buffer costs no Vulkan object, and a kernel gets its address (the block's and the offset). Ranges start at multiples of 256 bytes. Device memory avoids the host-visible type (this GPU has resizable BAR: all of its 24 GB is also host-visible, kept for later); uploads go through uncached host memory, reads through cached.
- **Ordering:** every command is preceded by a full memory barrier, so a freed range can be given out again at once (later work is ordered after earlier), across submits too; staging memory is given back once its submit's value is reached on a timeline semaphore, which is polled between tasks (each turn of the event loop for the first 20 ms of a wait, then each millisecond). Finer barriers come with step 4.
- **Every dtype on the device:** each dtype is held in its own width where the device was opened with the feature (`float64`, `float16`, `int16`, `int8`: 8- and 16-bit storage with the arithmetic), else as WebGPU holds it; float64 and the packed floats that float32 does not hold (`float24_e8m15`) in float64. `options.features` opens a device without them, which the tests use for the widened layouts.
- **Speed of transfers:** 200 MB to the GPU and back in 72 ms (through staging memory, with a copy on each side).
- **The probe** passes on the RTX 3090 in about 45 ms, with `SignedZeroInfNanPreserve` (the device has it for 16, 32 and 64 bits); without it, the arithmetic still passes.
- **A model on the resource** compiles only with `compile.fallback` (every op is "kernel-missing"), and then predicts exactly as the CPU, its outputs on the resource where its inputs were.
- **Not done in this step:** a lost device is handled (`VK_ERROR_DEVICE_LOST` from a submit or the semaphore makes the device lost, and every call a `ResourceLostError`) but untested, as nothing yet runs long enough to lose one; `spirv-val` is not installed here (the Vulkan SDK, or `spirv-tools` in WSL, needs an administrator), so its test skips; a pipeline cache on disk is left to step 4.
- **`npm run dependency`** checks for a Vulkan device (the part `--gpu`) and the `vulkan` test category skips without one, strict runs too, until CI has a Node with `node:ffi` ([the Linux plan](2026-12-15-linux-native-backends.md), part A).

## Decisions

Proposed; each is the owner's to change.

1. **Vulkan through FFI, no addon**, as `"cuda"`: the backend is JavaScript alone. The loader exports every core function, so Node's FFI reaches it now (26.9 or later, where `node:ffi` needs no flag); extension functions through function pointers where the runtime can call them.
2. **SPIR-V written by us**, no shader compiler: SPIR-V is a documented binary format that the driver compiles, as PTX is for CUDA; GLSL or HLSL would need glslang or DXC shipped (native libraries per platform).
3. **Vulkan 1.3 and newer.**
4. **Buffers by device address**, in push constants, not descriptor sets: no binding limits to split groups at, no descriptor management, buffers past 4 GiB.
5. **Matrix units through `VK_KHR_cooperative_matrix`** where the driver exposes it; the same results within float32 precision where it does not.
6. **Every dtype on the device**, float64 and int64 included where the device has them.
7. **Results as on the other GPUs:** within float32 precision of the CPU (`agreement.js`).
8. **No vendor libraries, no vendor extensions** but those that the KHR ones do not cover, each optional.
9. **Windows on this machine first**, as `"cuda"`: the RTX 3090; Linux right after it ([step 6](#steps), [the Linux plan](2026-12-15-linux-native-backends.md)), other GPUs later ([step 7](#steps)).
10. **It is the native backend for AMD and Intel**, in place of `"rocm"` and `"oneapi"`, which are not planned ([the GPU backends plan](2026-11-27-desktop-gpu-acceleration.md#decisions)).
11. **First of the native backends** (the owner, 2026-12-15): Vulkan is the native backend of the desktop, for every vendor's GPU; `"cuda"` is the extra one, for what NVIDIA alone has, and starts after this one. Also: Vulkan runs on CI on lavapipe (once Linux comes), CUDA nowhere without an NVIDIA GPU.

## Testing

- `tests/cases/vulkan/` (device, kernels, edge cases) and the shared groups that take a backend (the step, math and precision edge cases, the fallback, the conformance sweep through `tests/cases/conformance/gpu.js`), run by `tests/vulkan/*.test.js` in Node.
- What needs no GPU in `tests/unit/backends/vulkan.test.js`: the structures' layouts, the SPIR-V builder's words (with `spirv-val` where installed).
- `tests/categories.js`: the category `vulkan`, and `COVERS` for `src/backend/vulkan/`. CI has no GPU; once Linux comes it runs on lavapipe there.

## Risks

- **SPIR-V by hand:** a wrong word fails the pipeline's creation, or worse, computes wrongly on one vendor's compiler. Mitigated by `spirv-val`, the validation layers in development, and the conformance sweep on every GPU at hand.
- **Drivers differ:** Vulkan compute is the same API on every vendor, but compilers, subgroup sizes (32 on NVIDIA, 32 or 64 on AMD, 8 to 32 on Intel) and matrix shapes differ; kernels take them from the device, and step 7's GPUs test them.
- **`node:ffi` is experimental**, as for `"cuda"`; and the matrix shapes need function pointers on Node until it has `toFunction` (the table above until then).
- **Matching `"cuda"` on NVIDIA:** cooperative matrices reach the same tensor cores, but CUDA's own instructions (`cp.async`, `mma.sync` shapes) may stay faster; `"auto"` prefers `"cuda"` on NVIDIA.
- **WDDM's 2 s**, as on every GPU backend on Windows: long kernels are split.
- **Two native backends' kernels to keep** beside WGSL and GLSL: every new op needs a SPIR-V version and a PTX one ([open question 1](#open-questions) would share them).

## Open questions

1. **One kernel description for `"cuda"` and `"vulkan"`?** Both are low-level targets in SSA-like form; a description of kernels (loops, tiles, loads, stores, math, matrix operations) with an emitter for PTX and one for SPIR-V would write each kernel once. This plan's SPIR-V builder comes first: built so that a PTX emitter can be added beside it, and decided when `"cuda"` starts.
2. **AMD and Intel GPUs** for step 7: which are at hand, and when?
3. **Where `"auto"` puts it:** after `"cuda"` (on NVIDIA) and before `"webgpu"` where step 4 shows it faster; or after `"webgpu"` until then?
