# Plan: the `"vulkan"` backend

**Status:** in progress: steps 1 to 5 are done (2026-12-15, the findings of [step 1](#step-1-the-device-on-windows-what-was-found), [step 2](#step-2-spir-v-and-element-wise-ops-what-was-found), [step 3](#step-3-every-op-correct-what-was-found), [step 4](#step-4-fast-what-was-found) and [step 5](#step-5-users-what-was-found)): `"vulkan"` is offered on Windows, and `"auto"` takes it on NVIDIA's GPUs ([decision 13](#decisions)). Step 6, Linux, is done in software ([what was found](#step-6-linux-what-was-found)): every case passes on Mesa's lavapipe, in WSL and on CI (a job of every run since 2026-12-26, passing from its third run on); a GPU under Linux waits for a native Linux. Of step 7, Deno and Bun are done (2026-12-16, [what was found](#step-7-runtimes-and-gpus-what-was-found-so-far)); the other GPUs come with their machines, and with them the query of the matrix shapes a GPU takes. The owner chose the native backends the same day: `"cuda"` and `"vulkan"` are planned, `"rocm"`, `"oneapi"`, `"directx"` and `"metal"` are not ([the GPU backends plan](2026-11-27-desktop-gpu-acceleration.md#decisions), decision 15). It is the first of the two, `"cuda"` the second ([decision 11](#decisions)). Linux comes right after Windows ([the Linux plan](2026-12-15-linux-native-backends.md)). The other [decisions](#decisions) stand as proposed until the owner changes them.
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

### Kernels: WGSL, compiled to SPIR-V at run time

The kernels are written in WGSL, as the GPU backends already write theirs, and a compiler of the backend's own turns them into SPIR-V ([decision 12](#decisions), from step 2): `src/backend/vulkan/wgsl/` reads the WGSL that the backends write, with what Vulkan adds (the widths f64, i64, u64, i8, u8, i16 and u16; a storage buffer reached by the address its binding's slot of the push constants holds), and writes it with the builder of `src/backend/vulkan/spirv/`, so `"webgpu"`'s helpers and shaders serve as they are. The builder, as first planned:

`src/backend/vulkan/spirv/`: a builder of SPIR-V in JavaScript. SPIR-V is a binary list of 32-bit words, documented in full, so it is written directly, without a compiler: types and constants declared once, functions of blocks of instructions in SSA form, structured control flow (loops and branches with their merge blocks), the capabilities and the memory model.

- **The dialect:** loads and stores of every dtype through physical addresses, the math functions of `gpu/math.js` (as WGSL's, so that results agree as on WebGPU), the rounding to narrow dtypes of `gpu/formats.js`, subgroup operations (`OpGroupNonUniform...`), workgroup memory and barriers.
- **The element-wise emitter:** an `EXPRESSION` table beside the others (AGENTS.md: a new element-wise op needs an entry in each), its expressions WGSL as WebGPU's are, with float64's; and the generator of fused groups.
- **The ops**, in the order WebGPU's came, WebGPU's shaders compiled as they are where they serve (float64 versions where WebGPU has none); then products and convolutions on cooperative matrices (`OpCooperativeMatrixMulAddKHR`) where the device has them.
- **Checking:** `spirv-val` validates every kernel's SPIR-V in a test where the Vulkan SDK is installed, and skips where it is not; the driver's pipeline creation checks it everywhere.
- **With `"cuda"`:** the compiler's front end (reading, types, folding) could write PTX as well as SPIR-V, so one WGSL kernel would serve both ([open question 1](#open-questions)).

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

### Step 2, SPIR-V and element-wise ops: what was found

Done on 2026-12-15, on the same machine. **Every element-wise op agrees in every dtype, float64 included**: the conformance sweep of the 53 element-wise ops (the 35 that have kernels, and the composite ones, lowered to them or kept), 106 tests with the device as opened and opened without its optional features (widened as on WebGPU, float64 on the host), in 17 s.

- **A compiler of WGSL, not a builder's calls** ([decision 12](#decisions)): porting WebGPU's helpers (exp, log and division at their limits, pow, sin and cos with the exact reduction, erf, the rounding to narrow floats and codebooks: some 650 lines of WGSL) into calls of a builder would have written each again, to drift apart; and step 3's 25 shaders the same. `src/backend/vulkan/wgsl/` (15 files, about 2,600 lines) reads the WGSL the backends write (functions, `let`, `var`, `const`, `if`, `for`, `while`, `loop` with `continuing` and `break if`, `switch`, vectors and swizzles, arrays in private memory, built-ins, `bitcast`), folds constants exactly (abstract integers as bigints), and writes SPIR-V in structured form (selections and loops with their merge and continue blocks). Every helper of WebGPU's compiles as it is, so results agree with `"webgpu"`'s by construction; the element-wise kernels are WGSL from a table of the backend's own, which shares WebGPU's helpers and adds float64's.
- **Where SPIR-V leaves open what WGSL defines**, the compiler writes WGSL's meaning: an integer divided by 0 is the dividend (its remainder 0), and the most negative by -1; a shift counts modulo the width; a float converted to an integer saturates at the largest float the type holds (as Dawn's compiler does: `i32(3e9)` is 2147483520), NaN as 0; `&&` and `||` stay short (a branch and a phi) where the right side reads memory or calls a function, so a guard before an index holds.
- **NVIDIA's driver (621.01) calculates `OpSRem` and `OpSMod` as unsigned remainders**: -1 rem 3 gave 0, which is (2^32 - 1) mod 3. `OpSDiv` is right, so a signed remainder is written as a - (a / b) b, exact for every pair (the safe divisor is 1 where WGSL's remainder is 0).
- **Float controls on the RTX 3090:** NaN, the infinities and -0 kept (`SignedZeroInfNanPreserve`) and rounding to nearest even (`RoundingModeRTE`) for 16, 32 and 64 bits, which the compiler asks for; subnormal numbers kept (`DenormPreserve`) only for 16. So float32 and float64 subnormals are flushed: a float32 subnormal converted to float64 became 0, which a float64 op's float32 operand met (1e-40 / 1e-40 was Infinity), so the widening builds a subnormal from its bits; float64's own subnormals are read from their bits where a function needs them (log), and the agreement's flushed reference covers the rest, as for float32.
- **float64's math:** GLSL.std.450 has exp, log, pow, sin, cos and tanh in 16 and 32 bits only, so `kernels/math64.js` calculates them in WGSL of f64 (exp and log with ln 2 in two parts, Taylor's series beyond float64's precision on their ranges, erf as the host's fdlibm, the floored remainder as WebGPU's exact loop, pow as WebGPU's powF32 decides its cases), within 1e-12 of JavaScript's `Math` across float64's range (`tests/cases/vulkan/compiler.js`). sin and cos of the largest numbers (1e300) reduce by Payne and Hanek's method on 32-bit limbs in 64-bit integers, with 1,216 bits of 2/pi computed from Machin's formula in bigints, which the unit tests hold to gpu/trig.js's first 264 bits.
- **A float64 cast to a narrow float** that saturates (bfloat16, fp8_e5m2) is clamped to float32's range first: through float32 alone 1e300 became Infinity, where the host saturates.
- **An invalid module can crash the process**, not fail: the first kernel's entry point declared its built-in as a parameter, and pipeline creation ended the process (a segmentation fault). The unit tests compile every helper and the emitter's kernel of every op in 14 dtypes (293 kernels) without a GPU, and `spirv-val` checks them where it is installed; it is not here yet, as in step 1.
- **Speed:** the compiler takes 1 to 11 ms a kernel (WebGPU's sin and cos, 6,975 words, the most), the driver 9 to 25 ms a pipeline; a fused mul, add and tanh of 16M floats with the read back takes 18 ms, most of it the read of 64 MB. Kernels are compiled for each batch size, as WebGPU's were before its shaders took sizes as parameters (step 4).

### Step 3, every op, correct: what was found

Done on 2026-12-15, on the same machine. **The sweep passes, and the benchmarks' models and the large networks train as on the CPU, with no float64 on the host and no 2 GiB limit.**

- **WebGPU's shaders, compiled:** the kernels of the ops that are not element-wise are `"webgpu"`'s, its shaders (`src/backend/webgpu/shaders/`) built with this backend's Shader (`kernels/shader.js`, which the device's target names: the generators build through `shaderFor(target)`), and its list of kernels (`src/backend/webgpu/kernels/list.js`, with their costs and limits) registered for both backends, each with its own helpers. So a kernel that `"webgpu"` gains, `"vulkan"` gains too (AGENTS.md now says to write them for this backend's dtypes). What they needed of their own: float64's -Infinity and NaN in the reductions and argMax's NaN test (they wrote float32's bits), resample's float32 taps widened, indices of 8 and 16 bits read with `shader.load()` (here they are held in their own widths; flip, roll, pad and conv3d pick with int16), and attention's masks bound as the device holds bools (8 bits here); and of the compiler, a vector constructor of one scalar, a storage buffer of one value (dropout's constants) and a private variable typed by its initializer.
- **The sweep:** every op of the registry that has cases (114) agrees in every dtype it takes, on the device as opened and opened without its optional features (`tests/vulkan/vulkan-conformance.test.js`, 228 tests). Of the ops' float64 builds, nothing runs on the host but `dim`, which shapes give.
- **Training:** the 43 cases of `tests/cases/webgpu/training.js` run on `"vulkan"` too (`tests/vulkan/vulkan-training.test.js`; `checks.js`'s `gpuBackend` names the backend they add); three of them said that float64 runs on the host, and now ask whether the GPU holds it. MNIST and a Transformer on Tiny Shakespeare train in `tests/datasets/` on each GPU backend there is.
- **A metric's float64 sums**, which only the host held on WebGPU, would live on this GPU, and the host, which reads a metric after every batch, then waited for it a second time each step. Placement now updates a small accumulator (a variable that only its own update reads) on the host where its inputs from the device are small, read back with the step's results (`src/core/compiler/placement.js`), and a step's turn ends at its submit when the host work after it reads such variables (`turnEndOf()`): one wait a step again, and steps in flight follow each other, as on WebGPU, whose placements stay as they were.
- **The benchmarks' models** (`npm run bench -- --backend js,webgpu,vulkan --threads 8`, 100 steps) reach the CPU's results: the same accuracy on MNIST, Fashion-MNIST, CIFAR-100, Tiny Shakespeare and the same error on California housing; CIFAR-10's MLP 30.2% against the CPU's 30.9% and its CNN 42.3% against 41.8% (WebGPU's 40.9%), float32 drifting over 100 steps. Already faster than `"webgpu"` on all but Shakespeare (ms a step, `"vulkan"` and `"webgpu"`): mnist 0.71 and 0.85, mnist-cnn 0.94 and 5.04, cifar10 1.02 and 3.68, cifar10-cnn 1.40 and 1.76, cifar100 0.99 and 3.41, california-housing 0.32 and 0.50, shakespeare 2.49 and 2.43.
- **The large networks:** ResNet-50 and GPT-2 small train two steps from the same weights on `"wasm"` and `"vulkan"` alike (GPT-2's losses equal to every digit printed, 11.1288 and 10.3836; ResNet-50's first 7.94866 against 7.94867), and at the GPU's batch sizes (`tests/bench/large/large.mjs`): ResNet-50 with 16 images, 3 GB planned, 130 ms a step (`"webgpu"`: 110 ms); GPT-2 with 4 sequences of 1,024 tokens, 8 GB planned, 350 ms a step (`"webgpu"`: 418 ms). A value of 2.5 GiB, past WebGPU's 2 GiB a binding, is made, calculated on and summed (`tests/cases/vulkan/elementwise.js`).
- **The first step compiles:** about 6 s for each large network (hundreds of pipelines, each compiled by our compiler in a few milliseconds and by the driver in 10 to 25), as long as on `"webgpu"`; and each batch size compiles its own, since WebGPU's sources that read their sizes from parameters write float literals that f64 does not meet. Both are step 4's: a pipeline cache, and sizes as push constants.

### Step 4, fast: what was found

Done on 2026-12-15, on the same machine. **Faster than `"webgpu"` on every benchmark here**, in milliseconds, `"vulkan"` and `"webgpu"`:

| Benchmark | Training step | Prediction, batch 1 | Prediction, the benchmark's batch |
| --- | ---: | ---: | ---: |
| `mnist` | 0.56 and 0.80 | 0.106 and 0.157 | 0.138 and 0.203 |
| `mnist-cnn` | 0.81 and 0.87 | 0.151 and 0.204 | 0.306 and 0.415 |
| `fashion-mnist` | 0.54 and 0.68 | 0.112 and 0.145 | 0.145 and 0.219 |
| `cifar10` | 1.02 and 1.12 | 0.129 and 0.212 | 0.297 and 0.385 |
| `cifar10-cnn` | 1.30 and 1.33 | 0.158 and 0.227 | 0.534 and 0.640 |
| `cifar100` | 0.98 and 1.16 | 0.130 and 0.202 | 0.324 and 0.439 |
| `california-housing` | 0.28 and 0.44 | 0.110 and 0.158 | 0.100 and 0.162 |
| `shakespeare` | 2.19 and 2.25 | 0.364 and 0.414 | 1.018 and 1.417 |

The training steps are `train.mjs`'s (`--runs 3`), the predictions `inference.mjs`'s (a batch from host memory to scores in host memory). Accuracies and errors are the same. The CIFAR-10 CNN's step gains the least, 1.30 to 1.39 ms against 1.31 to 1.47 in six runs of both side by side (the GPU's clocks moved between runs), level in one (`compare.mjs`, 1.31 and 1.31): it is the GPU's work, in kernels the two share, and its largest, the image gradient of its second convolution (32,768 × 32 results, each a sum of 576 products: 0.26 ms), runs at 40% of the speed of that convolution's forward product on both. Neither carrying what barriers wait for across submits nor making every dispatch wait changed it. The large networks (`large.mjs`, `--runs 5`): ResNet-50 at a batch of 16, 89.2 and 92.4 ms a training step, 16.3 and 16.8 a prediction, its first step 2.7 s and 4.4; GPT-2 small at 4 sequences of 1,024 tokens, 326.7 and 333.9 ms a training step, 246.7 and 280.3 a prediction, its first step 6.0 s and 6.7.

- **What a dispatch costs the host** decides these small models: a step is tens to hundreds of dispatches (the CIFAR-10 CNN's 58), most of a few microseconds of GPU each. Recording one costs about 3 µs now: a pipeline bound only when it changes; a kernel's push constants and the ranges of memory it touches made once for each set of buffers and kept (`dispatcherOf()`, `kernels/helpers.js`); every structure handed to Vulkan by its address, which `node:ffi` passes on its fast path (a barrier's call 0.57 µs, push constants' 0.2).
- **Barriers by hazards** (`device/hazards.js`), in place of a full barrier before every command (step 1): a command waits for those before it only where it reads memory that one wrote, or writes memory that one read or wrote, by the byte ranges each touches, Dawn's rule for WebGPU; so small dispatches run side by side (Shakespeare's step 7% faster). A large dispatch (128 workgroups or more) still runs alone: two that fill the GPU only compete for its memory (side by side, ResNet-50's step was 4% slower).
- **Float controls:** `RoundingModeRTE` made NVIDIA's driver take a slow path (a loop of a division and a square root took 8 times as long), and is no longer asked for, GPUs rounding to nearest anyway. Without it the driver fused multiplications into the additions after them, one rounding for two, which broke `mod` (its a - b * floor(a / b)) and the masked rows of attention's dropout gradient: float `+`, `-` and `*` are now `NoContraction`, each rounded as on the host. That slowed the convolutions, whose tiled products' sums now call `fma()` themselves (`tiled.js`, for `"webgpu"` too), as fast as before.
- **Tiles for this backend** (`device/target.js`): the tiled products make their blocks for 64 workgroups, not WebGPU's 256, since a dispatch costs less here (Shakespeare's step 7% faster), and split their sums for 256 (for fewer, the CIFAR-10 CNN's step was 15% slower). Where workgroup memory holds tiles of 128 (33 KB of f64), an invocation computes a block of 8 × 8 results, its rows as two vec4s, interleaved in workgroup memory, for products that still make four times as many workgroups with it (a product of 4096 × 768 × 3072 4% faster, of 4096 × 768 × 768 15% slower), and never for split products (ResNet-50's split convolutions 45% slower with them).
- **Reading large results:** a dedicated block of staging memory let go of (the largest) is kept for the next transfer it fits, if at most twice its size: GPT-2's 823 MB of scores came back in about 160 ms rather than 255. That read is most of GPT-2's prediction: the GPU's work is 78 ms of its 245.
- **Timing:** each dispatch's GPU time, by timestamps in a query pool of each submit (`device/timestamps.js`, where `device.timing` asks for it): `tests/bench/kernels/webgpu-profile.mjs --backend vulkan` gives it per step and per kernel as on WebGPU. It found the split convolutions above.
- **Against `"cuda"` on the same GPU,** before it exists: PyTorch 2.14.1 with CUDA 13.0, whose cuBLAS and cuDNN a backend of our own kernels has to match. Training (`compare.mjs`, TF32 off): `"vulkan"` takes 0.24 to 0.71 times PyTorch's time a step on all eight benchmarks (mnist 0.55 ms and 1.14, shakespeare 2.22 and 4.37, the CIFAR-10 CNN 1.31 and 1.84), as eager PyTorch launches every op from Python. Prediction (`inference.mjs`): faster than PyTorch on six of eight at batch 1 (PyTorch is 6 and 10% faster on mnist and fashion-mnist) and on six at the benchmark's batch (level on cifar10, 18% faster on cifar100); ONNX Runtime on CUDA, which runs PyTorch's models as compiled graphs, is the fastest in 13 of the 16, at 0.49 to 0.89 times our time there (slower on fashion-mnist at its batch, level on the CIFAR-10 CNN and Shakespeare at batch 1). The large networks (`large_reference.py`) are where the GPU's arithmetic decides, and there cuBLAS and cuDNN lead: ResNet-50 36.4 ms a step and 11.4 a prediction, its convolutions in TF32 as PyTorch's default is (43.5 and 13.6 in float32), against our 89.2 and 16.3, so 2.1 times PyTorch's float32 step; GPT-2 small 197.4 ms a step and 60.8 a prediction against 326.7 and 246.7, so 1.65 times its step, and of our prediction the GPU's work is 78 ms (1.3 times PyTorch's whole call), the rest the read of the 823 MB of scores into host memory, which PyTorch's call leaves on the GPU. So `"cuda"` has its products and convolutions to win: a step of a large network takes about twice cuBLAS's and cuDNN's time here.
- **Not done in this step:** cooperative matrices, which this driver has (`VK_KHR_cooperative_matrix`), take inputs of 16 bits or fewer on NVIDIA's GPUs as NVIDIA documents them, not float32 (the driver's own list is behind an extension function that `node:ffi` cannot call yet, [risks](#risks)): a float32 model's products would leave its precision ([decision 7](#decisions)); they serve float16 and quantized models, none of the benchmarks. Subgroup operations were not tried. A pipeline cache on disk and sizes as push constants (steps 1 and 3) neither: the first step compiles in less time than on `"webgpu"` already, and each batch size still compiles its own kernels. *Since (2026-12-16):* the products, convolutions and attention of bfloat16 and float16 run on the matrix units ([the faster-than-PyTorch plan](done/2026-12-16-faster-than-pytorch.md#steps), step 4; `kernels/matrix-template.js`), in the shape of NVIDIA's GPUs, without the driver's list ([step 7](#step-7-runtimes-and-gpus-what-was-found-so-far)); a float32 model's products still do not.

### Step 5, users: what was found

Done on 2026-12-15. **`"vulkan"` is offered to users**, on Windows in Node.js 26.9 or later.

- **`"auto"` takes it** before `"webgpu"` where the GPU it would open, the first listed, is NVIDIA's and not a CPU (`takenByAuto()` in `device/instance.js`, [decision 13](#decisions)); on other GPUs it passes over it as before. Asking loads `node:ffi`, so `"auto"` in Node 26.9 or later prints Node's `ExperimentalWarning` once, whichever backend it takes.
- **What users read:** the README (Getting started, the backends and platforms tables), the examples (`04-backends.mjs` trains on two GPUs with `"vulkan"` and its `device`, which the planned `"cuda"` stood in for; the platform examples' notes on `"auto"`), the website (the backends, Ops and training pages, the deploying lesson, the home page's table), the declarations' comments and `docs/architecture/api.md`.
- **`backend-features.md`:** `"vulkan"` is in its generated tables (every op a kernel, in every dtype it holds, so no label on the website's Ops pages) and its capability table, and has its "What is missing". How it is built is in `docs/architecture/vulkan.md`.
- **A bug found on the way:** `fromPixels()` onto a `"vulkan"` resource threw a `TypeError` of a missing property (the device reads no images itself); it now reads them on the host and copies the tensor there (`tests/cases/vulkan/tensors.js`).
- **Tests:** where `"auto"` takes the backend, without a GPU (`vulkan-driver.test.js`) and on this one (`tests/cases/vulkan/device.js`); the tests that expected `"webgpu"` or `"wasm"` of `"auto"` in Node now expect `"vulkan"` where it takes it, and the probe's case that `"auto"` passes over a refused device lets it try `"vulkan"` first.

### Step 6, Linux: what was found

Done on 2026-12-15, in software: [part A of the Linux plan](2026-12-15-linux-native-backends.md#part-a-what-was-found) has the details. The backend runs on Linux unchanged but for messages; every case passes on lavapipe in WSL (290, one skipping for lavapipe's 2 GiB buffers); CI runs the category on Node 26 and lavapipe (set up that day; run since 2026-12-26, a job of its own, passing from its third run on). lavapipe's `RoundEven` of f64 rounds some halves wrongly, so the compiler calculates f64's `round()` from `floor()`; and `spirv-val` finds all 15,236 SPIR-V modules of the category valid. A GPU under a native Linux is not tested yet.

### Step 7, runtimes and GPUs: what was found so far

**Deno and Bun**, done on 2026-12-16 on this machine (Deno 2.9.9, Bun 1.4.5):

- **The runtime's FFI** (`src/backend/gpu/ffi.js`): Node's `node:ffi`, called directly as before; Deno's `Deno.dlopen` and Bun's `bun:ffi`, their functions wrapped to take what Node's take (a pointer is a pointer-sized integer to Deno, whose pointer type takes only its own pointer objects, and a number to Bun) and to give 64-bit results as bigints. Nothing else of the backend changed.
- **Deno's permission:** its FFI needs `--allow-ffi`. Without it, Deno would prompt the user when a library is opened, and `"auto"` asks every backend: the backend asks Deno's permission state first (`Deno.permissions.querySync()`, which never prompts) and, where FFI is not granted, is not available, with the flag to add as the reason. The platform example on Deno, run without permissions, still takes `"webgpu"`.
- **Tests:** the groups of cases of the device, tensors, the compiler, element-wise work and products pass in both (20 cases; `tests/vulkan/vulkan-runtimes.test.js` runs them through `vulkan-runtime.mjs`, a runner without a test runner, and fails in a strict run where a runtime is missing, as CI has both).
- **Speed** (`train.mjs`, one run): MNIST, the CIFAR-10 CNN and Shakespeare take 0.69, 1.40 and 2.24 ms a step in Deno, as in Node (0.69, 1.39, 2.23); in Bun 0.86, 1.42 and 2.29: the most host-bound, MNIST, 25% slower, from Bun's calls through the wrapper.
- **Not done:** the query of the matrix shapes a GPU takes (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, an extension function: Deno's `UnsafeFnPointer` and Bun's `CFunction` could call it, `node:ffi` not yet). The matrix units have been in use without it since 2026-12-16 ([step 4](#step-4-fast-what-was-found)): their kernels take NVIDIA's shape (matrices of 16 × 16, subgroups of 32), and a device without subgroups of 32 that shuffle is not given them (`featuresOf()` in `device/properties.js`). Other vendors' GPUs need the query, or the table by vendor of the [risks](#risks), and kernels for their shapes where those differ.

**The GPUs** of this step (the GTX 1660 Ti, AMD's, Intel's) wait for their machines.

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
12. **Kernels written in WGSL, compiled by a compiler of our own** (step 2): the WGSL that the GPU backends write, with float64, the 64-bit integers and the narrow ones added, and buffers by address, is compiled into SPIR-V by `src/backend/vulkan/wgsl/`, so WebGPU's helpers and shaders serve as they are, and results agree with `"webgpu"`'s by construction. Still no shader compiler shipped (decision 2): the compiler is JavaScript of the library's.
13. **Where `"auto"` takes it** (step 5, [open question 3](#open-questions)): before `"webgpu"` on the GPUs of the vendors it was measured faster on, NVIDIA's so far (step 4), and not on the others' until they are measured ([step 7](#steps)), nor on a CPU (lavapipe). `"cuda"` will come before it on NVIDIA's.

## Testing

- `tests/cases/vulkan/` (device, tensors, compiler, element-wise kernels, the conformance sweep of every op) and the shared groups (`tests/cases/webgpu/training.js` so far) that take a backend (the step, math and precision edge cases, the fallback, the conformance sweep through `tests/cases/conformance/gpu.js`), run by `tests/vulkan/*.test.js` in Node.
- What needs no GPU in `tests/unit/backends/vulkan-driver.test.js` (the structures' layouts, the SPIR-V builder's words) and `vulkan-wgsl.test.js` (the compiler: literals, trees, folding, every helper and element-wise kernel compiled), with `spirv-val` where installed (`spirv-val.js`).
- `tests/categories.js`: the category `vulkan`, and `COVERS` for `src/backend/vulkan/`. CI has no GPU; once Linux comes it runs on lavapipe there.

## Risks

- **SPIR-V by hand:** a wrong word fails the pipeline's creation, or ends the process (it did once, step 2), or computes wrongly on one vendor's compiler (NVIDIA's `OpSRem` does). Mitigated by `spirv-val`, the validation layers in development, and the conformance sweep on every GPU at hand.
- **Drivers differ:** Vulkan compute is the same API on every vendor, but compilers, subgroup sizes (32 on NVIDIA, 32 or 64 on AMD, 8 to 32 on Intel) and matrix shapes differ; kernels take them from the device, and step 7's GPUs test them.
- **`node:ffi` is experimental**, as for `"cuda"`; and the matrix shapes need function pointers on Node until it has `toFunction` (the table above until then).
- **Matching `"cuda"` on NVIDIA:** cooperative matrices reach the same tensor cores, but CUDA's own instructions (`cp.async`, `mma.sync` shapes) may stay faster; `"auto"` prefers `"cuda"` on NVIDIA.
- **WDDM's 2 s**, as on every GPU backend on Windows: long kernels are split.
- **Two native backends' kernels to keep** beside WGSL and GLSL: every new op needs a SPIR-V version and a PTX one ([open question 1](#open-questions) would share them).

## Open questions

1. **One kernel description for `"cuda"` and `"vulkan"`?** Both are low-level targets in SSA-like form; a description of kernels (loops, tiles, loads, stores, math, matrix operations) with an emitter for PTX and one for SPIR-V would write each kernel once. Since step 2 that description can be WGSL itself ([decision 12](#decisions)): the compiler's reading, types and folding are the front end, and a writer of PTX would stand beside the writer of SPIR-V; decided when `"cuda"` starts. Proposed with its step 1: PTX written from the SPIR-V this compiler makes ([its decision 11](2026-12-15-cuda-backend.md#decisions)).
2. **AMD and Intel GPUs** for step 7: which are at hand, and when?
3. **Where `"auto"` puts it:** after `"cuda"` (on NVIDIA) and before `"webgpu"` where step 4 shows it faster; or after `"webgpu"` until then? Decided with step 5: [decision 13](#decisions).
