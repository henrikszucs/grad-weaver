# Plan: the `"cuda"` backend

**Status:** in progress: steps 1 to 4 are done (2026-12-16, the findings of [step 1](#step-1-the-driver-and-the-device-what-was-found), of [steps 2 and 3](#steps-2-and-3-every-op-on-the-gpu-what-was-found) and of [step 4](#step-4-speed-what-was-found)): every op runs on Windows through NVIDIA's driver alone, in every dtype, and models train as on the CPU, the kernels `"vulkan"`'s written as PTX ([decision 11](#decisions)), about as fast as on `"vulkan"`, faster than on `"webgpu"` on seven of the eight benchmarks, and predicting fastest of all; step 5, the versions, is next. It started after [the `"vulkan"` backend](2026-12-15-vulkan-backend.md): the owner's view (2026-12-15) is that Vulkan is the native backend of the desktop, and CUDA the extra one for NVIDIA. The owner settled the open questions the same day: CUDA 12 and 13 behind one interface, 13 first; the Node release the implementation needs; Windows on this machine first ([decisions](#decisions) 3, 9 and 10). The other decisions stand as proposed until the owner changes them.
**Date:** 2026-12-15
**Related:** [GPU backends and remote resources](2026-11-27-desktop-gpu-acceleration.md), whose Phase 3 decided the approach (our own kernels as PTX generated at run time, the driver alone, no vendor libraries) and which this plan carries out for NVIDIA, with one change ([decision 1](#decisions)); [the core architecture](2026-11-27-core-architecture.md) (the kernel registry, dtypes); [webgpu.md](../architecture/webgpu.md) (the GPU backend whose kernels this one follows); [backend-features.md](../architecture/backend-features.md) (what each backend runs).

## Goal

`gw.backend.addResource({ "backend": "cuda" })` in Node.js trains and runs every model on an NVIDIA GPU, faster than `"webgpu"` on the same GPU, with nothing installed but NVIDIA's driver. `"auto"` takes it first where it is available. First on Windows, on this machine's GPU ([decision 10](#decisions)); Linux, Deno and Bun follow on the same code.

Why now: the core GPU plan starts Phase 3 "when profiling shows that the GPU backend limits target workloads, and that the gap to PyTorch on the same hardware is large enough to matter". Measured on the development machine ([tests/bench/README.md](../../tests/bench/README.md), 2026-12-14): a ResNet-50 training step takes 108.5 ms on `"webgpu"` and 37.1 in PyTorch on CUDA (2.9 times), GPT-2 small's 398 to 405 ms against PyTorch's half of that (2.1 times). WebGPU gives no tensor cores, no float64, no more than a few storage buffers a shader, and on Windows passes through Direct3D 12; CUDA has all of them.

Not a goal: CUDA in a browser (there is none); other vendors' GPUs (the [`"vulkan"` backend](2026-12-15-vulkan-backend.md) reaches them, in place of ROCm and oneAPI, which are not planned); NVIDIA's libraries (cuBLAS, cuDNN, NVRTC).

## This machine

Checked on 2026-12-15:

| | Found | Needed? |
| --- | --- | --- |
| GPU | NVIDIA GeForce RTX 3090: Ampere (GA102), compute capability 8.6, 82 SMs, 24 GiB, warp of 32, 48 KiB of shared memory a block (more opted in) | — |
| Driver | 621.01 (branch R620), driver API 13050: CUDA 13.5, PTX ISA up to 9.5; `nvcuda.dll` in `System32`; driver model WDDM (a display is attached), so the kernel timeout is on | yes, present |
| CUDA Toolkit | not installed: no `nvcc`, no `CUDA_PATH` | no ([below](#what-to-install)) |
| Node.js | 26.13.0, with `node:ffi`, which loads without a flag here (`--no-experimental-ffi` turns it off) | yes, present |
| Deno, Bun | 2.9.9 (`Deno.dlopen`), 1.4.5 (`bun:ffi`) | for those runtimes |
| C compiler, Visual Studio | none | no: there is no addon ([decision 1](#decisions)) |
| WSL2 | Debian 13, kernel 6.18; sees the GPU (`/usr/lib/wsl/lib/libcuda.so.1`, `nvidia-smi` names the RTX 3090 and driver 621.01); has gcc, but neither Node nor Python | for testing Linux |
| PyTorch | 2.14.1+cu130 in `.venvs/pytorch`, with CUDA 13.0's own cuBLAS, cuDNN and NVRTC | for reference results and benchmarks only |

**A probe** (a scratch script, plain JavaScript through `node:ffi`, nothing installed) did everything the backend's first step needs, on this machine:

- `cuInit`, the driver's version (13050), the device's name, compute capability, memory, SM count, the kernel-timeout attribute; the device's primary context made current;
- PTX written by hand (a kernel that adds 1 to a million floats) loaded with `cuModuleLoadDataEx`, at PTX ISA 6.0 and 7.0 (`.target sm_52`), 8.0 (`sm_80`), 9.0 and 9.5 (`sm_86`): each compiled by the driver and ran, the results right; ISA 9.6 was refused with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (222) and the JIT's log, "Unsupported .version 9.6; current version is '9.5'";
- memory allocated, copied both ways, freed; a kernel's parameters passed as `void**` built from `ffi.getRawPointer()`;
- costs: a driver call through `node:ffi` 0.16 µs, a kernel launch 6.1 µs (10,000 launched, then one synchronize), compiling a small module 7 ms (the first 69, the JIT starting).

The same calls work from Deno (`Deno.dlopen`) and Bun (`bun:ffi`).

**So the machine is supported, and nothing has to be installed to start.** The Windows driver model matters twice: a kernel that runs past 2 s is stopped by the system (Timeout Detection and Recovery), which loses the context; and WDDM puts launches through the system's scheduler, which the 6 µs a launch shows.

## What to install

| Who | What | Why |
| --- | --- | --- |
| A user of the backend | NVIDIA's driver for CUDA 13 (R580 or later; [decision 3](#decisions): CUDA 12, from R525, follows); Node 26.9 or later ([decision 9](#decisions)) | the driver compiles our PTX and runs it; `node:ffi` reaches the driver |
| This machine, to build the backend | nothing | |
| This machine, optional | CUDA Toolkit 13.5, its developer tools only (no driver: the Windows toolkit no longer bundles one since 13.1): `ptxas` and `cuobjdump`/`nvdisasm` to look at what a kernel becomes, Compute Sanitizer to find out-of-bounds and racing accesses in our kernels, Nsight Compute (`ncu`) to profile a kernel | debugging and speed work; never a dependency of the library or its tests |
| Not needed, anywhere | Visual Studio or any C compiler, NVRTC, cuBLAS, cuDNN, the CUDA runtime (`cudart`) | |

`npm run dependency` gets a line for it: whether FFI is there, the driver's library and version, the GPUs it names, and whether the `cuda` test category runs.

## CUDA versions

The backend calls the driver and nothing else, so "the CUDA version" is the driver's: what `cuDriverGetVersion()` returns (13050 here: 13.5). Three things follow from it, each handled on its own:

### The driver's functions: one interface, CUDA 12 and 13

- **One interface** (`src/backend/cuda/driver/`): the functions the device calls, by their meaning (`allocate`, `copyToDevice`, `launch`, ...), with nothing of a version in them. Below it, **a profile per major version** of the driver, CUDA 12 and CUDA 13 ([decision 3](#decisions)), which maps each function to the driver's symbol and arguments of that version. Most are the same in both (the versioned symbols of `cuda.h`, `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`, ..., which a driver keeps for good); a profile overrides only those whose signature changed in 13.0 (where a function took a device and now takes a `CUmemLocation`, or a struct of parameters).
- **The profile is chosen by `cuDriverGetVersion()`'s major version** at `createDevice()`. A driver newer than the newest profile takes the newest (its old symbols stay), and says so in a diagnostic.
- **Now: the CUDA 13 profile alone**, which this machine's driver (13.5) runs and tests. A CUDA 12 driver is refused for now, by name ("CUDA 12 drivers are not supported yet: update the driver to R580 or later, or use `"webgpu"`"), until the CUDA 12 profile lands ([step 8](#steps)), on a machine with a CUDA 12 driver to test it. Every supported GPU has a CUDA 13 driver: R580 is the last branch for Maxwell, Pascal and Volta, and is CUDA 13.0.
- **Every function in a profile is checked against the oldest driver of its major version** by a unit test (a table of the CUDA version that brought each symbol). Below CUDA 12, `isAvailable()` is false and `addResource()` says which driver there is and which it needs.

### The PTX ISA

- Each CUDA release has its PTX ISA version (12.0: 8.0, 12.4: 8.4, 12.8: 8.7, 12.9: 8.8, 13.0: 9.0, 13.5: 9.5), and a driver compiles PTX of its own ISA and every older one (seen above: 6.0 to 9.5 on a 13.5 driver), and refuses a newer one.
- **Each kernel writes the oldest ISA that has what it uses**: a plain kernel `.version 7.0`, which every CUDA 12 and 13 driver accepts; one with an instruction of a later ISA (FP8 products on Ada, `wgmma` on Hopper) that ISA. A kernel whose ISA the driver lacks is not chosen (its `supports` asks the device), so a newer kernel never fails on an older driver: it gives way to one the driver compiles.
- The device knows the newest ISA its driver takes from a table of CUDA version to ISA, kept from NVIDIA's PTX ISA release notes; a driver newer than the table gets the table's newest. `createDevice()` loads one small module at that ISA, which also starts the JIT.
- **Tests run every kernel at the oldest ISA it claims**: an option of the device caps the ISA (`"options": { "ptx": "7.0" }`), as WebGL's tests force byte texels, so this machine's 13.5 driver also checks what a 13.0 driver (ISA 9.0) or a 12.0 one (8.0) would compile. Only real older drivers prove the rest.

### The GPU

- `.target sm_XY` is the device's own compute capability (what the JIT compiles for anyway); kernels have variants by capability, each saying where it runs:

  | Capability | GPUs | What a kernel can use |
  | --- | --- | --- |
  | 5.0, 5.2 | Maxwell (GTX 750, 900) | float32 arithmetic, float16 as storage; no tensor cores |
  | 6.x | Pascal (GTX 10) | float16 arithmetic on 6.0 and 6.2; `dp4a` (int8 dot products) on 6.1 |
  | 7.0, 7.5 | Volta, Turing (RTX 20) | tensor cores: `mma.sync` of float16 (and int8 on 7.5) |
  | 7.5 | Turing without tensor cores (GTX 16: TU116, TU117) | float16 arithmetic at twice float32's rate; no tensor cores, though the capability is the RTX 20's |
  | 8.0, 8.6, 8.7 | Ampere (RTX 30, A100) | bfloat16 and TF32 `mma.sync`, `cp.async` (copies to shared memory in the background) |
  | 8.9 | Ada (RTX 40) | FP8 `mma.sync` |
  | 9.0 | Hopper | `wgmma`, the Tensor Memory Accelerator (as `sm_90a`: not portable) |
  | 10.x, 12.x | Blackwell (B200, RTX 50) | their own matrix instructions (`sm_100a`, `sm_120`) |

- **The capability does not say everything:** the GTX 16 cards are 7.5 without tensor cores. A kernel variant that needs them is chosen by what the device has (its name, its SM count, or a short measurement when the device is made), not by the capability alone; tuning (step 4) then keeps whichever variant is fastest there.
- **Maxwell (5.0) and newer** ([the core GPU plan's decision 6](2026-11-27-desktop-gpu-acceleration.md#decisions)). The R580 driver branch is the last for Maxwell, Pascal and Volta (CUDA 13.0, supported to about 2028), so those GPUs run the CUDA 13 profile. Kepler (3.x), whose last driver supports CUDA 11.4, is refused by name.
- A GPU newer than its driver is not seen at all; the driver's own message stands.

## How it is built

### Reaching the driver: FFI, no addon

`src/backend/cuda/driver/`: the FFI of the runtime behind one shape, a function per driver call, so that nothing else knows which runtime it is in: `node:ffi` now, `Deno.dlopen` and `bun:ffi` later, each a module of its own; the profiles' signatures (`CUresult` int32, `CUdeviceptr` and `size_t` uint64, handles as pointers: bigint); `CUresult` to errors (`cuGetErrorName`). The library is `nvcuda.dll` now, and `libcuda.so.1` where Linux comes.

- **What Node needs:** 26.9 or later, where `node:ffi` is on by default (26.1 to 26.8 had it behind `--experimental-ffi`, and work with that flag), and `--allow-ffi` where the application runs under the permission model. Without it, `isAvailable("cuda")` is false and `addResource()` says what to add. (Deno will need `--allow-ffi`, Bun nothing.)
- **Out-parameters** are typed arrays (`BigUint64Array(1)` for a `CUdeviceptr*`); a kernel's `void**` parameters a `BigUint64Array` of the arguments' addresses (`ffi.getRawPointer()`), kept alive for the call.
- **No callbacks:** CUDA's host functions run on the driver's threads, and FFI callbacks must run on the JavaScript thread. The device polls events instead (`cuEventQuery`), as WebGL's device polls fences (`waiting.js`).
- **Never in a browser:** the backend is reached through a dynamic `import()` behind a check of the runtime, so the browser's bundle never loads `node:ffi` (as `"webgpu"` in Node loads the `webgpu` package).

### The device

`src/backend/cuda/device/`, after WebGPU's (`backend/interface.js`):

- **A context and a stream:** the device's primary context (`cuDevicePrimaryCtxRetain`), shared with any other library of the process that uses it, as CUDA's runtime does; one stream for the device's work, in order.
- **Memory:** buffers from a pool of the device's own (sizes in classes, freed into the pool, `cuMemFree` only past a limit or on `gw.memory()`'s pressure), since `cuMemAlloc` synchronizes; `OutOfMemoryError` from `CUDA_ERROR_OUT_OF_MEMORY`; `addResource({ memory })`'s limit as on the other GPUs.
- **Reads and writes:** through pinned host memory (`cuMemHostAlloc`, seen from JavaScript as an `ArrayBuffer` without a copy: `toArrayBuffer(pointer, length, false)`), so that copies are asynchronous; a read resolves once its event has passed.
- **Assignments in place** (`inPlace: true`): a kernel may write the memory it reads, as on `"webgpu"`.
- **Every dtype on the device**, float64 too: PTX has float64, 64-bit integers, float16 and bfloat16 (storage everywhere, arithmetic where the GPU has it), and the narrow and packed dtypes are rounded as on the other GPUs (`gpu/formats.js`). Nothing runs on the host for want of a dtype, which on WebGPU sends the losses' float64 sums there.
- **Errors that end the device:** `CUDA_ERROR_LAUNCH_TIMEOUT` (702, WDDM's watchdog), `ILLEGAL_ADDRESS` (700) and `LAUNCH_FAILED` (719) leave the context unusable: the device is lost, every call is a `ResourceLostError`, and the resource is added again (as WebGL's lost context).
- **The probe** (`gpu/probe.js`) runs as on WebGPU and WebGL.
- **Several GPUs:** `listDevices("cuda")` names each with its index, name and UUID (`cuDeviceGetUuid_v2`); `device` chooses by index or name.

### Kernels: PTX generated at run time

`src/backend/cuda/ptx/`: a builder of PTX source in JavaScript, as `wgsl/` and `glsl/` build shaders: virtual registers by type, index arithmetic, loops, loads and stores of each dtype, and the math functions of `gpu/math.js` (exp, log, pow, sin and cos with the exact reductions, erf), not PTX's approximate `ex2.approx` and `lg2.approx`, so that results agree as on the other GPUs. PTX's correctly rounded division, square root and fused multiply-add (`div.rn`, `sqrt.rn`, `fma.rn`) are used as they are.

- **Sizes as parameters:** a kernel reads its sizes (the batch above all) as parameters, not constants, as WebGPU's shaders do, so a new batch size compiles nothing; a kernel that gains from fixed sizes says so (`fixedBatch`, [the core plan](2026-11-27-core-architecture.md#kernel-registry)).
- **Compiling:** a module per kernel source, compiled by the driver (`cuModuleLoadDataEx`, with its error log), kept by the device by source; the driver keeps compiled PTX on disk itself (`ComputeCache`), so a second run of a model compiles little. A disk cache of our own only if measurements ask for it.
- **The element-wise emitter:** an `EXPRESSION` table for PTX beside the three that exist (AGENTS.md: a new element-wise op needs an entry in each), and the generator of fused groups. A kernel's parameters take up to 4 KiB, so `maxBindings` is far above WebGPU's few buffers.
- **The ops**, in the order WebGPU's came: copies and the shape ops; reductions, split for few long results; products and convolutions, tiled; softmax and normalization, split; attention (FlashAttention, as on WebGPU); `gather`, `indexSelect`, and `scatterAdd`/`indexAdd` along lists (WebGPU's `listed`); `cumulativeSum` as a scan; `argMax`; Philox random numbers; `resample`; the quantized products. Each through the conformance sweep.
- **Speed afterwards:** tensor cores for products and convolutions (`mma.sync` of float16 and bfloat16, TF32 for float32 where the model's precision allows it, on 7.0 and later), `cp.async` pipelines on 8.0 and later, convolutions as implicit products; tuning by measurement, the fastest variant per shape and GPU kept; a step's launches recorded once as a CUDA graph and replayed, which saves WDDM's 6 µs a launch on small models.

## Steps

Each step ends with its findings written here, its tests, `npm run features`, a rebuild where `src/` changed, and a commit.

1. **The driver and the device, on Windows.** `node:ffi`, the interface and the CUDA 13 profile; `isAvailable()`, `listDevices()`, `createDevice()`; memory, reads, writes, copies, submits, events, errors and a lost device; the probe. A new test category, `cuda` (`tests/cuda/`, cases in `tests/cases/cuda/`, as `gpu/` and `cases/webgpu/` are), skipped without a CUDA GPU (and under `GRADWEAVER_STRICT` too: CI has none); unit tests in Node for what needs no GPU (the table against the floor, versions to ISA, the FFI's shape with a stand-in library). **Done when** tensors go to the device and back in every dtype, in Node on this machine.
2. **The PTX builder and element-wise ops.** The builder, its math functions and rounding; the `EXPRESSION` table and the fused groups; the conformance sweep's element-wise cases on `"cuda"`, held to `agreement.js`'s rules for GPUs. **Done when** every element-wise op agrees in every dtype, also at the floor ISA.
3. **Every op, correct.** The kernels above, direct and plain (no tensor cores yet); every case of the conformance sweep; the WebGPU cases that train models (`tests/cases/webgpu/training.js` and the helpers of `tests/helpers/`, which take any GPU resource) on `"cuda"`. **Done when** the sweep passes and the benchmarks' models and the large networks train as on the CPU.
4. **Fast.** Tensor cores, `cp.async`, implicit-product convolutions, tuning, CUDA graphs, the memory pool's limits; `bench:compare` and `large.mjs` get `"cuda"`. **Done when** `"cuda"` is faster than `"webgpu"` on every benchmark on this machine, and the gap to PyTorch on ResNet-50 and GPT-2 small is measured and written here.
5. **Versions on this machine.** The refusals (a CUDA 12 driver for now, older ones, Kepler, a Node without `node:ffi`), each with a case through a stand-in driver library; the ISA cap in the tests (every kernel at the oldest ISA it claims). **Done when** what is tested and what is not is written in the documents.
6. **Users.** `"auto"` takes `"cuda"` first on Windows; `addResource({ "backend": "cuda" })` in the README's "Getting started" and an example; the README's backend tables, the website's backends page and its Ops pages (`npm run features`), `backend-features.md`, a `docs/architecture/cuda.md`; the core GPU plan's Phase 3 marked done for NVIDIA on Windows. **Done when** the steps above are done; the plan moves to `done/` after step 8, or with it left to a plan of its own.
7. **Linux, right after Windows:** [the Linux plan](2026-12-15-linux-native-backends.md), part B (`libcuda.so.1`; every case on the RTX 3090 through WSL, then a native Linux).
8. **Later, each when its machine is there:** the owner's GTX 1660 Ti (Turing TU116, compute capability 7.5, 6 GB, no tensor cores): every case and the conformance sweep, the kernels without tensor cores chosen there, the benchmarks within its memory (ResNet-50 at a batch of 16 plans 3.4 GB; GPT-2 small at a batch of 4 plans 8 GB on `"webgpu"`, so a smaller batch, or a refusal by name); and on it, with a driver of R575 or earlier installed for the purpose, the CUDA 12 profile. Then Deno and Bun (their FFI modules); Maxwell and Pascal on R580, if such a card is found.

### Step 1, the driver and the device: what was found

Done on 2026-12-16, on this machine (the RTX 3090, NVIDIA's driver 621.01, CUDA 13.5; Node 26.13). **Tensors go to the device and back in every dtype**, each in its own width; the device is probed, and PTX is compiled by the driver; nothing of the CUDA toolkit is installed.

- **One FFI for both native backends:** the module the plan gave each runtime is `src/backend/gpu/ffi.js`, which `"vulkan"` uses too (its step 7): Node's `node:ffi`, Deno's and Bun's behind one interface. A device of this backend is made, probed and moves values in Deno and Bun already; their tests are [step 8](#steps)'s.
- **The driver** (`src/backend/cuda/driver/`) is opened in two steps: `cuInit` and `cuDriverGetVersion` alone, to learn the version and choose the profile, then the profile's own symbols, which an older driver may lack. The CUDA 13 profile names 30 functions by their meaning (`allocate`, `copyToDevice`, `launch`, ...), each with the CUDA version that brought its symbol; a unit test holds all of them to CUDA 12.0. A driver of CUDA 12 or older is refused by name. The PTX ISA of each release is kept where the release notes give it (12.0, 12.4, 12.8, 12.9, 13.0, 13.5), and a driver between two takes the older one's, which it compiles too.
- **The device** (`device/`): the GPU's primary context, made current before each call only where another is; one non-blocking stream, on which work is queued as it is asked for, and a submit records an event, polled between tasks as `"vulkan"`'s semaphore is (`src/backend/gpu/polls.js`, moved there). Memory in blocks of 64 MiB whose ranges are the buffers (`src/backend/gpu/blocks.js`, taken out of `"vulkan"`'s memory so that both keep ranges alike), rather than the pool of size classes the plan named: a buffer costs no `cuMemAlloc`, which waits for the GPU. Transfers through pinned staging memory, write-combined for uploads, its largest dedicated block kept as on `"vulkan"`. A read given up rejects, but its copy is queued already, so its staging memory waits for the next event.
- **Every dtype as `"vulkan"` holds it** on a device with every feature (`cuda/dtypes.js` takes `vulkan/dtypes.js`'s layouts): float64, float16 and the 8- and 16-bit integers in their own widths, bool a byte, the narrow floats in float16, the packed integers in int32; so that the two backends' kernels can be the same ([decision 11](#decisions)).
- **The probe** (`probe.js`): PTX written by hand at ISA 7.0 for `sm_52`, its arithmetic IEEE's (`.rn`, no `.ftz`), launched with the buffers' addresses as parameters; it passes. PTX the driver refuses fails with a `CudaError` that carries the JIT's log. The `"ptx"` option caps the ISA, as an older driver would; one newer than the driver's is refused.
- **Tests:** the category `cuda` (`tests/cuda/`, cases in `tests/cases/cuda/`): memory, limits, removal, the GPUs and their choice, the probe, PTX errors, the ISA cap, tensors in every dtype, and a model, refused without a fallback and with one predicting as the CPU (10 cases, 1 s); `tests/unit/backends/cuda.test.js` for what needs no GPU. `npm run dependency` says whether a CUDA device opens. `"auto"` passes over the backend; `"cuda"` stays out of `backend-features.md`'s tables until step 6.
- **Not done in this step:** a lost device is handled (the results that leave the context unusable lose it) but untested; the refusals through a stand-in driver library are step 5's.

### Steps 2 and 3, every op on the GPU: what was found

Done on 2026-12-16, together: [decision 11](#decisions) brought every kernel at once. **Every op agrees in every dtype, and the benchmarks' models and the large networks train as on the CPU.**

- **The writer of PTX** (`src/backend/cuda/ptx/`) reads the SPIR-V that `"vulkan"`'s compiler makes of a kernel's WGSL (`reader.js`) and writes one PTX kernel, `main`, whose one parameter is the push constants (the buffers' addresses, copied into 256 bytes for each launch). The WGSL helpers' functions are inlined where they are called (`control.js`), so that a kernel is one function of registers: a value is its scalars' registers (`writer.js`), a phi a register set from a temporary at the start of its block, a variable registers where every access has constant indices, else local memory (`globals.js`, `memory.js`); workgroup arrays are shared memory, the built-ins `%ctaid`, `%ntid` and `%tid`. Float arithmetic is IEEE's (`.rn`, which `ptxas` does not fuse, as the compiler's NoContraction asks; no `.ftz`, so subnormal numbers stay); integers narrower than 32 bits are held extended in 32-bit registers. Of GLSL.std.450, the 19 functions the kernels call: exp and log through PTX's `ex2` and `lg2` approximations (the kernels' exact math is their WGSL's own), `ldexp` exact, as musl's `scalbn`. It covers what the compiler writes, from a census of the 15,236 SPIR-V modules the `vulkan` category builds (95 instructions); another is an error that names it.
- **The kernels are `"vulkan"`'s:** `vulkan/kernels/register.js` registers them for a backend by its name (`registerShaderKernels()`), for `"vulkan"` and for `"cuda"`; the CUDA device takes SPIR-V (`pipeline()`) and dispatches it with its push constants, as a Vulkan device does, and its target is a Vulkan device's with every feature, beside the GPU's own (`device/target.js`). So a kernel that `"webgpu"` gains, `"vulkan"` and `"cuda"` gain too.
- **The PTX ISA:** each kernel at the oldest ISA that has the GPU's target (7.1 for `sm_86`), which every driver of CUDA 12 and 13 compiles; so step 2's floor holds by construction, and the `"ptx"` option still caps it.
- **Correct:** the conformance sweep, every op (114) in every dtype it takes, passes (`tests/cuda/cuda-conformance.test.js`), as do the 43 training cases of `tests/cases/webgpu/training.js` and, run on `"cuda"` too, `"vulkan"`'s cases of the compiler (loops, `switch`, `&&` kept short, integers as WGSL has them, `round()`, float64's math), of fused element-wise groups and random graphs, a value of 2.5 GiB, and products in blocks of 8 × 8. MNIST and the Transformer on Tiny Shakespeare train in `tests/datasets/` on it.
- **The benchmarks' models** (`train.mjs --backend js,vulkan,cuda --threads 8`, 100 steps) reach the CPU's results: the same accuracy on MNIST, Fashion-MNIST, CIFAR-100 and Shakespeare and the same error on California housing; the MNIST CNN 94.6% against 94.5%, CIFAR-10's MLP 30.2% against 30.9% (`"vulkan"`'s too), its CNN 41.3% against 41.8% (`"vulkan"`: 40.9%). In ms a step, `"cuda"` and `"vulkan"`: mnist 0.64 and 0.80, mnist-cnn 1.12 and 0.92, fashion-mnist 0.71 and 0.65, cifar10 1.16 and 1.00, cifar10-cnn 1.92 and 1.41, cifar100 1.20 and 1.14, california-housing 0.47 and 0.32, shakespeare 2.58 and 2.34.
- **The large networks** train two steps from the same weights as on `"wasm"` (GPT-2 small's losses equal to every digit printed, 11.1288 and 10.3836; ResNet-50's first 7.94866 against 7.94867), and at the GPU's batch sizes (`large.mjs`): ResNet-50 162 ms a step and 31 ms a prediction (`"vulkan"`: 92 and 16), GPT-2 small 378 and 259 (`"vulkan"`: 326 and 226). Their first steps take 9.8 s and 7.5 s (`"vulkan"`: 2.0 and 5.8): the driver compiles each kernel's PTX itself, more slowly than Vulkan's driver its SPIR-V.
- **Not done in these steps:** speed (step 4: why the same kernels run slower here, the launches, the JIT's time); sizes as parameters (each batch size compiles its kernels, as on `"vulkan"`).

### Step 4, speed: what was found

Done on 2026-12-16, on this machine; the numbers are `compare.mjs`'s, `inference.mjs`'s and `large.mjs`'s, beside `"vulkan"` and `"webgpu"`, in `tests/bench/baselines/2026-12-16-cuda-gpu.json` and `-cuda-inference-gpu.json` ([the benchmarks' README](../../tests/bench/README.md#cuda-on-the-gpu-2026-12-16)). **`"cuda"` trains faster than `"webgpu"` on seven of the eight benchmarks**, by 8% (shakespeare, 2.08 ms a step against 2.25) to 95% (california-housing, 0.22 and 0.43); **the CIFAR-10 CNN stays 1 to 3% slower** (1.33 ms against 1.29 over five runs of 100 steps, 1.34 against 1.33 over five of 300), so the step's criterion holds for seven, and the eighth is left to the tuning below. Against `"vulkan"`: faster on five, level on the MNIST CNN, slower on the CIFAR-10 CNN and CIFAR-100 (1.00 and 0.92). PyTorch takes 1.3 to 5.9 times as long a step (TF32 off). **Predictions are `"cuda"`'s best:** the fastest of our backends on all eight at both batch sizes (1.5 to 3.6 times `"webgpu"`), faster than PyTorch on all sixteen, and than ONNX Runtime on CUDA on seven of the sixteen.

The same kernels as `"vulkan"`'s ran slower here for reasons of PTX and of the driver, not of the GPU: kernels of nothing but arithmetic, shared memory or global loads run as fast through either. What made them slower, and what was done:

- **Branches around a few instructions** (`ptx/predicate.js`, `speculate.js`, over the kernel's blocks, `blocks.js`): `ptxas` leaves the branches SPIR-V's structured `if`s become, where NVIDIA's Vulkan compiler predicates them, and a tiled product's loads of a tile, each behind its bounds' checks, waited for each other: ResNet-50's 3 × 3 convolution of 56 × 56 images took 0.51 ms on `"cuda"` and 0.29 on `"vulkan"`, its loads of A 0.25 and 0.08. Once a kernel is written, its lines become blocks; chains of jumps are merged, and a branch around one or two blocks of at most 96 instructions that join again (a triangle, a diamond) becomes those instructions. All of them under the predicate was slower still (1.2 ms): a register set under a predicate depends on its value before. So an instruction that only sets a register the kernel sets nowhere else runs whatever the predicate (what it sets is read only after it, on its side), and a load of global memory that sets such registers runs from an address chosen by the predicate, a zeroed array of 64 bytes of the module's where it fails, since `ptxas` makes a load under a predicate wait (0.45 ms; unguarded, 0.29). Stores, loads of shared and local memory, and the registers of variables and phis stay under the predicate; barriers keep their branches.
- **A literal taken for an id:** a variable was held in local memory where an instruction's literal operand had its id's number (GLSL.std.450's instruction 50, `Fma`, beside a variable of id 50); only operands that are values count now (`globals.js`).
- **Signed division by 1** (a convolution's stride, checked with `%`), which `ptxas` does not fold, is written as a copy (`arithmetic.js`): `conv2dTranspose` at the CIFAR-10 CNN's shapes went from 0.36 ms to 0.25. Folding unsigned divisions and products by 1 as well made `ptxas` write a slower convolution (0.29 ms became 0.34), so only signed ones are.
- **What a compiler sees through:** a tile's loads were indexed `(invocation + 256u) % 64u` and `/ 64u`, which NVIDIA's compiler takes for `invocation % 64u` and shares among an invocation's four loads, and `ptxas` does not; the tiled products write it so now (`webgpu/shaders/tiled.js`, the same values on every GPU backend). The CIFAR-10 CNN's kernel gradient went from 0.155 ms to 0.12 (`"vulkan"`'s from 0.11 to 0.10), ResNet-50's convolution above from 0.29 to 0.26.
- **One invocation a group** (`webgpu/shaders/groups.js`, every GPU backend's): `normalizeGrad` summed a group of one chunk, up to 4096 elements, with one invocation, which only groups of up to 256 were meant to get, so ResNet-50's batch normalizations of 14 × 14 and 7 × 7 images ran on a few workgroups: 2.5 ms a dispatch on `"cuda"`, 0.24 on `"vulkan"`. Such a group has a workgroup now, as a larger one's chunks do: 0.09 and 0.10 ms. ResNet-50's training step went from 143 ms to 93 on `"cuda"`, from 89 to 86 on `"vulkan"`.
- **Launches** (`device/launches.js`): `cuLaunchKernel` costs Windows' driver about 5 µs (`node:ffi` 0.2 of them; its pointers passed as addresses gained little), and a step of shakespeare's training is 199 launches, 115 of kernels shorter than that. The stream now holds its launches until it is used for anything else (a copy, an event, a launch of PTX written by hand, memory given back) and sends them then; a run of launches seen before (the same kernels, grids and push constants: a hash finds it, a comparison makes sure) is captured into a CUDA graph the second time and launched with one call after, and a step of a plan is such a run. Shakespeare's step went from 2.63 ms to 2.10 (`train.mjs`, before and after), fashion-mnist's from 0.62 to 0.56. Seven functions came into the profile in this step, six of them for graphs and `cuEventElapsedTime` for timing: 38, each of CUDA 12.0 or older.
- **Polling:** a wait older than 20 ms was polled every millisecond, and a timer of 1 ms waits Windows' 15.6: a prediction of ResNet-50 took 31.5 ms for 24 of the GPU's. The poller (`src/backend/gpu/polls.js`, `"vulkan"`'s too) stays eager for twice the last wait now: 24.1 ms, and 15.1 after the changes above.
- **Timing:** `webgpu-profile.mjs --backend cuda` times each dispatch between events (`device/timing.js`), launched one by one; a small kernel's time there includes its launch's, so only large kernels' compare with `"vulkan"`'s timestamps.
- **The large networks** (`large.mjs --runs 5`): ResNet-50 at a batch of 16 trains in 80.7 ms a step and predicts in 15.1 (`"vulkan"`: 84.2 and 16.1; `"webgpu"`: 85.7 and 16.6); GPT-2 small at a batch of 4 in 335.0 and 237.9 (`"vulkan"`: 312.5 and 236.2; `"webgpu"`: 325.8 and 283.0), its training the one place `"cuda"` is slower than both. **The gap to PyTorch** (2.14.1 with CUDA 13.0, cuBLAS and cuDNN; [the Vulkan plan's step 4](2026-12-15-vulkan-backend.md), on 2026-12-15, the same machine): ResNet-50 takes 1.86 times its float32 step (43.5 ms; 36.4 with TF32, its default) and 1.11 times its prediction (13.6); GPT-2 small 1.70 times its step (197.4 ms), and 3.9 times its prediction (60.8), most of ours the read of the 823 MB of scores into host memory, which PyTorch's call leaves on the GPU. The first step compiles every kernel: 7.3 s for ResNet-50 (`"vulkan"`: 4.6), 6.9 for GPT-2 (6.3).
- **Not done:** tensor cores (float16 and TF32 products, which [decision 7](#decisions) leaves to precision plans), `cp.async`, tuning by measurement, and the memory pool's limits: what the large networks' gap to cuBLAS and cuDNN asks for, and the CIFAR-10 CNN's last 3% (its kernel gradient, 320 workgroups, fits the GPU in one wave at 64 registers a thread, and was 14% faster so; four blocks a multiprocessor asked of every kernel made the step slower). `ptxas` hoists no work out of loops, which NVIDIA's compilers do: a pass that moved what a loop repeats for nothing before it made `conv2dTranspose` faster and the convolution slower (more registers, fewer blocks at a time), and was left out; unrolling the outer loops was no better.

## Decisions

Proposed; each is the owner's to change.

1. **The driver through FFI, not an addon.** The core GPU plan's Phase 3 planned a Node-API addon in C; Node 26 now has `node:ffi`, and Deno and Bun have had FFI for years, so the backend is JavaScript alone: no compiler, no prebuilt binaries per platform, no addon to keep across Node versions. The cost: Node 26.9 or later ([decision 9](#decisions); 24 has no FFI), an API marked experimental, and Node's warning about it when the backend loads. An addon stays the fallback if `node:ffi` changes or disappears.
2. **In the core package**, loaded only where it runs (a dynamic `import()` behind the runtime's check, as `src/formats/load.js` is a seam for a second bundle), not `@gradweaver/backend-cuda`: there is nothing native to ship, so nothing per platform.
3. **CUDA 12 and 13, behind one interface; 13 first** (the owner, 2026-12-15). The floor is a driver for CUDA 12.0 (R525, January 2023: Windows 527.41, Linux 525.60.13), reached through a profile per major version ([above](#the-drivers-functions-one-interface-cuda-12-and-13)). The CUDA 13 profile (R580 and later, which every supported GPU has) is built and tested now; the CUDA 12 profile when a machine with such a driver is there. Older drivers are refused by name.
4. **PTX of the oldest ISA a kernel needs**, `.target` of the device's capability; kernels of newer ISAs only where the driver takes them. No precompiled kernels, no NVRTC (the core GPU plan's decision 7, unchanged).
5. **Maxwell and newer** (compute capability 5.0), as decided; tensor-core kernels where a GPU has them, the same results within float32 precision where it does not.
6. **Every dtype on the device**, float64 included; nothing on the host for want of a dtype.
7. **Results as on the other GPUs:** within float32 precision of the CPU (`agreement.js`), correctly rounded where PTX gives it at no cost; not bit for bit with `"js"`. TF32 products only where a precision plan or an option asks for them, since they keep 10 bits of a float32's 23.
8. **No vendor libraries** (cuBLAS, cuDNN), as decided; PyTorch is the reference in tests and benchmarks, never a dependency.
9. **Node: the release the implementation needs** (the owner, 2026-12-15): 26.9 or later, where `node:ffi` needs no flag (26.9.0, September 2026, by the release's reports; checked against the release notes in step 1), developed and tested on 26.13. Earlier 26.x with `--experimental-ffi` are not refused, but not tested. The library's own floor stays Node 24: only this backend needs 26.9.
10. **Windows on this machine first** (the owner, 2026-12-15): Windows 11 and the RTX 3090 (Ampere, compute capability 8.6), WDDM; Linux right after it ([the Linux plan](2026-12-15-linux-native-backends.md), part B: in WSL on this machine's GPU, then a native Linux); Deno, Bun, other GPUs and the CUDA 12 profile are [step 8](#steps).
11. **Kernels: PTX written from the SPIR-V of `"vulkan"`'s compiler** (proposed with step 1, [open question 2](#open-questions); carried out in steps 2 and 3): the backend's kernels are `"vulkan"`'s, the WGSL of WebGPU's shaders, its element-wise emitter and float64's math, compiled by its compiler into SPIR-V, which a writer of PTX translates: SPIR-V is SSA with explicit types, physical pointers and structured control flow, each of whose instructions has PTX's counterpart (vectors split into their components). So every op runs on `"cuda"` without being written again, as on `"vulkan"` in the same dtypes, and results agree with `"vulkan"`'s by construction; the PTX builder of [Kernels](#kernels-ptx-generated-at-run-time) becomes that writer. Kernels that need PTX's own instructions (tensor cores, `cp.async`) come in step 4, written in PTX where SPIR-V has nothing to say it.

## Testing

- `tests/cases/cuda/` (device, kernels, edge cases) and the shared groups that take a backend (the step, math and precision edge cases, the fallback, the conformance sweep through `tests/cases/conformance/gpu.js`), run by `tests/cuda/*.test.js` in Node on Windows; free of Node's own modules, so that Deno and Bun can run them later.
- What needs no GPU in `tests/unit/backends/cuda.test.js`: the function table against the floor, the version tables, the PTX builder's sources (each dtype's loads and stores, the math functions' text), with `ptxas`, where installed, compiling the sources of a sweep of kernels in a test that skips without it.
- `tests/categories.js`: the category `cuda`, and `COVERS` for `src/backend/cuda/`. CI has no GPU: the category skips there, and runs on this machine (`npm run test:all`).
- Reference results from PyTorch on CUDA (`tests/reference/`) for the large networks' products and convolutions.

## Risks

- **`node:ffi` is experimental**: its API can change in a Node release. Mitigated by the one module that uses it (`src/backend/gpu/ffi.js`, shared with `"vulkan"`), the Deno and Bun paths beside it, and the addon of [decision 1](#decisions) as the way out.
- **Matching cuBLAS and cuDNN** with our own products and convolutions is the core GPU plan's known hard part; step 4 measures and says how close it gets.
- **WDDM:** the 2 s watchdog (long kernels split, as WebGL's should be), launch overhead (CUDA graphs), and memory the display shares. TCC and MCDM, which have neither limit, exist only on workstation and data-centre GPUs.
- **One driver, one GPU:** a CUDA 12 driver and older GPUs are only emulated (the ISA cap, the profiles' function tables, a stand-in library for refusals) until machines with them run the tests ([step 8](#steps): the GTX 1660 Ti first); Linux runs on this GPU through WSL ([step 7](#steps)).
- **Tensor cores by capability:** wrong on the GTX 16 cards, which have none; a kernel that assumed them would be slow there, or fail. Covered by choosing such kernels by what the device has, and tested on the 1660 Ti.
- **Sticky errors:** a kernel with a bug that reads out of bounds ends the context, and every tensor on it; Compute Sanitizer (optional, above) finds such kernels before they ship.
- **The primary context is shared** with other CUDA users of the process (PyTorch through a Node binding, say): the device must not change its flags, and leaves it current as it found it.

## Open questions

Settled by the owner on 2026-12-15: the CUDA versions ([decision 3](#decisions)), Node ([decision 9](#decisions)), older GPUs and drivers (later, on the owner's GTX 1660 Ti: [step 8](#steps)), Linux (later: Windows first, [decision 10](#decisions)).

1. **The GTX 1660 Ti** (the owner's, for later: step 8): with which driver? Its current one runs the CUDA 13 profile; an R575 or earlier driver for a while would test the CUDA 12 profile too, on the same card.
2. **One kernel description with `"vulkan"`?** PTX and SPIR-V are both low-level; a shared description of kernels with an emitter for each would write each kernel once ([the Vulkan plan's open question 1](2026-12-15-vulkan-backend.md#open-questions)). `"vulkan"` comes first, and since its step 2 its kernels are WGSL, compiled by a compiler of its own whose front end a writer of PTX could share (its decision 12); proposed with step 1: [decision 11](#decisions).
