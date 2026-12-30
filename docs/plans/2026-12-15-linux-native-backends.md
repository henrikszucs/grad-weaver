# Plan: the native backends on Linux

**Status:** in progress: part A, `"vulkan"` on Linux, is done in software (2026-12-15, [what was found](#part-a-what-was-found)): every case passes on Mesa's lavapipe, in WSL and on CI (a job of every run since 2026-12-26, passing from its third run on); its item 4, a GPU under a native Linux, waits for one ([open question 1](#open-questions)). Part B, `"cuda"` on Linux, is done in WSL on this machine's GPU (2026-12-16, [what was found](#part-b-what-was-found)); its item 3, a native Linux, waits for one too. The owner's order (2026-12-15): each native backend comes to Linux right after it works on Windows. The [decisions](#decisions) stand as proposed until the owner changes them.
**Date:** 2026-12-15
**Related:** [the `"vulkan"` backend](2026-12-15-vulkan-backend.md) (first on Windows; its step 6 is this plan's part A) and [the `"cuda"` backend](2026-12-15-cuda-backend.md) (after Vulkan; its step 7 is this plan's part B); [GPU backends and remote resources](2026-11-27-desktop-gpu-acceleration.md) (decision 15: the two native backends); [testing-and-tools.md](../architecture/testing-and-tools.md) (the test categories, `npm run dependency`, CI).

## Goal

`"vulkan"` and `"cuda"` run in Node.js on Linux (x64 first) as they run on Windows, from the same code: the same FFI modules with another library's name, the same kernels, the same tests. Linux is where most servers and GPU machines of machine learning are, and where CI runs.

The order of the native work:

1. `"vulkan"` on Windows (its plan, steps 1 to 5);
2. **`"vulkan"` on Linux** ([part A](#part-a-vulkan-on-linux));
3. `"cuda"` on Windows (its plan, steps 1 to 6);
4. **`"cuda"` on Linux** ([part B](#part-b-cuda-on-linux)).

Not a goal here: Deno and Bun (each backend's later step, on both systems), arm64 Linux machines (Jetson, Raspberry Pi 5: possible, [open question 3](#open-questions)), other GPUs than those at hand.

## What Linux changes

Little in the code, more around it:

| | Windows | Linux |
| --- | --- | --- |
| Vulkan's library | `vulkan-1.dll`, from the GPU driver | `libvulkan.so.1`, the distribution's loader (`libvulkan1`, `vulkan-loader`, `vulkan-icd-loader`) |
| Vulkan's drivers | the GPU vendor's, installed with its driver | Mesa's (RADV for AMD, ANV for Intel, NVK for NVIDIA, lavapipe in software: `mesa-vulkan-drivers`) or NVIDIA's own; several at once, each an ICD file in `/usr/share/vulkan/icd.d/` |
| CUDA's library | `nvcuda.dll` | `libcuda.so.1`, from NVIDIA's driver (not the toolkit); in WSL2 `/usr/lib/wsl/lib/libcuda.so.1` |
| Access to the GPU | any user | `/dev/dri/renderD*` needs the user in the `render` group (a desktop session has it by default, an SSH or service account may not); NVIDIA's `/dev/nvidia*` are usually open |
| A GPU without a display | rare | common (servers): no watchdog stops a long kernel there, but a GPU that drives a display may have one |
| Containers | — | Docker with the NVIDIA Container Toolkit (`NVIDIA_DRIVER_CAPABILITIES` with `compute` for CUDA, `graphics` for Vulkan), `--device /dev/dri` for AMD and Intel |
| Node with `node:ffi` | the official build | the official build, or nvm; distributions' Node packages may be older than 26.9 |

So the backends keep everything system-dependent in one place each: the library's name (and where it is looked for), and the messages that say what to do where it is missing or the GPU cannot be opened.

## This machine, for Linux

Checked on 2026-12-15, in WSL2 (Debian 13, kernel 6.18, 31 GB, 20 processors), which shares the Windows machine's GPU:

| | Found | So |
| --- | --- | --- |
| Vulkan loader | `libvulkan.so.1` 1.4.309 (`libvulkan1`) | present |
| Vulkan drivers | Mesa 25.0.7 (`mesa-vulkan-drivers`): ICDs of lavapipe, RADV, ANV, NVK, virtio and gfxstream; no Dozen (Mesa's Vulkan on Direct3D 12), so no driver reaches the GPU from WSL | Vulkan in WSL is lavapipe alone: software |
| lavapipe | one device, `llvmpipe (LLVM 19.1.7, 256 bits)`: Vulkan 1.4.305, float64, int64, float16, int8, buffer device addresses; no `VK_KHR_cooperative_matrix` (a C probe, the structures by hand) | every kernel but those on matrix units can be tested in software |
| CUDA | `libcuda.so.1` in `/usr/lib/wsl/lib`; `nvidia-smi` names the RTX 3090, driver 621.01 | `"cuda"` on Linux can be tested on the real GPU here |
| GPU devices | `/dev/dxg` (WSL's), no `/dev/dri` | Vulkan on the GPU needs a native Linux |
| Node.js | not installed (nor Python); gcc is | Node 26 to install ([below](#what-to-install)) |
| CI | Ubuntu runners; CI installs Mesa's lavapipe already (for Dawn) | the `vulkan` category can run there |

So this machine tests on Linux: all of `"vulkan"` but the matrix units, in software (as CI will); and all of `"cuda"` on the RTX 3090, through WSL. `"vulkan"` on a real GPU under Linux needs a native Linux ([open question 1](#open-questions)).

## What to install

| Where | What | Why |
| --- | --- | --- |
| WSL on this machine | Node 26.9 or later through nvm, in the user's home (nothing system-wide) | to run the backends and their tests on Linux |
| WSL, optional | `vulkan-tools` (`vulkaninfo`), the Vulkan SDK's `spirv-val` (Debian: `spirv-tools`) | to see a device's features, to check our SPIR-V |
| A native Linux, for part A's GPU tests | a distribution's current release with Mesa 25 or later (AMD, Intel, NVK) or NVIDIA's driver R580 or later; `libvulkan1` | Vulkan on a real GPU |
| A user on Linux | Node 26.9 or later; for `"vulkan"` the loader and a driver (most desktops have both); for `"cuda"` NVIDIA's driver; membership of `render` where the GPU's node needs it | |

`npm run dependency` learns both: `--check` tells whether the loader, a Vulkan device and `libcuda.so.1` are there and whether the user may open `/dev/dri`, and prints the command for root where a package is missing (`apt-get install libvulkan1 mesa-vulkan-drivers`, the group), as it does for the browsers' system libraries.

## Part A: Vulkan on Linux

Right after `"vulkan"`'s step 5 on Windows.

1. **The library and its messages.** `libvulkan.so.1` (not `libvulkan.so`, which only the development package installs); a missing loader, no device, and `VK_ERROR_INITIALIZATION_FAILED` where `/dev/dri` is closed each refused by name, with what to install or which group to join. A software device (lavapipe, `VK_PHYSICAL_DEVICE_TYPE_CPU`) is passed over by `"auto"` and taken where named, and the tests take it.
2. **Every case on lavapipe**, in WSL: the `vulkan` category whole, the conformance sweep, the training cases; the matrix-unit kernels skip there by the device's features, with their reason. **Done when** they pass in WSL as on Windows.
3. **CI.** The `vulkan` category on the Ubuntu runner, on lavapipe; under `GRADWEAVER_STRICT` a missing Vulkan device fails it there, as WebGPU's on SwiftShader does. The first native backend tested on every CI run. **Done when** CI runs it (CI is started by hand: `gh workflow run ci.yml`).
4. **A real GPU under Linux** ([open question 1](#open-questions)): the RTX 3090 with NVIDIA's driver and with NVK, and AMD or Intel where one is at hand; the conformance sweep and the benchmarks beside Windows' on the same GPU. **Done when** they pass, and what differs from Windows is written here.
5. **Documents.** The README's platform table, the website's backends page, `backend-features.md`, `docs/architecture/vulkan.md`: Linux as tested.

### Part A: what was found

Done on 2026-12-15 in WSL2 on this machine (Debian 13, Mesa 25.0.7's lavapipe; Node 26.13 unpacked into the home, `~/.local/share/gradweaver-node/`, nothing system-wide), but for item 4.

- **The same code runs**, with nothing changed for Linux but messages: the loader is `libvulkan.so.1` (named since the backend's step 1, which also names the group `render` where Vulkan cannot open a GPU); where Vulkan finds no GPU, the message now says what to install and which group to join (`driverHint()` in `device/instance.js`). lavapipe is a device like any other but for `"auto"`, which passes over a CPU device.
- **Every case on lavapipe:** the `vulkan` category whole, strict: 290 pass, one skips. lavapipe holds no buffer past 2 GiB, so the case of a value of 2.5 GiB skips by the device's limit (`skipCase()` of the cases, `device.largestBuffer`); the products case takes lavapipe's largest blocks, 4 × 4 (its 32 KB of workgroup memory holds no tiles of 128 in f64). 51 s with Mesa's shader cache warm, 351 s cold.
- **A driver's bug:** lavapipe's `RoundEven` of f64 rounded some halves the wrong way (1.5 to 1 beside some values in the same vector, to 2 beside others), so `round`, casts of float64 to packed integers and `quantize` of float64 failed the sweep. The compiler now calculates f64's `round()` itself from `floor()`, exact for every double, on every device (`wgsl/builtins.js`); a case of the compiler holds it to round-half-to-even, -0 included.
- **`spirv-val`** (Debian's `spirv-tools`, unpacked without root): all 15,236 distinct SPIR-V modules that the `vulkan` category builds (every kernel it runs, every dtype, a device with every optional feature and one with none) are valid for Vulkan 1.3. The unit tests now validate the element-wise kernel of every op in every dtype (about 290) beside the helpers, where `spirv-val` is on the PATH; CI installs `spirv-tools`.
- **CI:** the workflow runs the `vulkan` category last, on Node 26, on the lavapipe it installs, under `GRADWEAVER_STRICT`, which now fails where Node has `node:ffi` and finds no Vulkan device (a Node without it, as the steps on Node 24, still skips). CI is started by hand, and had not run it yet. *Since (2026-12-26):* CI runs whole, the repository public, its jobs side by side; the `vulkan` category is a job of its own (Node 26, lavapipe, `spirv-tools`), which failed in its first two runs and has passed in every run since (runs 120 to 129, to 2026-12-30): item 3 is done.
- **Documents** (item 5): the README's tables, the website's backends and home pages, `backend-features.md` and `docs/architecture/vulkan.md` say Linux, tested on lavapipe.
- **Not done:** item 4, a GPU under a native Linux (none here: [open question 1](#open-questions)); `npm run dependency -- --check` does not yet tell whether the user may open `/dev/dri` ([What to install](#what-to-install)).

## Part B: CUDA on Linux

Right after `"cuda"`'s step 6 on Windows.

1. **The library and its messages.** `libcuda.so.1` (in WSL found on its library path, `/usr/lib/wsl/lib`); a missing driver, or `CUDA_ERROR_NO_DEVICE`, refused by name.
2. **Every case on the RTX 3090 through WSL**, and the benchmarks beside Windows': WSL runs on Windows' driver, so this is the CUDA profile's Linux code on the same driver. **Done when** they pass.
3. **A native Linux,** with the same GPU (open question 1) and NVIDIA's Linux driver: the cases and benchmarks. **Done when** they pass, and differences are written here.
4. **Documents**, as part A's.

### Part B: what was found

Items 1, 2 and 4 are done (2026-12-16), in WSL on this machine; item 3, a native Linux, waits for one ([open question 1](#open-questions)), as part A's item 4 does. The findings are those of [the CUDA plan's step 7](2026-12-15-cuda-backend.md#step-7-linux-what-was-found): every case of the `cuda` category passes on the RTX 3090 through WSL, on Windows' driver, the benchmarks reach the same results to every digit at about Windows' speed, and `"auto"` takes `"cuda"` on Linux too. Nothing of the backend is Linux's alone but the library's name (`libcuda.so.1`, which WSL puts on the library path from `/usr/lib/wsl/lib`) and the messages of a missing driver or GPU, which say what Linux needs.

## Decisions

Proposed; each is the owner's to change.

1. **One code for both systems:** nothing of a backend is written for Windows alone; the system-dependent part is the library's name, how it is looked for, and the messages. Each backend's Windows steps keep to this, so that Linux adds no second path.
2. **The order:** each backend on Linux right after it works on Windows ([above](#goal)), the owner's (2026-12-15).
3. **x64 first;** arm64 Linux where a machine is at hand ([open question 3](#open-questions)).
4. **WSL2 for what it can test:** `"cuda"` on the real GPU, `"vulkan"` in software; a native Linux for `"vulkan"` on a GPU.
5. **CI on lavapipe** for `"vulkan"`: every run tests it, without a GPU; `"cuda"` has no CI (no GPU runner), as decided in its plan.
6. **Nothing installed by the library:** missing packages and groups are said, with the command, not done; `npm run dependency` does it for the developers' machines, as for everything else.

## Risks

- **No native Linux at hand** for Vulkan on a GPU: until there is one, Linux is tested in software and through WSL only ([open question 1](#open-questions)).
- **Distributions differ** in where the loader and drivers are, how old Mesa is (an LTS release can lag a year: Vulkan 1.3 and cooperative matrices need a recent one), and how the GPU's nodes are opened. Mitigated by the messages and `npm run dependency`.
- **lavapipe is not a GPU:** it has no matrix units, other subgroup sizes, and other timing; passing on it does not prove a GPU's driver right.
- **Two drivers for one NVIDIA GPU** (NVIDIA's and NVK) may both be installed: the device is chosen by name or index, as on Windows.

## Open questions

1. **A native Linux with a GPU:** dual-boot this machine (the RTX 3090), install Linux on the GTX 1660 Ti's machine, or another machine?
2. **Distributions to promise:** proposed, the current Ubuntu LTS and Debian stable (as CI and WSL have), and what a user reports beyond them.
3. **arm64:** is a Jetson (CUDA and Vulkan) or a Raspberry Pi 5 (Vulkan 1.3 on V3DV) at hand, or wanted?
