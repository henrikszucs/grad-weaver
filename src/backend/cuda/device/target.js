// What the kernels of a "cuda" device are made for (its `target`): those of the "vulkan" backend,
// whose shaders the device runs as PTX (../ptx/), so the target has what a Vulkan device's has
// (../../vulkan/device/target.js), as a GPU with every optional feature has it, and the GPU's
// own: its compute capability, multiprocessors, and the newest PTX ISA its kernels may use. PTX
// keeps NaN, the infinities, -0 and subnormal numbers in every width. The matrix units (cooperative
// matrices of float16 and bfloat16, which the writer of PTX writes as mma.sync, ../ptx/matrices.js)
// from compute capability 8.0 on, whose tensor cores take both; bfloat16 values only in them.

import { Shader } from "../../vulkan/kernels/shader.js";

// The push constants of a kernel, its one parameter: 256 bytes, of which 16 are kept for sizes,
// as on "vulkan".
export const PUSH_BYTES = 256;
const KEPT_BYTES = 16;

// Workgroups per dimension of a grid, as on "vulkan" and WebGPU.
const MAX_WORKGROUPS = 65535;

// The workgroups that keep the GPU busy, which the tiled products' blocks are made for, and those
// their sums are split into chunks for, as on "vulkan" (both measured on its RTX 3090).
const PARALLEL_WORKGROUPS = 64;
const SPLIT_WORKGROUPS = 256;

// Shared memory that tiles of 128 for blocks of 8 x 8 take (as on "vulkan").
const LARGE_TILES_BYTES = 2 * 16 * 33 * 32;

const EVERY_WIDTH = Object.freeze({ 16: true, 32: true, 64: true });

/** The features of the matrix units, as a "vulkan" device names them (../../vulkan/device/open.js). */
export const MATRIX_FEATURES = ["cooperativeMatrix", "bfloat16", "bfloat16Matrix", "matrixElements"];

/** The target of a device of `gpu` (instance.js) whose kernels may use PTX ISA `isa`. */
export function targetOf(gpu, isa) {
    return Object.freeze({
        "float64": true,
        "float16": true,
        "int16": true,
        "int8": true,
        ...Object.fromEntries(MATRIX_FEATURES.map((name) => [name, gpu.capability[0] >= 8])),
        "pushBytes": PUSH_BYTES,
        "subgroupSize": gpu.warpSize,
        // Warps shuffle (shfl.sync), as a "vulkan" device's subgroups may.
        "shuffles": true,
        "maxWorkgroups": MAX_WORKGROUPS,
        "parallelWorkgroups": PARALLEL_WORKGROUPS,
        "splitWorkgroups": SPLIT_WORKGROUPS,
        "largestBlock": gpu.sharedPerBlock >= LARGE_TILES_BYTES ? 8 : 4,
        "signedZeroInfNanPreserve": EVERY_WIDTH,
        "denormPreserve": EVERY_WIDTH,
        "deviceFence": true,
        // Split sums take one pass only where it saves two dispatches (the variance's):
        // ../../webgpu/shaders/last-workgroup.js.
        "onePassSaves": 2,
        Shader,
        "capability": gpu.capability,
        "multiprocessors": gpu.multiprocessors,
        "sharedPerBlock": gpu.sharedPerBlock,
        "maxThreadsPerBlock": gpu.maxThreadsPerBlock,
        isa
    });
}

/** The buffers one kernel takes: their addresses fill its push constants. */
export const MAX_BINDINGS = (PUSH_BYTES - KEPT_BYTES) / 8;
