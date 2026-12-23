// What the kernels of a Vulkan device are made for (its `target`): the optional features it was
// opened with, how many bytes of push constants a kernel takes, the GPU's subgroup size, the
// grids of workgroups and how many keep it busy, the largest block of a product's results an
// invocation takes, the float controls by width (NaN, the infinities and -0 kept; subnormal
// numbers kept), that it has a fence of the device's scope (the compiler's deviceFence(): a split
// sum's last workgroup adds up the others' sums, in one pass), and the Shader that the shaders of
// the "webgpu" backend are built with for it (shaderFor(), ../../webgpu/wgsl/shader.js).

import { Shader } from "../kernels/shader.js";

// The push constants of a kernel: as many as the device has, up to 256 bytes (Vulkan promises
// 128). Each buffer of a kernel takes 8 bytes of them (its address); 16 are kept for its sizes.
const PUSH_BYTES = 256;

// Workgroups per dimension of a grid: as WebGPU's limit, so that an invocation's index, x plus y
// times the grid's width in invocations, is a u32.
const MAX_WORKGROUPS = 65535;

// The workgroups that keep a GPU busy, which the tiled products' blocks are made for: fewer than
// WebGPU's 256, since a dispatch costs less here (Shakespeare's step 7% faster, the others the same);
// and those that a product's or a convolution's sums are split into chunks for, WebGPU's (fewer
// split too much: the CIFAR-10 CNN's step 15% slower).
const PARALLEL_WORKGROUPS = 64;
const SPLIT_WORKGROUPS = 256;

// Workgroup memory that tiles of 128 for blocks of 8 x 8 take (tiled.js: two tiles of 16 x 33
// vec4s), of f64: a device with as much takes those blocks, one with less those of 4 x 4.
const LARGE_TILES_BYTES = 2 * 16 * 33 * 32;

/** The target of a device of `physical` (device/properties.js) opened with `features`. */
export function targetOf(physical, features) {
    return Object.freeze({
        ...Object.fromEntries(["float64", "float16", "int16", "int8", "cooperativeMatrix", "bfloat16", "bfloat16Matrix", "matrixElements"].map((name) => [name, features.has(name)])),
        "pushBytes": Math.min(PUSH_BYTES, physical.limits.maxPushConstantsSize),
        "subgroupSize": physical.subgroupSize,
        // Whether compute shaders' subgroups shuffle (attention-tiles.js asks).
        "shuffles": physical.shuffles === true,
        "maxWorkgroups": Math.min(MAX_WORKGROUPS, physical.limits.maxComputeWorkGroupCount[0]),
        "parallelWorkgroups": PARALLEL_WORKGROUPS,
        "splitWorkgroups": SPLIT_WORKGROUPS,
        "largestBlock": physical.limits.maxComputeSharedMemorySize >= LARGE_TILES_BYTES ? 8 : 4,
        // The workgroup memory a kernel may take, as "cuda"'s target has it (attention-tiles.js asks).
        "sharedPerBlock": physical.limits.maxComputeSharedMemorySize,
        "signedZeroInfNanPreserve": physical.signedZeroInfNanPreserve,
        "denormPreserve": physical.denormPreserve,
        "deviceFence": true,
        // A recurrent layer's products in 16 bits read the recurrent kernel from a copy rounded to
        // them (../../webgpu/shaders/recurrent.js): rounded as they were loaded, NVIDIA's compiler took
        // the forward kernel twice as long.
        "roundedCopy": true,
        Shader
    });
}
