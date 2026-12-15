// What the kernels of a Vulkan device are made for (its `target`): the optional features it was
// opened with, how many bytes of push constants a kernel takes, the GPU's subgroup size, the
// grids of workgroups, the float controls by width (NaN, the infinities and -0 kept; rounding
// to nearest even; subnormal numbers kept), and the Shader that the shaders of the "webgpu"
// backend are built with for it (shaderFor(), ../../webgpu/wgsl/shader.js).

import { Shader } from "../kernels/shader.js";

// The push constants of a kernel: as many as the device has, up to 256 bytes (Vulkan promises
// 128). Each buffer of a kernel takes 8 bytes of them (its address); 16 are kept for its sizes.
const PUSH_BYTES = 256;

// Workgroups per dimension of a grid: as WebGPU's limit, so that an invocation's index, x plus y
// times the grid's width in invocations, is a u32.
const MAX_WORKGROUPS = 65535;

// The workgroups that keep a GPU busy: work is spread over at least this many where it can be
// (as WebGPU's device has it).
const PARALLEL_WORKGROUPS = 256;

/** The target of a device of `physical` (device/properties.js) opened with `features`. */
export function targetOf(physical, features) {
    return Object.freeze({
        ...Object.fromEntries(["float64", "float16", "int16", "int8"].map((name) => [name, features.has(name)])),
        "pushBytes": Math.min(PUSH_BYTES, physical.limits.maxPushConstantsSize),
        "subgroupSize": physical.subgroupSize,
        "maxWorkgroups": Math.min(MAX_WORKGROUPS, physical.limits.maxComputeWorkGroupCount[0]),
        "parallelWorkgroups": PARALLEL_WORKGROUPS,
        "signedZeroInfNanPreserve": physical.signedZeroInfNanPreserve,
        "denormPreserve": physical.denormPreserve,
        "roundingModeRTE": physical.roundingModeRTE,
        Shader
    });
}
