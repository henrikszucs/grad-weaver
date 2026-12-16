// Fixed bugs of the GPU backends' kernels that show in what they are written as, without a GPU:
// the shaders of WebGPU, which "vulkan" and "cuda" run too (src/backend/webgpu/shaders/), and the
// PTX that "cuda" writes of them (src/backend/cuda/ptx/). Their values are the GPU cases'.

import assert from "node:assert/strict";
import { test } from "node:test";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { convTiledShader, normalizeGradPasses } from "../../../src/backend/webgpu/shaders/index.js";

// An RTX 3090's target on "cuda".
const TARGET = targetOf({ "capability": [8, 6], "warpSize": 32, "sharedPerBlock": 49152, "multiprocessors": 82, "maxThreadsPerBlock": 1024 }, "9.5");
const f32 = (shape) => ({ shape, "dtype": "float32" });
const SETTINGS = { "strides": [1, 1], "padding": "same", "dilations": [1, 1], "groups": 1, "pads": null };

test("normalizeGrad sums a group of one chunk but more than 256 elements with a workgroup, not one invocation", () => {
    // ResNet-50's batch normalization of 16 x 14 x 14 images of 256 channels: 256 groups of 3136
    // elements took one invocation each, 2.5 ms a dispatch on "cuda" (0.09 since).
    const shape = [16, 14, 14, 256];
    const node = { "op": "normalizeGrad", "attrs": { "axes": [0, 1, 2], "epsilon": 0.001 }, "inputs": [f32(shape), f32([256]), f32(shape), f32([256]), f32([256])], "output": f32(shape) };
    const { passes } = normalizeGradPasses(node, TARGET);
    assert.equal(passes.length, 2, "the sums, then the gradient: no second pass of partial sums");
    assert.deepEqual(passes[0].workgroups, [256, 1, 1], "a workgroup a group");
    assert.match(passes[0].source, /workgroupBarrier\(\);/, "which adds its invocations' sums up together");
    assert.doesNotMatch(passes[0].source, /for \(var e = 0u; e < 3136u; e\+\+\)/, "not one invocation over the whole group");
});

test("a tiled product's loads of a tile index it without their offsets, which a compiler need not see through", () => {
    // ResNet-50's convolutions of 56 x 56 images, which took the row of each load apart four times.
    const node = { "op": "conv2d", "attrs": SETTINGS, "inputs": [f32([16, 56, 56, 64]), f32([3, 3, 64, 64])], "output": f32([16, 56, 56, 64]) };
    const { source } = convTiledShader(node, TARGET);
    assert.doesNotMatch(source, /\(invocation \+ \d+u\) [%/]/, "no (invocation + 256u) % 64u");
    assert.match(source, /let mLocal = invocation \/ 16u \+ 16u;/, "the second load's row, as the first's and 16");
});

test("PTX holds a kernel's variables in registers where a literal operand has a variable's number, and divides by 1 not at all", () => {
    // conv2dTranspose at cifar10-cnn's second convolution: GLSL.std.450's instruction 50 (Fma)
    // was taken for its variable of id 50, which went to local memory; and its stride of 1 is a
    // signed division by 1, which ptxas does not fold (0.36 ms a dispatch, 0.25 since).
    const node = { "op": "conv2dTranspose", "attrs": { "size": [16, 16], ...SETTINGS }, "inputs": [f32([128, 16, 16, 64]), f32([3, 3, 32, 64])], "output": f32([128, 16, 16, 32]) };
    const { source } = convTiledShader(node, TARGET);
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, TARGET);
    assert.doesNotMatch(ptx, /\.local /, "no variable in local memory");
    assert.doesNotMatch(ptx, /(div|rem)\.s32 %r\d+, %r\d+, 1;/, "no signed division by 1");
});
