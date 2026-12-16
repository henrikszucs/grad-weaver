// Fixed bugs of the GPU backends' kernels that show in what they are written as, without a GPU:
// the shaders of WebGPU, which "vulkan" and "cuda" run too (src/backend/webgpu/shaders/), and the
// PTX that "cuda" writes of them (src/backend/cuda/ptx/). Their values are the GPU cases'.

import assert from "node:assert/strict";
import { test } from "node:test";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { convTiledShader, normalizeGradPasses } from "../../../src/backend/webgpu/shaders/index.js";
import { splitting } from "../../../src/backend/webgpu/shaders/split-product.js";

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

test("a product's sum longer than 8,192 terms is split into chunks however many tiles it has, within an eighth of its first operand", () => {
    // GPT-2's scores' gradient into its last layer's input, [4096, 50257] x [50257, 768]: 768
    // tiles, enough for one pass, whose sums of 50,257 terms ran at 10 TFLOPS on "vulkan" (15.4 in
    // chunks: workgroups that walk long sums drift apart and share less of the GPU's cache).
    const options = { "workgroups": 256, "shortest": 64 };
    assert.equal(splitting(4096, 768, 50257, 1, options).chunks, 1);
    const long = splitting(4096, 768, 50257, 1, { ...options, "longest": 8192 });
    assert.equal(long.chunks, 7);
    assert.ok(long.chunk <= 8192 && long.chunk % 16 === 0, `${long.chunk}`);
    // Partial sums of 7 x 4096 x 768 values take less than an eighth of the 4096 x 50257 operand;
    // where they would take more, the sum stays whole (here 64 rows of 50,000 columns).
    assert.equal(splitting(64, 50000, 9000, 1, { ...options, "longest": 8192 }).chunks, 1);
    assert.equal(splitting(1024, 1024, 9000, 1, { ...options, "longest": 8192 }).chunks, 2);
});
