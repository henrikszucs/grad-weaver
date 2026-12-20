// Fixed bugs of the GPU backends' kernels that show in what they are written as, without a GPU:
// the shaders of WebGPU, which "vulkan" and "cuda" run too (src/backend/webgpu/shaders/), and the
// PTX that "cuda" writes of them (src/backend/cuda/ptx/). Their values are the GPU cases'.

import assert from "node:assert/strict";
import { test } from "node:test";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { conv2dKernelGradientTiledPasses, convTiledShader, normalizeGradPasses, reduceSplitPasses, variancePasses } from "../../../src/backend/webgpu/shaders/index.js";
import { onePass } from "../../../src/backend/webgpu/shaders/last-workgroup.js";
import { columnsOf } from "../../../src/backend/webgpu/shaders/groups.js";
import { splitting } from "../../../src/backend/webgpu/shaders/split-product.js";

// An RTX 3090's target on "cuda".
const TARGET = targetOf({ "capability": [8, 6], "warpSize": 32, "sharedPerBlock": 49152, "multiprocessors": 82, "maxThreadsPerBlock": 1024 }, "9.5");
const f32 = (shape) => ({ shape, "dtype": "float32" });
const SETTINGS = { "strides": [1, 1], "padding": "same", "dilations": [1, 1], "groups": 1, "pads": null };

test("normalizeGrad sums a group of more than 256 elements with workgroups, not one invocation", () => {
    // ResNet-50's batch normalization of 16 x 14 x 14 images of 256 channels: 256 groups of 3136
    // elements took one invocation each, 2.5 ms a dispatch on "cuda" (0.09 since). They are
    // columns now: workgroups of 64 columns by a chunk of rows, then each group's chunks added up.
    const shape = [16, 14, 14, 256];
    const node = { "op": "normalizeGrad", "attrs": { "axes": [0, 1, 2], "epsilon": 0.001 }, "inputs": [f32(shape), f32([256]), f32(shape), f32([256]), f32([256])], "output": f32(shape) };
    const { passes } = normalizeGradPasses(node, TARGET);
    assert.equal(passes.length, 3, "the chunks' sums, each group's sum of them, then the gradient");
    assert.ok(passes[0].workgroups[0] * passes[0].workgroups[1] >= 64, `${passes[0].workgroups} workgroups`);
    assert.match(passes[0].source, /workgroupBarrier\(\);/, "which add their invocations' sums up together");
    assert.doesNotMatch(passes[0].source, /for \(var e = 0u; e < 3136u; e\+\+\)/, "not one invocation over the whole group");
});

test("the variance of groups of no elements writes NaN, on a device whose sums take one pass too", () => {
    // On "vulkan" and "cuda", whose targets have the device's fence, the variance of x of [0, 4]
    // over its first axis took the one pass of moments, which wrote nothing for groups of no
    // elements: lavapipe gave 2.8e-45 and 4.3e37 (whatever its memory held), the RTX 3090 NaN by
    // chance. Now such groups get one pass that writes NaN, as the host's 0 / 0, on every target.
    assert.ok(onePass(TARGET, "f32", 2), "the target takes the one pass for variances");
    for (const [shape, axes] of [[[0, 4], [0]], [[3, 0, 2], [1]], [[0, 4], [0, 1]]]) {
        const output = shape.filter((_, axis) => !axes.includes(axis));
        const node = { "op": "variance", "attrs": { axes }, "inputs": [f32(shape)], "output": f32(output) };
        const { passes } = variancePasses(node, TARGET);
        assert.equal(passes.length, 1, `${shape} over ${axes}: one pass`);
        assert.match(passes[0].source, /output0\[item\] = bitcast<f32>\(0x7fc00000u/, `${shape} over ${axes}: NaN written`);
        assert.doesNotMatch(passes[0].source, /atomic/, `${shape} over ${axes}: no counters`);
        compileWgsl(passes[0].source, TARGET);
    }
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

test("the groups of a reduction over the leading axes are columns, which neighbouring invocations walk side by side", () => {
    // A batch normalization's channels: 64 columns of 16 x 56 x 56 rows, a workgroup of 64 columns
    // by 4 rows; 70 columns are two blocks; few columns take more rows a workgroup.
    const channels = columnsOf([16, 56, 56, 64], [0, 1, 2], 64, 16 * 56 * 56);
    assert.deepEqual([channels.columns, channels.rows, channels.blocks], [64, 4, 1]);
    assert.ok(channels.chunks > 1 && channels.chunkRows % channels.rows === 0 && channels.chunks * channels.chunkRows >= 16 * 56 * 56, JSON.stringify(channels));
    assert.deepEqual([columnsOf([2, 16, 16, 70], [0, 1, 2], 70, 512).blocks, columnsOf([2, 32, 32, 4], [0, 1, 2], 4, 2048).rows], [2, 64]);
    // Not columns: axes that do not lead, all of them, or groups too small to split.
    assert.equal(columnsOf([16, 56, 56, 64], [1, 2], 16 * 64, 56 * 56), null);
    assert.equal(columnsOf([16, 56, 56, 64], [0, 1, 2, 3], 1, 16 * 56 * 56 * 64), null);
    assert.equal(columnsOf([2, 8, 8, 64], [0, 1, 2], 64, 128), null);
});

test("a split product and a split sum in float64 keep their partial sums in 8 bytes each, and PTX moves a tile's vec4<f64> as two 128-bit halves", () => {
    // ResNet-18 trained in float64 on "vulkan" and "cuda" (the model zoo, step 1): the scratch
    // memory of split products and split sums was sized at 4 bytes a value, so float64's partial
    // sums were written past its end: the device was lost on the RTX 3090, lavapipe crashed, and a
    // training step changed after a prediction (which moved where its values were). And "cuda"
    // wrote a tile's vec4<f64> in workgroup memory as one 256-bit load, which ptxas refuses before
    // sm_100.
    const f64 = (shape) => ({ shape, "dtype": "float64" });
    const gradient = { "op": "conv2dKernelGradient", "attrs": { "size": [3, 3], ...SETTINGS }, "inputs": [f64([32, 8, 8, 64]), f64([32, 8, 8, 64])], "output": f64([3, 3, 64, 64]) };
    const split = conv2dKernelGradientTiledPasses(gradient, TARGET);
    assert.ok(split.passes.length === 2 && split.passes[0].count > 3 * 3 * 64 * 64, "the sums split into chunks");
    assert.equal(split.scratch, 8 * split.passes[0].count, "8 bytes a partial sum");
    const { ptx } = writePtx(compileWgsl(split.passes[0].source, TARGET).words, TARGET);
    assert.match(ptx, /ld\.shared\.v2\.f64 \{[^}]*\}, \[%\w+\+16\];/, "the second half of a vec4<f64>, 16 bytes on");
    assert.doesNotMatch(ptx, /\.v4\.(f64|b64|u64|s64) /, "no 256-bit load or store");
    const sum = { "op": "reduceSum", "attrs": { "axes": [0] }, "inputs": [f64([65536, 4])], "output": f64([4]) };
    const sums = reduceSplitPasses(sum, TARGET);
    assert.equal(sums.passes.length, 2, "two passes: f64 has no one-pass sums");
    assert.equal(sums.scratch, 8 * sums.passes[0].count, "8 bytes a partial sum");
});
