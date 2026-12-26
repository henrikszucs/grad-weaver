// Fixed bugs of the GPU backends' kernels that show in what they are written as, without a GPU:
// the shaders of WebGPU, which "vulkan" and "cuda" run too (src/backend/webgpu/shaders/), and the
// PTX that "cuda" writes of them (src/backend/cuda/ptx/). Their values are the GPU cases'.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Random } from "../../../src/core/random.js";
import { ERF_F32 } from "../../../src/backend/gpu/math.js";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { Op } from "../../../src/backend/vulkan/spirv/enums.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { offsetExpression } from "../../../src/backend/webgpu/wgsl/index.js";
import { MATH } from "../../../src/backend/webgpu/wgsl/math.js";
import { erf } from "../../../src/ops/reference/functions.js";
import { argSortPasses, conv2dKernelGradientTiledPasses, convTiledShader, normalizeGradPasses, reduceSplitPasses, variancePasses } from "../../../src/backend/webgpu/shaders/index.js";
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

test("normalizeGrad of groups that one workgroup adds up takes one pass: a layer normalization's over its channels", () => {
    // ConvNeXt-Tiny's layer normalizations, over 96 to 768 channels: a pass of one invocation a
    // group, which read the group's elements one after another, then one of an invocation an
    // element; 2.3 times as long on "cuda" as on "vulkan". Its bfloat16 step took 97.8 ms on
    // "vulkan" and 126.9 on "cuda", 89.8 and 104.6 since (with the offsets of the next test).
    for (const shape of [[64, 56, 56, 96], [64, 7, 7, 768]]) {
        const kept = [...shape.slice(0, 3), 1];
        const node = { "op": "normalizeGrad", "attrs": { "axes": [3], "epsilon": 1e-6 }, "inputs": [f32(shape), f32([shape[3]]), f32(shape), f32(kept), f32(kept)], "output": f32(shape) };
        const { passes } = normalizeGradPasses(node, TARGET);
        assert.equal(passes.length, 1, `${shape}: one pass`);
        assert.match(passes[0].source, /@workgroup_size\(64\)/, `${shape}: a workgroup a group`);
        assert.match(passes[0].source, /input3\[\(at \/ \d+u\)\]/, `${shape}: the group's mean read at (at / channels)`);
        writePtx(compileWgsl(passes[0].source, TARGET).words, TARGET);
    }
});

test("an offset takes neighbouring dimensions that the data walks as one as one, and is the same at every index", () => {
    // A layer normalization's statistics were read at (i / 301056u) * 3136u + ((i / 5376u) % 56u)
    // * 56u + ((i / 96u) % 56u), each element of its normalizeGrad's.
    assert.equal(offsetExpression("i", [64, 56, 56, 96], [3136, 56, 1, 0]), "(i / 96u)");
    assert.equal(offsetExpression("g", [64, 56, 56], [301056, 5376, 96]), "g * 96u");
    assert.equal(offsetExpression("i", [8, 1, 16], [16, 5, 1]), "i");
    assert.equal(offsetExpression("i", [4, 8], [1, 4]), "(i / 8u) + (i % 8u) * 4u");
    assert.equal(offsetExpression("i", [3, 4, 5], [0, 0, 0]), "0u");
    const random = new Random(11, "offsets");
    const below = (n) => Math.floor(random.uniform() * n);
    const evaluate = (expression, i) => Function("i", `return ${expression.replace(/(\d+)u/g, "$1").replace(/\(i \/ (\d+)\)/g, "Math.floor(i / $1)")};`)(i);
    for (let trial = 0; trial < 400; trial++) {
        const shape = Array.from({ "length": 1 + below(5) }, () => [1, 2, 3, 4][below(4)]);
        const contiguous = shape.map((_, d) => shape.slice(d + 1).reduce((product, size) => product * size, 1));
        const steps = shape.map((_, d) => [0, contiguous[d], below(7)][below(3)]);
        const expression = offsetExpression("i", shape, steps);
        for (let i = 0; i < contiguous[0] * shape[0]; i++) {
            const want = shape.reduce((sum, size, d) => sum + (Math.floor(i / contiguous[d]) % size) * steps[d], 0);
            assert.equal(evaluate(expression, i), want, `${shape} by ${steps} at ${i}: ${expression}`);
        }
    }
});

test("erf's shader takes no branch, and its polynomials keep within 2 ulp of the reference erf over float32's values", () => {
    // ConvNeXt-Tiny's GELU, the work that finishes a product on the matrix units: fdlibm's
    // rational functions in three ranges, which a subgroup runs one after another where its values
    // differ, took 2.06 ms of a product of 0.32 on "vulkan" (0.58 since), its bfloat16 step 119 ms (98).
    assert.doesNotMatch(MATH.erfF32, /\bif\b|\/ /, "no branch and no division");
    const f = Math.fround;
    const fma = (a, b, c) => f(a * b + c);
    const horner = (coefficients, z) => coefficients.slice(0, -1).reduceRight((inner, c) => fma(inner, z, f(c)), f(coefficients.at(-1)));
    // As the shader calculates it, each fused multiply-add and exp rounded once.
    const erf32 = (x) => {
        const t = Math.abs(x);
        if (t < 1) {
            return fma(x, horner(ERF_F32.small, f(x * x)), x);
        }
        const large = f(1 - f(Math.exp(horner(ERF_F32.large, f(Math.min(t, 4) - ERF_F32.center)))));
        return x < 0 ? -large : large;
    };
    const ulp = (y) => 2 ** Math.max(Math.floor(Math.log2(Math.abs(f(y)))) - 23, -149);
    const view = new Float32Array(1);
    const bits = new Uint32Array(view.buffer);
    let worst = 0;
    for (let word = 0x33800000; word < 0x40900000; word += 997) {
        bits[0] = word;
        for (const x of [view[0], -view[0]]) {
            worst = Math.max(worst, Math.abs(erf32(x) - erf(x)) / ulp(erf(x)));
        }
    }
    assert.ok(worst <= 2, `${worst.toFixed(3)} ulp`);
    assert.equal(erf32(4.5), 1);
    assert.equal(erf32(-100), -1);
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

// argSort compared floats with <, which a GPU may answer for a subnormal number as for 0 in one
// comparison and not in the next (SwiftShader did, once): its passes order the values' bits as
// integers, rows in a workgroup's memory and those sorted in passes, and compare no floats at all.
test("argSort's passes hold no comparison of floats: they order the values' bits as integers", () => {
    const comparisons = new Set(Object.entries(Op).filter(([name]) => /^F(Ord|Unord)/.test(name)).map(([, opcode]) => opcode));
    for (const dtype of ["float32", "float64"]) {
        for (const [length, descending] of [[37, false], [9000, true]]) {
            const node = { "op": "argSort", "attrs": { "axis": 1, descending }, "inputs": [{ "shape": [2, length], dtype }], "output": { "shape": [2, length], "dtype": "int32" } };
            const { passes } = argSortPasses(node, TARGET);
            assert.equal(passes.length > 1, length > 4096, `${length} positions in ${passes.length} passes`);
            for (const { source } of passes) {
                const { words } = compileWgsl(source, TARGET);
                for (let at = 5; at < words.length; at += words[at] >>> 16) {
                    assert.ok(!comparisons.has(words[at] & 0xffff), `${dtype}: a float comparison, opcode ${words[at] & 0xffff}`);
                }
                writePtx(words, { "capability": TARGET.capability, "isa": TARGET.isa }, null);
            }
        }
    }
});
