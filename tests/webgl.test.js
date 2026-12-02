// The WebGL backends in Node, which has no WebGL: both say they are not available, and "auto"
// passes over them. What does not need a GPU is tested here: the texture layout, how kernels
// share their scratch textures, the division that GLSL ES 1.00 shaders make in float arithmetic,
// and that the shaders of each dialect use only what it has. The cases that run them are in webgl-cases/, in a browser
// (browser-webgl.test.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import { webgl, webgl2 } from "../src/backend/webgl/index.js";
import { shareScratch } from "../src/backend/webgl/device/scratch.js";
import { textureLayout } from "../src/backend/webgl/device/textures.js";
import { elementwiseShaders } from "../src/backend/webgl/glsl/index.js";
import { broadcastShader, concatShader, conv2dBlockedPasses, conv2dKernelGradientBlockedPasses, conv2dKernelGradientPackedPasses, conv2dKernelGradientShader, conv2dPackedPasses, conv2dShader, conv2dTransposeBlockedPasses, conv2dTransposePackedPasses, conv2dTransposeShader, gatherShader, matmulBlockedPasses, matmulPackedPasses, matmulShader, randomUniformShader, reduceShader, scatterAddShader, sliceShader, transposeShader } from "../src/backend/webgl/shaders/index.js";
import { Random } from "../src/core/random.js";

test("in Node, neither WebGL backend is available, and addResource() says so", async () => {
    for (const backend of ["webgl2", "webgl"]) {
        assert.equal(await gw.backend.isAvailable(backend), false);
        await assert.rejects(gw.backend.addResource({ backend }), new RegExp(`Backend "${backend}" is not available in this runtime`));
    }
    assert.equal(await webgl2.isAvailable({ "auto": true }), false);
    // No GPU to choose from where there is no WebGL.
    assert.deepEqual(await gw.backend.listDevices("webgl2"), []);
    await assert.rejects(webgl.createDevice({ "resource": "x", "device": 0 }), /Backend "webgl" has no GPU 0\. Its GPUs .*: none here/);
    await assert.rejects(webgl.createDevice({ "resource": "x", "options": { "drawBuffers": 0 } }), /The options of the "webgl" backend are \{ drawBuffers, texels \}/);
    await assert.rejects(webgl.createDevice({ "resource": "x", "options": { "texels": "half" } }), /texels "floats" or "bytes"/);
    // Only WebGL 1 has a choice of texels.
    await assert.rejects(webgl2.createDevice({ "resource": "x", "options": { "texels": "bytes" } }), /The options of the "webgl2" backend are \{ drawBuffers \}/);
});

test("a texture holds every value in rows of a power-of-two width, as square as that allows", () => {
    for (const maxTextureSize of [8192, 16384]) {
        for (const count of [0, 1, 2, 3, 64, 65, 1000, 4097, 70000, 2 ** 24, 3 * 2 ** 26]) {
            const { width, height } = textureLayout(count, maxTextureSize);
            assert.ok(Number.isInteger(Math.log2(width)) && width <= maxTextureSize, `width ${width}`);
            assert.ok(width * height >= count && width * (height - 1) < Math.max(count, 1), `${width} x ${height} for ${count}`);
            if (count > maxTextureSize ** 2) {
                // More than a texture holds: the device refuses it (OutOfMemoryError).
                assert.ok(height > maxTextureSize);
                continue;
            }
            assert.ok(width >= Math.min(maxTextureSize, Math.sqrt(count)) && height <= Math.max(1, 2 * width) + 1, `${width} x ${height} for ${count}`);
        }
    }
});

test("kernels share scratch textures of a kind and width (\"webgl2\") or size (\"webgl\"), all of a class as large as the largest, a kernel's parts apart", () => {
    // allocate() as a device's: a texture of byteLength's values, whose layout textureLayout() gives.
    const made = [];
    const allocateOn = (texels) => (byteLength, layout) => {
        const kind = layout.packed && texels === "words" ? "words4" : texels;
        const buffer = { kind, "count": byteLength / (kind === "words" ? 4 : 16), ...textureLayout(byteLength / (kind === "words" ? 4 : 16), 16384) };
        made.push(buffer);
        return buffer;
    };
    // Words: 300 and 1,000 values have width 32; 5,000 width 128; packed parts of 300 and 1,000
    // texels (width 32 too), which a draw may write at once: all of one size.
    const requests = [
        { "byteLength": 4 * 300 },
        { "byteLength": 4 * 1000 },
        { "byteLength": 4 * 5000 },
        { "byteLength": 4 * 1000, "layout": { "parts": [{ "byteLength": 16 * 300, "packed": true }, { "byteLength": 16 * 1000, "packed": true }, { "byteLength": 4 * 900 }] } }
    ];
    const shared = shareScratch(requests, { "version": 2, "texels": "words", "maxTextureSize": 16384 }, allocateOn("words"));
    const [small, large, wide, { parts }] = shared.buffers;
    assert.equal(small, large);
    assert.deepEqual([small.kind, small.count, small.width, small.height], ["words", 1000, 32, 32]);
    assert.deepEqual([wide.count, wide.width], [5000, 128]);
    assert.equal(parts.length, 3);
    assert.notEqual(parts[0], parts[1]);
    assert.deepEqual(parts.map((part) => [part.kind, part.count, part.width, part.height]), [["words4", 1000, 32, 32], ["words4", 1000, 32, 32], ["words", 1000, 32, 32]]);
    assert.equal(parts[2], small);
    assert.deepEqual(shared.owned, made);
    assert.equal(shared.bytes, 4 * 1000 + 4 * 5000 + 2 * 16 * 1000);
    // GLSL ES 1.00 finds a texel by the height too: 300 values (32 x 10) and 1,000 (32 x 32) do
    // not share there.
    made.length = 0;
    // (A float texel takes 16 bytes.)
    const one = shareScratch([{ "byteLength": 16 * 300 }, { "byteLength": 16 * 1000 }], { "version": 1, "texels": "floats", "maxTextureSize": 16384 }, allocateOn("floats"));
    assert.notEqual(one.buffers[0], one.buffers[1]);
    assert.deepEqual(one.buffers.map((buffer) => [buffer.width, buffer.height]), [[32, 10], [32, 32]]);
});

test("GLSL ES 1.00's idiv() is the exact quotient below 2^24, in float32 arithmetic", () => {
    // As the shader calculates it, every operation rounded to float32.
    const f = Math.fround;
    const idiv = (a, b) => {
        let q = Math.floor(f(f(a + 0.5) / b));
        const r = f(a - f(q * b));
        if (r < 0) {
            q -= 1;
        } else if (r >= b) {
            q += 1;
        }
        return q;
    };
    const random = new Random(3, "idiv");
    for (let trial = 0; trial < 200000; trial++) {
        const b = 1 + random.below(trial % 2 === 0 ? 100 : 2 ** 20);
        const a = random.below(2 ** 24);
        assert.equal(idiv(a, b), Math.floor(a / b), `${a} / ${b}`);
    }
    // Multiples, and the numbers just below them, where a float quotient rounds up.
    for (const b of [3, 7, 12, 1000, 4095, 65537]) {
        for (const k of [1, 2, 3, 100, Math.floor((2 ** 24 - 1) / b)]) {
            assert.equal(idiv(k * b, b), k);
            assert.equal(idiv(k * b - 1, b), k - 1);
        }
    }
});

test("each dialect's shaders use only what it has: GLSL ES 1.00 has no integers, no texelFetch, no bits, also with bytes", () => {
    const value = (shape, dtype = "float32") => ({ shape, dtype });
    // A node of shapes, or of [shape, dtype] pairs.
    const node = (op, inputs, output, attrs = {}) => ({ op, "inputs": inputs.map((each) => (typeof each[0] === "number" ? value(each) : value(...each))), "output": typeof output[0] === "number" ? value(output) : value(...output), attrs });
    const conv = { "strides": [2, 1], "padding": "same" };
    const codebook = new gw.dtypes.Codebook({ "levels": [-1, -0.25, 0, 0.5, 2] }).name;
    // Element-wise work on every kind of dtype held on both: casts that round, wrap and saturate,
    // comparisons, selections, integer arithmetic and quantization, as one group.
    const members = [
        ["cast", [0], "float16"], ["cast", [0], "bfloat16"], ["cast", [0], codebook], ["cast", [0], "int4"],
        ["cast", [0], "int8"], ["cast", [0], "uint16"], ["cast", [0], "bool"], ["greater", [0, 1], "bool"],
        ["neg", [6], "int8"], ["abs", [6], "int8"], ["add", [7, 7], "uint16"], ["select", [8, 0, 1], "float32"],
        ["maximum", [6, 6], "int8"], ["quantize", [0, 1], "int8"]
    ];
    const typed = [value([64]), value([64]), ...members.map(([, , dtype]) => value([64], dtype))];
    const typedGroup = {
        "members": members.map(([op, inputs], position) => ({ op, inputs, "output": position + 2, "attrs": {} })),
        "inputs": [0, 1],
        "outputs": members.map((_, position) => position + 2)
    };
    const shaders = [
        [matmulShader, node("matmul", [[2, 3, 5], [2, 5, 4]], [2, 3, 4])],
        [reduceShader, node("reduceMax", [[3, 4, 5]], [3, 1, 5], { "axes": [1], "keepDims": true })],
        [reduceShader, node("reduceMean", [[3, 4, 5]], [5], { "axes": [0, 1], "keepDims": false })],
        [transposeShader, node("transpose", [[2, 3, 4]], [4, 2, 3], { "axes": [2, 0, 1] })],
        [broadcastShader, node("broadcastTo", [[3, 1]], [3, 7])],
        [sliceShader, node("slice", [[4, 6]], [4, 2], { "axis": 1, "start": 3, "size": 2 })],
        [concatShader, node("concat", [[2, 3], [2, 5]], [2, 8], { "axis": 1 })],
        [conv2dShader, node("conv2d", [[2, 7, 6, 3], [3, 3, 3, 4]], [2, 4, 6, 4], conv)],
        [conv2dTransposeShader, node("conv2dTranspose", [[2, 4, 6, 4], [3, 3, 3, 4]], [2, 7, 6, 3], { ...conv, "size": [7, 6] })],
        [conv2dKernelGradientShader, node("conv2dKernelGradient", [[2, 7, 6, 3], [2, 4, 6, 4]], [3, 3, 3, 4], { ...conv, "size": [3, 3] })],
        [matmulShader, node("matmul", [[[3, 5], "int8"], [[5, 4], "float16"]], [[3, 4], "float16"])],
        [matmulShader, node("matmulTransposed", [[5, 2, 3], [4, 5]], [2, 3, 4], { "axesA": [1, 2, 0], "axesB": [1, 0] })],
        [reduceShader, node("reduceMax", [[[3, 4], "int16"]], [[3], "int16"], { "axes": [1], "keepDims": false })],
        [reduceShader, node("reduceMax", [[[3, 0], "int8"]], [[3], "int8"], { "axes": [1], "keepDims": false })],
        [reduceShader, node("reduceMean", [[[3, 4], "uint8"]], [3], { "axes": [1], "keepDims": false })],
        [gatherShader, node("gather", [[[6, 3], "float16"], [[4], "uint8"]], [[4, 3], "float16"])],
        [gatherShader, node("gather", [[[6, 3], codebook], [[4], "int16"]], [[4, 3], codebook])],
        [scatterAddShader, node("scatterAdd", [[[4], "int8"], [4, 3]], [6, 3], { "rows": 6 })],
        [transposeShader, node("transpose", [[[2, 3], "bool"]], [[3, 2], "bool"], { "axes": [1, 0] })]
    ];
    const group = {
        "members": [{ "op": "tanh", "inputs": [0], "output": 2 }, { "op": "maximum", "inputs": [2, 1], "output": 3 }, { "op": "sigmoid", "inputs": [3], "output": 4 }],
        "inputs": [0, 1],
        "outputs": [3, 4]
    };
    const groupValues = [value([3, 1000]), value([1000]), value([3, 1000]), value([3, 1000]), value([3, 1000])];
    for (const [version, texels] of [[2, "words"], [1, "floats"], [1, "bytes"]]) {
        const target = { version, texels, "maxTextureSize": 16384, "maxDrawBuffers": version === 2 ? 8 : 1 };
        const sources = [
            ...shaders.map(([shader, each]) => shader(each, target)),
            ...[[group, groupValues], [typedGroup, typed]].flatMap(([each, values]) => elementwiseShaders(each, values, values.map((one) => one.shape), target).shaders.map((shader) => shader.source))
        ];
        if (texels !== "bytes") {
            // Four values a texel: not on bytes, which hold one.
            const packed = [
                conv2dPackedPasses(node("conv2d", [[2, 7, 6, 13], [3, 3, 13, 9]], [2, 4, 6, 9], conv), target),
                conv2dTransposePackedPasses(node("conv2dTranspose", [[2, 4, 6, 9], [3, 3, 13, 9]], [2, 7, 6, 13], { ...conv, "size": [7, 6] }), target),
                conv2dKernelGradientPackedPasses(node("conv2dKernelGradient", [[2, 7, 6, 13], [2, 4, 6, 9]], [3, 3, 13, 9], { ...conv, "size": [3, 3] }), target, 100),
                // In blocks, which write four textures at once.
                conv2dKernelGradientBlockedPasses(node("conv2dKernelGradient", [[2, 7, 6, 13], [2, 4, 6, 9]], [3, 3, 13, 9], { ...conv, "size": [3, 3] }), target, 100),
                conv2dBlockedPasses(node("conv2dBias", [[2, 7, 6, 13], [3, 3, 13, 9], [9]], [2, 4, 6, 9], { ...conv, "activation": "relu" }), target),
                conv2dTransposeBlockedPasses(node("conv2dTranspose", [[2, 4, 6, 9], [3, 3, 13, 9]], [2, 7, 6, 13], { ...conv, "size": [7, 6] }), target),
                // Whole, and in chunks, with dense's bias and activation.
                matmulPackedPasses(node("matmul", [[2, 3, 13], [2, 13, 4]], [2, 3, 4]), target),
                matmulPackedPasses(node("dense", [[3, 70], [70, 4], [4]], [3, 4], { "activation": "relu" }), target),
                matmulBlockedPasses(node("matmul", [[2, 6, 13], [2, 13, 5]], [2, 6, 5]), target),
                matmulBlockedPasses(node("matmulTransposed", [[13, 6], [5, 13]], [6, 5], { "axesA": [1, 0], "axesB": [1, 0] }), target),
                matmulBlockedPasses(node("dense", [[6, 70], [70, 5], [5]], [6, 5], { "activation": "relu" }), target)
            ];
            sources.push(...packed.flatMap(({ passes }) => passes.map((each) => each.source)));
        }
        if (version === 2) {
            sources.push(randomUniformShader(node("randomUniform", [[[], "uint32"]], [5, 7], { "seed": 3, "stream": "x" }), target));
        }
        for (const source of sources) {
            if (version === 2) {
                assert.ok(source.startsWith("#version 300 es\n"), source);
            } else {
                // No int (but the loop of a for), no integer operators, no WebGL 2 built-ins.
                assert.doesNotMatch(source, /\b(int|uint|ivec2|texelFetch|floatBitsToUint|uintBitsToFloat|layout)\b|%|>>|<<|[^&]&[^&]|#version/, source);
            }
        }
    }
});
