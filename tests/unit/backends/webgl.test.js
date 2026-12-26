// The WebGL backends in Node, which has no WebGL: both say they are not available, and "auto"
// passes over them. What does not need a GPU is tested here: the texture layout, how kernels
// share their scratch textures, the division that GLSL ES 1.00 shaders make in float arithmetic,
// nearest's index there, what the shaders of a resize compare, and that the shaders of each
// dialect use only what it has. The cases that run them are in cases/webgl/, in a browser
// (browser-webgl.test.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import { shareScratch } from "../../../src/backend/webgl/device/scratch.js";
import { textureLayout } from "../../../src/backend/webgl/device/textures.js";
import { Glsl, elementwiseShaders } from "../../../src/backend/webgl/glsl/index.js";
import { argMaxShader, broadcastShader, concatPasses, conv2dBlockedPasses, conv2dKernelGradientBlockedPasses, conv2dKernelGradientPackedPasses, conv2dKernelGradientShader, conv2dPackedPasses, conv2dShader, conv2dTransposeBlockedPasses, conv2dTransposePackedPasses, conv2dTransposeShader, cumulativeSumShader, gatherShader, indexAddShader, indexMaxShader, indexSelectShader, matmulBlockedPasses, matmulPackedPasses, matmulShader, randomUniformShader, reduceShader, scatterAddShader, sliceShader, transposeShader } from "../../../src/backend/webgl/shaders/index.js";
import { fromPixelsSource } from "../../../src/backend/webgl/shaders/pixels.js";
import { nearestInFloats, nearestTables, tablesOf } from "../../../src/backend/webgl/shaders/sampling.js";
import { fromPixelsShader } from "../../../src/backend/webgpu/shaders/pixels.js";
import { Random } from "../../../src/core/random.js";
import { nearestIndex, resizing } from "../../../src/core/tensor/resize.js";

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

test("GLSL ES 1.00's idiv() is the exact quotient below 2^24, in float32 arithmetic, with a division off by up to 8 units in the last place", () => {
    // As the shader calculates it, every operation rounded to float32; the division moved by
    // `ulps` units in the last place (GLSL ES 1.00 promises no precision of it, and the probe allows
    // 2^-20: a quotient off by two units, 16777211 / 3, made 5592404 where one correction followed).
    const f = Math.fround;
    const idiv = (a, b, ulps = 0) => {
        const quotient = f(f(a + 0.5) / b);
        const ulp = quotient > 0 ? 2 ** (Math.floor(Math.log2(quotient)) - 23) : 2 ** -149;
        let q = Math.floor(f(quotient + ulps * ulp));
        // The remainder's quotient, its division off as much (relative to it).
        const rest = f(f(f(a - f(q * b)) + 0.5) / b);
        q += Math.floor(f(rest * (1 + Math.sign(ulps) * 2 ** -20)));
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
        for (const ulps of [0, 2.5, -2.5, 8, -8]) {
            assert.equal(idiv(a, b, ulps), Math.floor(a / b), `${a} / ${b}, ${ulps} units off`);
        }
    }
    // Multiples, and the numbers just below them, where a float quotient rounds up.
    for (const b of [3, 7, 12, 1000, 4095, 65537]) {
        for (const k of [1, 2, 3, 100, Math.floor((2 ** 24 - 1) / b)]) {
            for (const ulps of [0, 2.5, -2.5, 8, -8]) {
                assert.equal(idiv(k * b, b, ulps), k);
                assert.equal(idiv(k * b - 1, b, ulps), k - 1);
            }
        }
    }
    assert.equal(idiv(16777211, 3, 2), 5592403, "a quotient two units off");
});

test("nearest's index on GLSL ES 1.00 is the host's at any size: float arithmetic below 2^24, a table of the host's beyond", () => {
    // pixelFloorDivide((2t + 1 - target) * A + source * B, 2B) as the shader calculates it, every
    // operation rounded to float32 (shaders/sampling.js).
    const f = Math.fround;
    const inFloats = (t, target, source, [a, b]) => {
        const n = f(f(f(f(2 * t) + (1 - target)) * a) + f(source * b));
        const d = f(2 * b);
        let q = Math.floor(f(n / d));
        const r = f(n - f(q * d));
        if (r < 0) {
            q -= 1;
        } else if (r >= d) {
            q += 1;
        }
        return q;
    };
    const target1 = { "version": 1, "texels": "floats", "maxTextureSize": 4096, "maxDrawBuffers": 1 };
    // The index of every column as the "webgl" backend finds it: in floats, or from its table.
    const columns = (width, targetWidth, fit) => {
        const resize = resizing(width, 7, [5, targetWidth], fit, "nearest");
        const [table] = nearestTables(target1, { width, "height": 7 }, resize);
        assert.equal(table === null, nearestInFloats(targetWidth, width, resize.scales[0]));
        return Array.from({ "length": targetWidth }, (_, t) => {
            const host = Math.min(Math.max(nearestIndex(t, targetWidth, width, resize.scales[0]), 0), width - 1);
            const found = table === null ? Math.min(Math.max(inFloats(t, targetWidth, width, resize.scales[0]), 0), width - 1) : table.data[t * 4] + 256 * table.data[t * 4 + 1];
            return [host, found];
        });
    };
    // Sizes whose arithmetic passes 2^24, where float32 took a neighbouring pixel (3179 made 2649
    // wide: column 2646 took 3176, not 3175), and small ones.
    const sizes = [[3179, 2649], [7587, 4505], [3762, 7717], [3571, 5525], [5482, 6992], [6670, 3356], [4096, 3001], [14, 11], [14, 23], [14, 31], [4, 3], [640, 224], [3000, 2000]];
    const random = new Random(5, "nearest");
    for (let trial = 0; trial < 150; trial++) {
        sizes.push([1 + random.below(trial % 3 === 0 ? 400 : 8192), 1 + random.below(trial % 3 === 1 ? 400 : 8192)]);
    }
    let tables = 0;
    for (const [width, targetWidth] of sizes) {
        for (const fit of ["fill", "contain"]) {
            const found = columns(width, targetWidth, fit);
            assert.deepEqual(found.map(([, index]) => index), found.map(([host]) => host), `${width} made ${targetWidth}, ${fit}`);
        }
        tables += nearestInFloats(targetWidth, width, resizing(width, 7, [5, targetWidth]).scales[0]) ? 0 : 1;
    }
    assert.ok(tables > 20 && tables < sizes.length - 20, `${tables} of ${sizes.length} sizes read a table`);
    // What the table is for: there the float arithmetic is not the host's.
    assert.equal(nearestInFloats(2649, 3179, [3179, 2649]), false);
    assert.notEqual(inFloats(2646, 2649, 3179, [3179, 2649]), nearestIndex(2646, 2649, 3179, [3179, 2649]));
    // In lowest terms the numbers of 3000 made 2000 are small, and need none.
    assert.equal(nearestInFloats(2000, 3000, [3, 2]), true);
    // A table is laid out as a tensor's values, read by the shader's sampler after the image's;
    // GLSL ES 3.00 has ints, and no table.
    const large = resizing(3179, 2, [2, 2649], "fill", "nearest");
    const [table, rows] = nearestTables(target1, { "width": 3179, "height": 2 }, large);
    assert.deepEqual([table.width, table.height, table.count, table.data.length, rows], [64, 42, 2649, 64 * 42 * 4, null]);
    const options = { "count": 2649 * 2 * 4, "width": 3179, "height": 2, "channels": 4, "normalized": true, "dtype": "float32", "resize": large, "round": false };
    const source1 = fromPixelsSource(new Glsl(target1), options);
    assert.match(source1, /uniform highp sampler2D input1;\nfloat pixelIndex1\(float i\)/);
    assert.match(source1, /float ix = pixelIndex1\(tx\);\n\s+float iy = pixelFloorDivide\(/);
    assert.deepEqual(tablesOf(target1, { "width": 3179, "height": 2 }, large).length, 1);
    const target2 = { "version": 2, "texels": "words", "maxTextureSize": 4096, "maxDrawBuffers": 8 };
    assert.deepEqual(nearestTables(target2, { "width": 3179, "height": 2 }, large), [null, null]);
    assert.doesNotMatch(fromPixelsSource(new Glsl(target2), options), /input1/);
});

test("\"contain\" is told by a pixel's column and row in the shaders, and no shader shifts a negative int right", () => {
    const resize = resizing(28, 28, [9, 12], "contain", "bilinear");
    for (const interpolation of ["bilinear", "nearest", "area"]) {
        const options = { "count": 9 * 12 * 3, "width": 28, "height": 28, "channels": 3, "normalized": true, "dtype": "float32", "resize": { ...resize, interpolation }, "round": false };
        const webgl2Source = fromPixelsSource(new Glsl({ "version": 2, "texels": "words", "maxTextureSize": 4096, "maxDrawBuffers": 8 }), options);
        assert.ok(webgl2Source.includes("if (!(tx < 1 || tx > 9 || ty < 0 || ty > 8)) {"), `${interpolation}, GLSL ES 3.00`);
        const webgl1Source = fromPixelsSource(new Glsl({ "version": 1, "texels": "bytes", "maxTextureSize": 4096, "maxDrawBuffers": 1 }), options);
        assert.ok(webgl1Source.includes("if (!(tx < 1.0 || tx > 9.0 || ty < 0.0 || ty > 8.0)) {"), `${interpolation}, GLSL ES 1.00`);
        const { source } = fromPixelsShader({ "f16": false, "maxWorkgroups": 65535 }, { ...options, "resize": { ...resize, interpolation } });
        assert.ok(source.includes("if (!(tx < 1u || tx > 9u || ty < 0u || ty > 8u)) {"), `${interpolation}, WGSL`);
    }
    // bfloat16's rounding halves an exponent that can be negative: by a division.
    const group = { "members": [{ "op": "cast", "inputs": [0], "output": 1, "attrs": {} }], "inputs": [0], "outputs": [1] };
    const values = [{ "shape": [8], "dtype": "float32" }, { "shape": [8], "dtype": "bfloat16" }];
    const [{ source }] = elementwiseShaders(group, values, values.map((value) => value.shape), { "version": 2, "texels": "words", "maxTextureSize": 4096, "maxDrawBuffers": 8 }).shaders;
    assert.match(source, /scaled\(scaled\(units, \(\(\(power - 7\) \+ 512\) \/ 2 - 256\)\)/);
    assert.doesNotMatch(source, /power\) >>|\) >> 1/);
});

test("each dialect's shaders use only what it has: GLSL ES 1.00 has no integers, no texelFetch, no bits, also with bytes", () => {
    const value = (shape, dtype = "float32") => ({ shape, dtype });
    // A node of shapes, or of [shape, dtype] pairs.
    const node = (op, inputs, output, attrs = {}) => ({ op, "inputs": inputs.map((each) => (typeof each[0] === "number" ? value(each) : value(...each))), "output": typeof output[0] === "number" ? value(output) : value(...output), attrs });
    // Kernels get every attribute, resolved; dilated, for the index arithmetic of taps apart.
    const conv = { "strides": [2, 1], "padding": "same", "pads": null, "dilations": [1, 2], "groups": 1 };
    const grouped = { ...conv, "groups": 2 };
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
        [conv2dShader, node("conv2d", [[2, 7, 6, 3], [3, 3, 3, 4]], [2, 4, 6, 4], conv)],
        [conv2dTransposeShader, node("conv2dTranspose", [[2, 4, 6, 4], [3, 3, 3, 4]], [2, 7, 6, 3], { ...conv, "size": [7, 6] })],
        [conv2dKernelGradientShader, node("conv2dKernelGradient", [[2, 7, 6, 3], [2, 4, 6, 4]], [3, 3, 3, 4], { ...conv, "size": [3, 3] })],
        [conv2dShader, node("conv2d", [[2, 7, 6, 4], [3, 3, 2, 4]], [2, 4, 6, 4], grouped)],
        [conv2dTransposeShader, node("conv2dTranspose", [[2, 4, 6, 4], [3, 3, 2, 4]], [2, 7, 6, 4], { ...grouped, "size": [7, 6] })],
        [conv2dKernelGradientShader, node("conv2dKernelGradient", [[2, 7, 6, 4], [2, 4, 6, 4]], [3, 3, 2, 4], { ...grouped, "size": [3, 3] })],
        [matmulShader, node("matmul", [[[3, 5], "int8"], [[5, 4], "float16"]], [[3, 4], "float16"])],
        [matmulShader, node("matmulTransposed", [[5, 2, 3], [4, 5]], [2, 3, 4], { "axesA": [1, 2, 0], "axesB": [1, 0] })],
        [reduceShader, node("reduceMax", [[[3, 4], "int16"]], [[3], "int16"], { "axes": [1], "keepDims": false })],
        [reduceShader, node("reduceMax", [[[3, 0], "int8"]], [[3], "int8"], { "axes": [1], "keepDims": false })],
        [reduceShader, node("reduceMean", [[[3, 4], "uint8"]], [3], { "axes": [1], "keepDims": false })],
        [gatherShader, node("gather", [[[6, 3], "float16"], [[4], "uint8"]], [[4, 3], "float16"])],
        [gatherShader, node("gather", [[[6, 3], codebook], [[4], "int16"]], [[4, 3], codebook])],
        [scatterAddShader, node("scatterAdd", [[[4], "int8"], [4, 3]], [6, 3], { "rows": 6 })],
        [indexSelectShader, node("indexSelect", [[[2, 5, 3], "float16"], [[4], "int16"]], [[2, 4, 3], "float16"], { "axis": 1 })],
        [indexSelectShader, node("indexSelect", [[[2, 5], codebook], [[7], "uint8"]], [[2, 7], codebook], { "axis": -1 })],
        [indexAddShader, node("indexAdd", [[[2, 4, 3], "int8"], [[4], "int16"]], [[2, 6, 3], "int8"], { "axis": 1, "size": 6 })],
        [indexAddShader, node("indexAdd", [[4, 3], [[4], "uint8"]], [5, 3], { "axis": 0, "size": 5 })],
        [indexMaxShader, node("indexMax", [[[2, 4, 3], "int8"], [[4], "int16"]], [[2, 6, 3], "int8"], { "axis": 1, "size": 6 })],
        [indexMaxShader, node("indexMax", [[4, 3], [[4], "uint8"]], [5, 3], { "axis": 0, "size": 5 })],
        [cumulativeSumShader, node("cumulativeSum", [[2, 5, 3]], [2, 5, 3], { "axis": 1, "exclusive": false, "reverse": false })],
        [cumulativeSumShader, node("cumulativeSum", [[[4, 6], "int8"]], [[4, 6], "int8"], { "axis": -1, "exclusive": true, "reverse": true })],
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
        // concat in one draw, and in passes of as many inputs as a draw reads, each discarding the
        // pixels of the others.
        const joined = node("concat", [[2, 1], [2, 0], [2, 2], [2, 3]], [2, 6], { "axis": 1 });
        sources.push(...concatPasses(joined, target).passes.map((pass) => pass.source));
        const inPasses = concatPasses(joined, { ...target, "maxTextureUnits": 2 }).passes;
        assert.deepEqual(inPasses.map((pass) => pass.inputs), [[0, 2], [3]], "the inputs of each pass, of an empty one none");
        assert.ok(inPasses.every((pass) => pass.source.includes("discard;")), "each pass discards the pixels of the others");
        sources.push(...inPasses.map((pass) => pass.source));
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
        // argMax's result is int32, an index, which "webgl" holds as a whole float: its index was
        // an int there too, which GLSL ES 1.00 promises 11 bits of (mediump), for axes of up to 2^24.
        sources.push(argMaxShader(node("argMax", [[2, 5, 3]], [[2, 3], "int32"], { "axis": 1, "keepDims": false }), target));
        sources.push(argMaxShader(node("argMax", [[[4, 0], "int16"]], [[4], "int32"], { "axis": -1, "keepDims": false }), target));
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
