// The compiler's kernels for the CPU backend: kernel selection, the fast products and
// convolutions, gathering and random numbers, composite ops with kernels of their own or lowered,
// and rewrite rules. Each runs bit for bit as the interpreter, which the tests check.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import "../../../src/backend/js/index.js";
import { kernelNode, kernelTakes, listKernels, registerKernel, selectKernel } from "../../../src/backend/kernels.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { listRewrites, registerRewrite } from "../../../src/core/compiler/rewrite.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { compareWithInterpreter, CPU, cpuKernel, GENERATED, newGraph } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "test-device" });
const options = (extra = {}) => ({ "backend": CPU.name, device, ...extra });

// Runs a step both ways and checks that every result is identical, bit for bit (see
// compareWithInterpreter()). Returns the results of the compiled run as plain arrays.
const runBoth = (graph, step, feeds = {}, extra = {}) => compareWithInterpreter(graph, step, feeds, options(extra));

// --- Kernels ----------------------------------------------------------------------------------

test("every op has a general \"js\" kernel, and matmul has a faster one", () => {
    const names = listKernels("js").map((kernel) => kernel.name);
    for (const op of ["add", "matmul", "reduceSum", "transpose", "cast", "select", "dim", "broadcastTo"]) {
        assert.ok(names.includes(`js.${op}.reference`), op);
    }
    // Passthrough ops need no kernel: their result is their input's memory.
    assert.ok(!names.includes("js.reshape.reference"));
    assert.ok(names.includes("js.matmul.rows"));

    const node = { "op": "matmul", "attrs": {}, "inputs": [{ "shape": [2, 3], "dtype": "float32" }, { "shape": [3, 2], "dtype": "float32" }], "output": { "shape": [2, 2], "dtype": "float32" } };
    assert.equal(selectKernel(node, "js", device).name, "js.matmul.rows");
    assert.equal(selectKernel(node, "js", device, { "matmul": "js.matmul.reference" }).name, "js.matmul.reference");
    assert.throws(() => selectKernel(node, "js", device, { "matmul": "js.add.reference" }), /cannot run op "matmul" here. Kernels that can: js.matmul.reference, js.matmul.rows/);
    assert.throws(() => selectKernel(node, "nowhere", device), /Backend "nowhere" has no kernel for op "matmul"/);
});

test("the fast matmul kernel matches the reference bit for bit", () => {
    const random = new Random(3, "matmul");
    for (const dtype of ["float32", "float64", "int32", "uint8", "fp8_e4m3"]) {
        for (const [rows, inner, columns] of [[1, 1, 1], [3, 5, 2], [7, 4, 9], [2, 0, 3], [0, 3, 2]]) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [rows, inner], dtype);
            const b = ops.input("b", [inner, columns], dtype);
            const product = ops.matmul(a, b);
            const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 50));
            runBoth(graph, { "fetches": [product] }, {
                "a": [numbers(rows * inner), [rows, inner], dtype],
                "b": [numbers(inner * columns), [inner, columns], dtype]
            });
        }
    }
});

test("the fast matmul kernel matches the reference for a matrix applied to the last axis and for batches of products", () => {
    const random = new Random(4, "batched matmul");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 50));
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    for (const dtype of ["float32", "float64", "int32", "fp8_e4m3"]) {
        for (const [aShape, bShape] of [[[2, 3, 4], [4, 5]], [[2, 2, 3, 4], [2, 2, 4, 3]], [[3, 1, 4], [3, 4, 2]], [[2, 0, 3], [3, 2]], [[2, 3, 4], [2, 4, 0]]]) {
            const { graph, ops } = newGraph();
            const product = ops.matmul(ops.input("a", aShape, dtype), ops.input("b", bShape, dtype));
            runBoth(graph, { "fetches": [product] }, { "a": [numbers(count(aShape)), aShape, dtype], "b": [numbers(count(bShape)), bShape, dtype] });
        }
        // With the batch dimension: steps of a sequence times a matrix, and a product per sample.
        const { graph, ops } = newGraph();
        const sequence = ops.input("sequence", [BATCH, 3, 4], dtype);
        const fetches = [ops.matmul(sequence, ops.input("matrix", [4, 2], dtype)), ops.matmul(sequence, ops.input("own", [BATCH, 4, 5], dtype))];
        runBoth(graph, { fetches }, {
            "sequence": [numbers(24), [2, 3, 4], dtype],
            "matrix": [numbers(8), [4, 2], dtype],
            "own": [numbers(40), [2, 4, 5], dtype]
        });
    }
});

test("the products in blocks: full blocks, leftover rows and columns, transposes read where they are, bit for bit", () => {
    const random = new Random(12, "blocks");
    // An infinity first, then NaN now and then: a term added twice or not at all shows.
    const numbers = (count) => Array.from({ "length": count }, (_, index) => (index === 0 ? Infinity : random.below(25) === 0 ? NaN : random.normal() * 50));
    for (const dtype of ["float32", "float64", "int16", "fp8_e4m3", "int32"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 10], dtype);
        const g = ops.input("g", [BATCH, 7], dtype);
        const w = ops.input("w", [6, 10], dtype);
        const m = ops.input("m", [10, 9], dtype);
        const bias = ops.input("bias", [9], dtype);
        const sequence = ops.input("sequence", [BATCH, 5, 10], dtype);
        const fetches = [
            ops.matmul(x, ops.transpose(w)),            // [9, 6]: the right operand transposed
            ops.matmul(ops.transpose(x), g),            // [10, 7]: the left operand transposed
            ops.matmul(ops.transpose(g), x),            // [7, 10]
            ops.matmul(sequence, ops.transpose(w)),     // a sequence's rows times a transposed matrix
            ops.relu(ops.add(ops.matmul(x, m), bias))   // a Dense layer
        ];
        runBoth(graph, { fetches }, {
            "x": [numbers(90), [9, 10], dtype],
            "g": [numbers(63), [9, 7], dtype],
            "w": [numbers(60), [6, 10], dtype],
            "m": [numbers(90), [10, 9], dtype],
            "bias": [numbers(9), [9], dtype],
            "sequence": [numbers(450), [9, 5, 10], dtype]
        });
    }
});

test("a step that a backend cannot run fails when it is compiled", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const fetches = [ops.reduceSum(ops.matmul(x, ops.transpose(ops.reduceMean(x, [0], true))))];
    // A backend with nothing registered for these ops.
    assert.throws(() => new Executable(graph, { fetches }, { "backend": "empty", device }), /Backend "empty" has no general kernel for: reduceMean \(float32\), transpose \(float32\), matmul \(float32\), reduceSum \(float32\)/);
});

test("kernel selection: dtypes, features, limits, cost and ties", () => {
    const made = (name) => ({ "create": () => ({ "run": () => name }) });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.general", ...made("general"), "cost": () => 10 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.float32", "dtypes": ["float32"], ...made("float32"), "cost": () => 5 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.simd", "requires": ["simd"], ...made("simd"), "cost": () => 1 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.small", "supports": (node) => node.output.shape[0] <= 4, ...made("small"), "cost": () => 2 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.b", ...made("b"), "cost": () => 10 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.narrow", "dtypes": [{ "storage": "fp8_e4m3", "compute": "float16", "accumulate": "float32" }], ...made("narrow") });

    const node = (dtype, size) => ({ "op": "exp", "attrs": {}, "inputs": [{ "shape": [size], dtype }], "output": { "shape": [size], dtype } });
    const plain = { "features": new Set() };
    const simd = { "features": new Set(["simd"]) };

    assert.equal(selectKernel(node("float32", 100), "test", plain).name, "test.exp.float32");
    assert.equal(selectKernel(node("float32", 3), "test", plain).name, "test.exp.small");
    assert.equal(selectKernel(node("float32", 3), "test", simd).name, "test.exp.simd");
    // No dtype-specific kernel: the general ones tie on cost, and the name decides.
    assert.equal(selectKernel(node("float64", 100), "test", plain).name, "test.exp.b");
    assert.equal(selectKernel(node("fp8_e4m3", 100), "test", plain).name, "test.exp.narrow");

    assert.throws(() => registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.b", ...made("again") }), /already registered/);
    assert.throws(() => registerKernel({ "op": "nope", "backend": "test", "name": "test.nope", ...made("x") }), /Unknown op/);
    assert.throws(() => registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.broken" }), /needs a create/);
});

test("kernel dtype declarations: what the \"js\" kernels store, calculate and sum in, and casts around a kernel", () => {
    const host = { "features": new Set() };
    const gpu = { "features": new Set(), "hostMemory": false };
    const kernel = (name) => listKernels("js").find((each) => each.name === name);
    const takes = (name, dtype, on = host) => {
        const taken = kernelTakes(kernel(name), dtype, on);
        return taken && [taken.storage, taken.compute, taken.accumulate, taken.as];
    };
    // The general kernels take every dtype, as the reference calculates it: packed ones in their
    // host array's dtype, sums of floats in float64, integers wrapping in themselves.
    assert.deepEqual(takes("js.matmul.rows", "float32"), ["float32", "float32", "float64", "float32"]);
    assert.deepEqual(takes("js.matmul.rows", "float16"), ["float16", "float16", "float64", "float16"]);
    assert.deepEqual(takes("js.matmul.rows", "fp8_e4m3"), ["fp8_e4m3", "float32", "float64", "fp8_e4m3"]);
    assert.deepEqual(takes("js.reduceSum.rows", "int32"), ["int32", "int32", "int32", "int32"]);
    assert.deepEqual(takes("js.reduceSum.rows", "int5"), ["int5", "float64", "float64", "int5"]);
    assert.deepEqual(takes("js.add.reference", "bool"), ["bool", "bool", "bool", "bool"]);
    // A kernel of float32 takes a packed float the host holds in float32 by being cast around;
    // on a device with memory of its own, a float it stores in float32 (storageDType()); an
    // integer never.
    registerKernel({ "op": "exp", "backend": "test-cast", "name": "test.exp.f32", "dtypes": ["float32"], "create": () => ({ "run": () => null }) });
    const [f32] = listKernels("test-cast", "exp");
    const cast = { "storage": "bfloat16", "compute": "float32", "accumulate": "float32", "as": "float32" };
    assert.deepEqual(kernelTakes(f32, "bfloat16", host), cast);
    assert.equal(kernelTakes(f32, "bfloat16", gpu), null);
    const storing = { ...gpu, "storageDType": (dtype) => (dtype === "float16" ? "float16" : "float32") };
    assert.deepEqual(kernelTakes(f32, "bfloat16", storing), cast);
    assert.equal(kernelTakes(f32, "float16", storing), null);
    assert.equal(kernelTakes(f32, "int5", storing), null);
    assert.equal(kernelTakes(f32, "float16", host), null);
    assert.equal(kernelTakes(f32, "int5", host), null);
    // It sees the node as float32: its result and the inputs of the same dtype; `stored` is its own.
    const node = { "op": "exp", "attrs": {}, "inputs": [{ "shape": [3], "dtype": "bfloat16" }, { "shape": [3], "dtype": "int32" }], "output": { "shape": [3], "dtype": "bfloat16" } };
    assert.deepEqual(kernelNode(f32, node, host), { ...node, "inputs": [{ "shape": [3], "dtype": "float32" }, { "shape": [3], "dtype": "int32" }], "output": { "shape": [3], "dtype": "float32" }, "stored": "bfloat16" });
    assert.equal(selectKernel(node, "test-cast", host), f32);
    assert.throws(() => selectKernel(node, "test-cast", gpu), /no kernel for op "exp" with dtype bfloat16/);
    // A composite op's kernel is not: its reference rounds every value its decomposition stores.
    assert.deepEqual(takes("js.softmax.rows", "float32"), ["float32", "float32", "float64", "float32"]);
    assert.equal(takes("js.softmax.rows", "bfloat16"), null);
});

// --- Convolutions, gathering and random numbers -----------------------------------------------

test("the fast convolution kernels match the reference bit for bit", () => {
    const random = new Random(5, "conv");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 50));
    for (const dtype of ["float32", "float64", "int32", "uint8", "fp8_e4m3"]) {
        for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding] of [
            [4, 4, 3, 3, 2, 3, [1, 1], "valid"], [5, 6, 3, 2, 3, 2, [2, 2], "same"], [6, 5, 2, 3, 1, 4, [1, 2], "same"], [3, 3, 3, 3, 2, 2, [3, 3], "valid"]
        ]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [2, height, width, inChannels], dtype);
            const kernel = ops.input("kernel", [kernelHeight, kernelWidth, inChannels, outChannels], dtype);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape, dtype);
            const fetches = [
                result,
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], strides, padding)
            ];
            runBoth(graph, { fetches }, {
                "x": [numbers(2 * height * width * inChannels), [2, height, width, inChannels], dtype],
                "kernel": [numbers(kernelHeight * kernelWidth * inChannels * outChannels), [kernelHeight, kernelWidth, inChannels, outChannels], dtype],
                "gradient": [numbers(result.shape.reduce((a, b) => a * b, 1)), result.shape, dtype]
            });
        }
    }
});

test("the convolutions in blocks: full blocks, borders, strides and infinities at skipped taps, bit for bit", () => {
    const random = new Random(13, "conv blocks");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(25) === 0 ? NaN : random.normal() * 50));
    // Infinities at the corners of the images and of the kernel, which the border's taps skip:
    // a skipped tap added as zero times infinity would be NaN.
    const cornered = (count) => [Infinity, ...numbers(count - 2), -Infinity];
    for (const dtype of ["float32", "float64", "int16", "fp8_e4m3", "int32"]) {
        for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding] of [
            [9, 10, 3, 3, 4, 8, [1, 1], "same"], [9, 10, 3, 3, 8, 4, [1, 1], "valid"], [11, 9, 3, 2, 5, 6, [2, 2], "same"],
            [8, 9, 5, 5, 4, 5, [1, 2], "same"], [6, 13, 1, 1, 4, 8, [1, 1], "valid"]
        ]) {
            const { graph, ops } = newGraph();
            const xShape = [2, height, width, inChannels];
            const kernelShape = [kernelHeight, kernelWidth, inChannels, outChannels];
            const x = ops.input("x", xShape, dtype);
            const kernel = ops.input("kernel", kernelShape, dtype);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape, dtype);
            const fetches = [
                result,
                ops.relu(ops.add(ops.conv2d(x, kernel, strides, padding), ops.input("bias", [outChannels], dtype))),
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], strides, padding)
            ];
            const size = (shape) => shape.reduce((a, b) => a * b, 1);
            runBoth(graph, { fetches }, {
                "x": [cornered(size(xShape)), xShape, dtype],
                "kernel": [cornered(size(kernelShape)), kernelShape, dtype],
                "bias": [numbers(outChannels), [outChannels], dtype],
                "gradient": [cornered(size(result.shape)), result.shape, dtype]
            });
        }
    }
});

test("dilated, padded and grouped convolutions compile to the interpreter's results, bit for bit", () => {
    const random = new Random(16, "conv settings");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(25) === 0 ? NaN : random.normal() * 50));
    const cornered = (count) => [Infinity, ...numbers(count - 2), -Infinity];
    const size = (shape) => shape.reduce((a, b) => a * b, 1);
    // [height, width, kernel height and width, in and out channels, strides, padding, dilations,
    // groups, pads]: the fast kernels take the first four, the grouped loops the others: groups of
    // 2 channels; depthwise of one output a channel, of two, and wider than a block of the kernel
    // gradient's units; groups of 2 channels with 3 outputs each.
    const cases = [
        [9, 10, 3, 3, 4, 8, [1, 1], "same", [2, 2], 1, null],
        [11, 9, 3, 2, 5, 6, [2, 1], "valid", [1, 3], 1, [2, 0, 1, 4]],
        [8, 13, 1, 3, 4, 5, [1, 1], "valid", [1, 2], 1, [0, 0, 4, 0]],
        [7, 9, 3, 3, 3, 4, [2, 2], "same", [2, 2], 1, null],
        [9, 10, 3, 3, 4, 8, [1, 1], "same", [2, 1], 2, null],
        [8, 9, 3, 3, 6, 6, [2, 1], "valid", [1, 2], 6, [1, 1, 2, 2]],
        [6, 7, 3, 3, 4, 8, [1, 1], "same", [1, 1], 4, null],
        [5, 6, 3, 3, 20, 20, [1, 2], "same", [1, 1], 20, null],
        [7, 6, 2, 3, 6, 9, [1, 2], "same", [2, 1], 3, null]
    ];
    for (const dtype of ["float32", "float64", "int32", "fp8_e4m3"]) {
        for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding, dilations, groups, pads] of cases) {
            const settings = [strides, padding, dilations, groups, pads];
            const { graph, ops } = newGraph();
            const xShape = [2, height, width, inChannels];
            const kernelShape = [kernelHeight, kernelWidth, inChannels / groups, outChannels];
            const x = ops.input("x", xShape, dtype);
            const kernel = ops.input("kernel", kernelShape, dtype);
            const result = ops.conv2d(x, kernel, ...settings);
            const gradient = ops.input("gradient", result.shape, dtype);
            const step = {
                "fetches": [
                    result,
                    // A kernel of its own, so that the compiler does not merge the two conv2d.
                    ops.relu(ops.add(ops.conv2d(x, ops.input("biased", kernelShape, dtype), ...settings), ops.input("bias", [outChannels], dtype))),
                    ops.conv2dTranspose(gradient, kernel, [height, width], ...settings),
                    ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], ...settings)
                ]
            };
            runBoth(graph, step, {
                "x": [cornered(size(xShape)), xShape, dtype],
                "kernel": [cornered(size(kernelShape)), kernelShape, dtype],
                "biased": [cornered(size(kernelShape)), kernelShape, dtype],
                "bias": [numbers(outChannels), [outChannels], dtype],
                "gradient": [cornered(size(result.shape)), result.shape, dtype]
            });
            if (dtype === "float32") {
                // Grouped, the "wasm" kernels leave the work to the "js" ones, which run the
                // grouped loops (conv-groups.js).
                const executable = new Executable(graph, step, options());
                const kernels = new Set(executable.plan().nodes.map((node) => node.kernel));
                for (const op of ["conv2d", "conv2dBias", "conv2dTranspose", "conv2dKernelGradient"]) {
                    assert.ok(kernels.has(groups === 1 ? cpuKernel(op) : `js.${op}.rows`), `${op}, ${groups} group(s): ${[...kernels].join(", ")}`);
                }
                executable.dispose();
            }
        }
    }
});

test("convolutions of volumes compile to the interpreter's results, bit for bit", () => {
    const random = new Random(25, "conv3d");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(25) === 0 ? NaN : random.normal() * 50));
    const cornered = (count) => [Infinity, ...numbers(count - 2), -Infinity];
    const size = (shape) => shape.reduce((a, b) => a * b, 1);
    // [depth, height, width, kernel's depth, height and width, in and out channels, strides,
    // padding, dilations, groups, pads]: taps that read every depth, strided ones that skip
    // some, dilated ones, groups, and pads that leave some result depths with no tap.
    const cases = [
        [4, 5, 5, 3, 3, 3, 2, 3, [1, 1, 1], "same", [1, 1, 1], 1, null],
        [6, 4, 5, 2, 2, 3, 3, 4, [2, 1, 2], "valid", [2, 1, 1], 1, null],
        [5, 4, 4, 3, 1, 2, 4, 6, [3, 2, 1], "valid", [1, 1, 2], 2, [3, 3, 0, 1, 1, 0]],
        [3, 3, 4, 2, 2, 2, 4, 4, [1, 1, 1], "same", [2, 1, 1], 4, null]
    ];
    for (const dtype of ["float32", "float64", "int32", "fp8_e4m3"]) {
        for (const [depth, height, width, kernelDepth, kernelHeight, kernelWidth, inChannels, outChannels, ...settings] of cases) {
            const groups = settings[3];
            const { graph, ops } = newGraph();
            const kernelShape = [kernelDepth, kernelHeight, kernelWidth, inChannels / groups, outChannels];
            const x = ops.input("x", [BATCH, depth, height, width, inChannels], dtype);
            const kernel = ops.input("kernel", kernelShape, dtype);
            const result = ops.conv3d(x, kernel, ...settings);
            const gradient = ops.input("gradient", result.shape, dtype);
            const fetches = [
                result,
                ops.conv3dTranspose(gradient, kernel, [depth, height, width], ...settings),
                ops.conv3dKernelGradient(x, gradient, [kernelDepth, kernelHeight, kernelWidth], ...settings)
            ];
            const xShape = [2, depth, height, width, inChannels];
            const gradientShape = [2, ...result.shape.slice(1)];
            runBoth(graph, { fetches }, {
                "x": [cornered(size(xShape)), xShape, dtype],
                "kernel": [cornered(size(kernelShape)), kernelShape, dtype],
                "gradient": [cornered(size(gradientShape)), gradientShape, dtype]
            });
        }
    }
});

test("pooling compiles to the interpreter's results, bit for bit, in every dtype", () => {
    const random = new Random(31, "pooling");
    const numbers = (count, dtype) => Array.from({ "length": count }, () => {
        if (dtype === "bool") {
            return random.below(2);
        }
        return random.below(20) === 0 ? NaN : random.normal() * 50;
    });
    const size = (shape) => shape.reduce((a, b) => a * b, 1);
    // [sizes, channels, window, strides, padding]: windows that tile, overlap, leave gaps or a
    // rest, and padding, in one to three dimensions.
    const cases = [
        [[9], 3, [3], [2], "same"],
        [[8], 2, [2], null, "valid"],
        [[7, 6], 3, [3, 3], [2, 1], "same"],
        [[6, 7], 2, [2, 2], [3, 3], "valid"],
        [[4, 5, 6], 2, [2, 3, 2], [1, 2, 2], "same"],
        [[4, 4, 5], 1, [2, 2, 2], null, "valid"]
    ];
    for (const dtype of ["float32", "float64", "int32", "uint8", "fp8_e4m3", "bool"]) {
        for (const [sizes, channels, window, strides, padding] of cases) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, ...sizes, channels], dtype);
            const fetches = [ops.maxPool(x, window, strides, padding), ops.avgPool(x, window, strides, padding)];
            const xShape = [2, ...sizes, channels];
            const values = numbers(size(xShape), dtype);
            if (dtype !== "bool") {
                values[0] = Infinity;
                values[values.length - 1] = -Infinity;
            }
            runBoth(graph, { fetches }, { "x": [values, xShape, dtype] });
        }
    }
});

test("resample, its transpose, resize and the blocks of pixels compile to the interpreter's results, bit for bit, in every dtype", () => {
    const random = new Random(32, "resample");
    const numbers = (count, dtype) => Array.from({ "length": count }, (_, index) => {
        if (dtype === "bool") {
            return random.below(2);
        }
        if (index === 0 || index === count - 1) {
            return index === 0 ? Infinity : -0;
        }
        return random.below(20) === 0 ? NaN : random.normal() * 50;
    });
    for (const dtype of ["float32", "float64", "float16", "int32", "uint8", "fp8_e4m3", "bool", "int4"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 5, 6, 2], dtype);
        const fetches = [
            ...["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area"].flatMap((method) => [
                ops.resample(x, 1, 9, method), ops.resample(x, 2, 4, method), ops.resample(x, 2, 2, method, false),
                ops.resample(x, 1, 3, method, true, true), ops.resize(x, [3, 13], method)
            ]),
            ops.spaceToDepth(ops.slice(x, 1, 0, 4), 2), ops.depthToSpace(x, 1)
        ];
        runBoth(graph, { fetches }, { "x": [numbers(120, dtype), [2, 5, 6, 2], dtype] });
        const executable = new Executable(graph, { fetches }, options());
        const kernels = executable.plan(2).nodes.filter((node) => node.op === "resample").map((node) => node.kernel);
        executable.dispose();
        assert.ok(kernels.length > 0 && kernels.every((kernel) => kernel === "js.resample.rows"), dtype);
    }
});

test("gathering, joining and random numbers compile to the interpreter's results, bit for bit", () => {
    const random = new Random(8, "gathering");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 10));
    for (const dtype of ["float32", "float64", "int32", "uint8", "fp8_e4m3", "bool"]) {
        const { graph, ops } = newGraph();
        const table = ops.input("table", [5, 3], dtype);
        const indices = ops.input("indices", [BATCH, 2], "int32");
        const values = ops.input("values", [BATCH, 2, 3], dtype);
        const x = ops.input("x", [BATCH, 4], dtype);
        const step = ops.input("step", [], "uint32");
        const fetches = [
            ops.gather(table, indices),
            ops.scatterAdd(indices, values, 5),
            ops.concat([x, ops.slice(x, 1, 1, 2), x], -1),
            ops.slice(ops.concat([x, x], 1), 1, 3, 4),
            ops.randomUniform(step, [BATCH, 7], 4, "compiled")
        ];
        runBoth(graph, { fetches }, {
            "table": [numbers(15), [5, 3], dtype],
            "indices": [[4, -1, 0, 4, 7, 2], [3, 2], "int32"],
            "values": [numbers(18), [3, 2, 3], dtype],
            "x": [numbers(12), [3, 4], dtype],
            "step": [[9], [], "uint32"]
        });
    }
});

test("picking along an axis, padding and rearranging compile to the interpreter's results, bit for bit, for every dtype", () => {
    const random = new Random(9, "picking");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(10) === 0 ? [NaN, -0, Infinity][random.below(3)] : random.normal() * 10));
    for (const dtype of ["float32", "float64", "int32", "uint32", "int8", "fp8_e4m3", "bool", "int4"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 4], dtype);
        const indices = ops.input("indices", [6], "int32");
        const fetches = [
            ops.indexSelect(x, indices, 1),
            ops.indexSelect(x, ops.constant([3, 3, 0], [3], "uint8"), -1),
            ops.indexAdd(ops.indexSelect(x, indices, 2), indices, 2, 5),
            ops.flip(x, [1, 2]),
            ops.roll(x, 5, 2),
            ...["constant", "reflect", "replicate", "circular"].map((mode) => ops.pad(x, [0, 0, 2, 1, 5, 0], mode, 1)),
            ops.tile(x, [1, 2, 3]),
            ops.repeat(x, 2, 1),
            ops.stack([x, ops.flip(x, [1])], 2),
            ...ops.split(x, [1, 3], 2),
            ops.oneHot(indices, 4, dtype)
        ];
        runBoth(graph, { fetches }, {
            "x": [numbers(24), [2, 3, 4], dtype],
            "indices": [[2, -1, 0, 3, 2, 9], [6], "int32"]
        });
    }
});

test("argMax, cumulativeSum, the reductions made of reduceMax and normal random numbers compile to the interpreter's results, bit for bit, for every dtype", () => {
    const random = new Random(10, "scans");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(8) === 0 ? [NaN, -0, 0, Infinity, -Infinity][random.below(5)] : Math.round(random.normal() * 4)));
    for (const dtype of ["float32", "float64", "int32", "uint32", "int8", "uint8", "fp8_e4m3", "bool", "int4"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 4], dtype);
        const fetches = [
            ops.argMax(x), ops.argMax(x, 1, true), ops.argMax(x, 0), ops.argMin(x, 2), ops.argMin(x, 0, true),
            ops.reduceMin(x, [2]), ops.reduceMin(x, [0, 1], true), ops.logSumExp(x, [2]), ops.logSumExp(x, [0], true),
            ops.reduceAny(x, [1]), ops.reduceAll(x, [2]), ops.reduceAll(x),
            ...[[false, false], [true, false], [false, true], [true, true]].map(([exclusive, reverse]) => ops.cumulativeSum(x, 2, exclusive, reverse)),
            ops.cumulativeSum(x, 0, true), ops.cumulativeSum(x, 1, false, true),
            ops.randomNormal(ops.input("step", [], "uint32"), [BATCH, 5], 3, "scans")
        ];
        runBoth(graph, { fetches }, { "x": [numbers(24), [2, 3, 4], dtype], "step": [[7], [], "uint32"] });
    }
});

// --- Composite ops ----------------------------------------------------------------------------

test("the math ops, comparisons and logical ops run as generated code, bit for bit as the interpreter, for every dtype", () => {
    const xs = [-2.5, -0.5, -0, 0, 0.5, 1.5, 2.5, NaN, Infinity, -Infinity, 3, -7, 1e-9, 100, 0.84375, 1.3, 4.2, 7, -128, 255];
    const ys = [2, 3, -2, 2, 0.5, -1, 0, 1, 2, 2, -0, 3, 0.5, -3, 2.5, -0.25, 1, NaN, -1, 7];
    for (const dtype of ["float32", "float64", "float16", "int32", "uint32", "int8", "uint8", "bool"]) {
        for (const other of new Set(["float32", "int32", dtype])) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, xs.length / 2], dtype);
            const y = ops.input("y", [xs.length / 2], other);
            const flags = ops.greater(x, y);
            const fetches = [
                ops.pow(x, y), ops.sin(x), ops.cos(x), ops.floor(x), ops.ceil(x), ops.round(x), ops.sign(x), ops.mod(x, y), ops.mod(y, x),
                ops.erf(x), ops.log1p(x), ops.expm1(x), ops.equal(x, y), ops.isNaN(x), ops.isFinite(y),
                ops.logicalAnd(flags, ops.greater(y, 0)), ops.logicalOr(flags, ops.isNaN(x)), ops.logicalNot(flags),
                // Composite ops, lowered and fused with the rest.
                ops.lessEqual(x, y), ops.notEqual(x, y), ops.trunc(x), ops.clip(x, -1, 1), ops.softplus(x), ops.elu(x), ops.mish(x), ops.hardSilu(x),
                ops.mul(ops.round(ops.mul(x, 3)), ops.mod(ops.add(x, 1), y))
            ];
            const feeds = { "x": [xs, [2, xs.length / 2], dtype], "y": [ys.slice(0, xs.length / 2), [xs.length / 2], other] };
            runBoth(graph, { fetches }, feeds);
            runBoth(graph, { fetches }, feeds, { "fusion": false });
            const executable = new Executable(graph, { fetches }, options());
            const generated = executable.plan(2).nodes.filter((node) => node.kernel.endsWith(".generated")).map((node) => node.op).join(" ");
            executable.dispose();
            for (const op of ["pow", "sin", "erf", "mod", "round", "equal", "logicalAnd", "isNaN"]) {
                assert.ok(generated.includes(op), `${op} is generated code (${dtype}, ${other})`);
            }
        }
    }
});

test("composite ops run with kernels of their own, bit for bit as their decompositions", () => {
    const random = new Random(13, "composite");
    const special = [NaN, Infinity, -Infinity, -0];
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(30) === 0 ? special[random.below(4)] : random.normal() * 3));
    for (const dtype of ["float32", "float64"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 4, 5], dtype);
        const scale = ops.input("scale", [5], dtype);
        const offset = ops.input("offset", [4, 5], dtype);
        const g = ops.input("g", [BATCH, 3, 4, 5], dtype);
        const statistics = (axes) => [ops.reduceMean(x, axes, true), ops.variance(x, axes, true)];
        const fetches = [
            ops.softmax(x), ops.softmax(x, 1), ops.logSoftmax(x, 0), ops.logSoftmax(x, -2), ops.sigmoid(x),
            ops.variance(x, [0, 1, 2]), ops.variance(x, [1, 3], true), ops.variance(x),
            // Per channel (batch normalization), per row (layer normalization), and middle axes.
            ops.normalize(x, scale, offset, [0, 1, 2]),
            ops.normalize(x, scale, offset, [3], 1e-5),
            ops.normalize(x, offset, scale, [1, 2]),
            ops.normalizeGrad(x, scale, g, ...statistics([0, 1, 2]), [0, 1, 2]),
            ops.normalizeGrad(x, offset, g, ...statistics([1, 2]), [1, 2], 1e-2)
        ];
        runBoth(graph, { fetches }, {
            "x": [numbers(120), [2, 3, 4, 5], dtype],
            "scale": [numbers(5), [5], dtype],
            "offset": [numbers(20), [4, 5], dtype],
            "g": [numbers(120), [2, 3, 4, 5], dtype]
        });
        const executable = new Executable(graph, { fetches }, options());
        const kernels = new Set(executable.plan(2).nodes.map((node) => node.kernel));
        executable.dispose();
        for (const name of ["js.softmax.rows", "js.logSoftmax.rows", "js.variance.groups", "js.normalize.groups", "js.normalizeGrad.groups"]) {
            assert.ok(kernels.has(name), `${name} (${dtype})`);
        }
    }
});

test("quantization: generated code and the quantizedMatmul kernel, bit for bit as the reference", () => {
    const random = new Random(17, "quantize");
    const special = [NaN, Infinity, -Infinity, -0, 0.5, 2.5, -1.5];
    const numbers = (count, size) => Array.from({ "length": count }, () => (random.below(8) === 0 ? special[random.below(special.length)] : random.normal() * size));
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 6]);
    const scale = ops.input("scale", [6]);
    const half = ops.input("half", [BATCH, 6], "float16");
    const a = ops.input("a", [BATCH, 6], "int8");
    const b = ops.input("b", [6, 5], "int4");
    const wide = ops.input("wide", [6, 5], "int32");
    const rows = ops.input("rows", [BATCH, 1]);
    const columns = ops.input("columns", [5]);
    const fetches = [
        // Generated: float32 operands, also inside a chain.
        ops.quantize(x, scale, "int8"), ops.quantize(ops.mul(x, 3), ops.constant(0.25, []), "int4"),
        ops.quantize(x, ops.constant(1e-3, []), "uint8"), ops.quantize(ops.mul(x, 1e10), scale, "int32"),
        ops.dequantize(ops.quantize(x, scale, "int8"), scale),
        // The reference kernel: float16 and float64 operands.
        ops.quantize(half, ops.constant(0.25, [], "float16"), "int8"), ops.quantize(x, ops.cast(scale, "float64"), "int16"),
        // quantizedMatmul's kernel, with scales per row and column, of one value, and int32 sums
        // that wrap.
        ops.quantizedMatmul(a, rows, b, columns), ops.quantizedMatmul(a, ops.constant(0.5, []), b, ops.constant(-3, [])),
        ops.quantizedMatmul(ops.cast(a, "int32"), rows, ops.mul(wide, 65537), columns)
    ];
    const feeds = {
        "x": [numbers(18, 4), [3, 6]],
        "scale": [numbers(6, 1).map((value) => (Number.isFinite(value) ? Math.abs(value) + 0.05 : value)), [6]],
        "half": [numbers(18, 4), [3, 6], "float16"],
        "a": [Array.from({ "length": 18 }, () => random.below(256) - 128), [3, 6], "int8"],
        "b": [Array.from({ "length": 30 }, () => random.below(16) - 8), [6, 5], "int4"],
        "wide": [Array.from({ "length": 30 }, () => random.below(2 ** 31)), [6, 5], "int32"],
        "rows": [numbers(3, 1), [3, 1]],
        "columns": [numbers(5, 1), [5]]
    };
    runBoth(graph, { fetches }, feeds);
    runBoth(graph, { fetches }, feeds, { "fusion": false });
    const executable = new Executable(graph, { fetches }, options());
    const nodes = executable.plan(3).nodes;
    executable.dispose();
    assert.equal(nodes.filter((node) => node.kernel === "js.quantizedMatmul.rows").length, 3);
    assert.ok(nodes.some((node) => node.op.startsWith("fused(") && node.op.includes("quantize")), "quantize joins a generated group");
    assert.ok(nodes.some((node) => node.op === "quantize" && node.kernel === "js.quantize.reference"), "float16 operands use the reference kernel");
    assert.ok(!nodes.some((node) => node.op === "dequantize"), "dequantize is lowered: no kernel of its own");
});

test("composite ops are lowered where no kernel runs them, with the same results", () => {
    const { graph, ops } = newGraph();
    const half = ops.input("half", [BATCH, 6], "float16");
    const ints = ops.input("ints", [BATCH, 6], "int32");
    const narrow = ops.cast(half, "fp8_e4m3");
    // float16 and fp8 have no kernels of their own on the CPU; an int32 input gives a float32
    // result, and kernels work in one dtype.
    const fetches = [
        ops.softmax(half), ops.logSoftmax(ints), ops.variance(half, [0]), ops.sigmoid(ints), ops.softmax(narrow),
        ops.normalize(half, ops.constant(2, [], "float16"), ops.constant(1, [], "float16"), [1])
    ];
    const random = new Random(14, "lowered");
    const values = Array.from({ "length": 18 }, () => random.normal() * 4);
    runBoth(graph, { fetches }, { "half": [values, [3, 6], "float16"], "ints": [values.map(Math.round), [3, 6], "int32"] });
    const executable = new Executable(graph, { fetches }, options());
    const lowered = executable.plan(3).nodes.map((node) => node.op);
    executable.dispose();
    assert.ok(!lowered.some((op) => ["softmax", "logSoftmax", "variance", "normalize"].includes(op)), lowered.join(" "));
    assert.ok(lowered.includes("reduceMax"), "softmax as the ops it is made of");

    // Without fusion, sigmoid has no kernel on the CPU at all: it is lowered too.
    const floats = ops.input("floats", [4]);
    const sigmoid = ops.sigmoid(floats);
    runBoth(graph, { "fetches": [sigmoid] }, { "floats": [[-50, -0, 1, NaN], [4]] }, { "fusion": false });
    const unfused = new Executable(graph, { "fetches": [sigmoid] }, options({ "fusion": false }));
    assert.deepEqual(unfused.plan().nodes.map((node) => node.op).sort(), ["abs", "add", "div", "div", "exp", "greater", "neg", "select"]);
    unfused.dispose();
});

test("a composite op on constants is computed while compiling", () => {
    const { graph, ops } = newGraph();
    const result = ops.softmax(ops.constant([1, 2, 3], [3]));
    const program = buildProgram(graph, { "fetches": [result] });
    assert.equal(program.instructions.length, 0);
    assert.equal(program.values[program.fetches[0]].kind, "constant");
});

test("batch normalization keeps only its result: no value of the size of its input for the backward pass", () => {
    // The planned memory of a training step with and without it differs by one copy of its input,
    // its own result; made of separate ops, it was six.
    const peak = (normalize) => {
        const input = new gw.layers.Input({ "shape": [16, 16, 4] });
        let x = new gw.layers.Conv2D({ "filters": 8, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
        if (normalize) {
            x = new gw.layers.BatchNormalization().connect(x);
        }
        const pooled = new gw.layers.MaxPooling2D().connect(x);
        const scores = new gw.layers.Dense({ "units": 3 }).connect(new gw.layers.Flatten().connect(pooled));
        const built = buildModel({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam() });
        const executable = new Executable(built.graph, built.train, options());
        const bytes = executable.plan(32).peakMemory;
        executable.dispose();
        built.release();
        return bytes;
    };
    const copy = 32 * 16 * 16 * 8 * 4;
    const extra = peak(true) - peak(false);
    assert.ok(extra <= 1.01 * copy, `batch normalization takes ${(extra / copy).toFixed(2)} copies of its input`);
});

// --- Rewrite rules ----------------------------------------------------------------------------

// A layer's ops on inputs: activation(product(x, kernel) + bias).
function layerGraph(dtype, { conv = false, relu = true, fetchInside = false } = {}) {
    const { graph, ops } = newGraph();
    const x = ops.input("x", conv ? [BATCH, 5, 5, 3] : [BATCH, 6], dtype);
    const kernel = ops.input("kernel", conv ? [3, 3, 3, 4] : [6, 4], dtype);
    const bias = ops.input("bias", [4], dtype);
    const product = conv ? ops.conv2d(x, kernel, [1, 1], "same") : ops.matmul(x, kernel);
    const sum = ops.add(product, bias);
    const result = relu ? ops.relu(sum) : sum;
    return { graph, "fetches": fetchInside ? [result, sum] : [result] };
}

const layerFeeds = (dtype, conv) => {
    const random = new Random(17, `layer ${conv}`);
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(25) === 0 ? [NaN, -0, Infinity][random.below(3)] : random.normal() * 2));
    return conv
        ? { "x": [numbers(150), [2, 5, 5, 3], dtype], "kernel": [numbers(108), [3, 3, 3, 4], dtype], "bias": [numbers(4), [4], dtype] }
        : { "x": [numbers(18), [3, 6], dtype], "kernel": [numbers(24), [6, 4], dtype], "bias": [numbers(4), [4], dtype] };
};

const opsOf = (graph, fetches, extra = {}) => {
    const executable = new Executable(graph, { fetches }, options(extra));
    const plan = executable.plan(2).nodes.map((node) => `${node.op}:${node.kernel}`);
    executable.dispose();
    return plan;
};

test("rewrite rules make a layer's ops one op, bit for bit as the ops it replaces", () => {
    for (const dtype of ["float32", "float64"]) {
        for (const conv of [false, true]) {
            for (const relu of [false, true]) {
                const { graph, fetches } = layerGraph(dtype, { conv, relu });
                runBoth(graph, { fetches }, layerFeeds(dtype, conv));
                const name = conv ? `conv2dBias:${cpuKernel("conv2dBias")}` : `dense:${cpuKernel("dense")}`;
                assert.deepEqual(opsOf(graph, fetches), [name], `${dtype}, ${conv ? "conv2d" : "matmul"}, ${relu ? "relu" : "linear"}`);
            }
        }
    }
});

test("rewrite rules leave a pattern alone where a value inside it is used, or the backend cannot run it", () => {
    // The sum before the activation is fetched too: replacing the whole pattern would lose it, so
    // only the product and the bias become one op, whose result is that sum, and relu stays.
    const inside = layerGraph("float32", { "fetchInside": true });
    runBoth(inside.graph, { "fetches": inside.fetches }, layerFeeds("float32", false));
    assert.deepEqual(opsOf(inside.graph, inside.fetches), [`dense:${cpuKernel("dense")}`, `fused(relu):${GENERATED}`]);
    // float16 has no kernel of dense on "js": the ops stay.
    const half = layerGraph("float16");
    assert.ok(opsOf(half.graph, half.fetches).some((entry) => entry.startsWith("matmul:")));
    // A kernel forced for matmul keeps matmul; and rewrites can be turned off.
    const forced = layerGraph("float32");
    assert.ok(opsOf(forced.graph, forced.fetches, { "kernels": { "matmul": "js.matmul.reference" } }).includes("matmul:js.matmul.reference"));
    assert.ok(opsOf(forced.graph, forced.fetches, { "rewrites": false }).some((entry) => entry.startsWith("matmul:")));
});

test("rewrite rules take every match of a program, in one sweep through it", () => {
    // Thirty layers in a row, and the sum inside the tenth fetched as well: every layer becomes
    // one op, but the tenth, whose relu stays apart.
    const { graph, ops } = newGraph();
    let x = ops.input("x", [BATCH, 6]);
    let inside = null;
    for (let layer = 0; layer < 30; layer++) {
        const sum = ops.add(ops.matmul(x, ops.input(`kernel${layer}`, [6, 6])), ops.input(`bias${layer}`, [6]));
        inside = layer === 9 ? sum : inside;
        x = ops.relu(sum);
    }
    const fetches = [x, inside];
    const random = new Random(29, "chain");
    const feeds = { "x": [Array.from({ "length": 12 }, () => random.normal()), [2, 6]] };
    for (let layer = 0; layer < 30; layer++) {
        feeds[`kernel${layer}`] = [Array.from({ "length": 36 }, () => random.normal() / 2), [6, 6]];
        feeds[`bias${layer}`] = [Array.from({ "length": 6 }, () => random.normal()), [6]];
    }
    runBoth(graph, { fetches }, feeds);
    const plan = opsOf(graph, fetches);
    assert.equal(plan.filter((entry) => entry === `dense:${cpuKernel("dense")}`).length, 30);
    assert.equal(plan.filter((entry) => entry.startsWith("matmul:") || entry.startsWith("add:")).length, 0);
    assert.equal(plan.length, 31);
});

test("a Dense layer on a sequence becomes one dense op; a batch of products plus a bias stays as it is", () => {
    for (const relu of [false, true]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 6]);
        const sum = ops.add(ops.matmul(x, ops.input("kernel", [6, 4])), ops.input("bias", [4]));
        const fetches = [relu ? ops.relu(sum) : sum];
        const random = new Random(23, "sequence layer");
        const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 2);
        runBoth(graph, { fetches }, { "x": [numbers(36), [2, 3, 6]], "kernel": [numbers(24), [6, 4]], "bias": [numbers(4), [4]] });
        assert.deepEqual(opsOf(graph, fetches), [`dense:${cpuKernel("dense")}`]);
    }
    const { graph, ops } = newGraph();
    const fetches = [ops.relu(ops.add(ops.matmul(ops.input("a", [BATCH, 3, 6]), ops.input("b", [BATCH, 6, 4])), ops.input("bias", [4])))];
    assert.ok(opsOf(graph, fetches).some((entry) => entry === `matmul:${cpuKernel("matmul")}`));
});

test("a product of a dequantized weight becomes one op, bit for bit as the ops it replaces", () => {
    const random = new Random(31, "dequantized");
    const numbers = (count, scale = 1) => Array.from({ "length": count }, () => random.normal() * scale);
    const codes = Array.from({ "length": 24 }, (_, index) => ((index * 37) % 255) - 127);
    for (const [layer, op] of [["relu", "dequantizedDense"], ["linear", "dequantizedDense"], ["none", "dequantizedMatmul"]]) {
        const { graph, ops } = newGraph();
        const weight = ops.dequantize(ops.input("codes", [6, 4], "int8"), ops.input("scale", [4]));
        const product = ops.matmul(ops.input("x", [BATCH, 6]), weight);
        const sum = layer === "none" ? product : ops.add(product, ops.input("bias", [4]));
        const fetches = [layer === "relu" ? ops.relu(sum) : sum];
        const feeds = { "x": [numbers(18), [3, 6]], "codes": [codes, [6, 4], "int8"], "scale": [numbers(4, 0.01), [4]], ...(layer === "none" ? {} : { "bias": [numbers(4), [4]] }) };
        runBoth(graph, { fetches }, feeds);
        const plan = opsOf(graph, fetches);
        assert.equal(plan.length, 1, plan.join(", "));
        assert.ok(plan[0].startsWith(`${op}:`), plan[0]);
    }
    // Where the weight is used elsewhere too, the dequantize stays for that, and the product still
    // reads the codes.
    const { graph, ops } = newGraph();
    const weight = ops.dequantize(ops.input("codes", [6, 4], "int8"), ops.constant(0.5, []));
    const fetches = [ops.matmul(ops.input("x", [BATCH, 6]), weight), weight];
    runBoth(graph, { fetches }, { "x": [numbers(12), [2, 6]], "codes": [codes, [6, 4], "int8"] });
    assert.ok(opsOf(graph, fetches).some((entry) => entry.startsWith("dequantizedMatmul:")));
});

test("rewrite rules are checked when they are registered, and when they match", () => {
    assert.throws(() => registerRewrite({ "name": "dense", "replacement": "dense", "match": () => null }), /"dense" is already registered/);
    assert.throws(() => registerRewrite({ "name": "test-primitive", "replacement": "add", "match": () => null }), /must be a composite op/);
    assert.throws(() => registerRewrite({ "name": "test-unknown", "replacement": "noSuchOp", "match": () => null }), /Unknown op "noSuchOp"/);
    assert.throws(() => registerRewrite({ "name": "test-no-match", "replacement": "dense" }), /a match function/);
    assert.ok(listRewrites().findIndex((rule) => rule.name === "dense-relu") < listRewrites().findIndex((rule) => rule.name === "dense"), "the larger pattern first");
    // A rule whose replacement does not give what its pattern gave is a bug, and says so. (Rules
    // are global: this one only matches work of its own scope.)
    registerRewrite({
        "name": "test-wrong-shape",
        "replacement": "variance",
        "match": (instruction) => (instruction.scopes.includes("test-wrong-shape") ? { "nodes": [instruction], "inputs": [instruction.inputs[0]] } : null)
    });
    const { graph, ops } = newGraph();
    graph.scope = "test-wrong-shape";
    const result = ops.exp(ops.input("x", [2, 4]));
    graph.scope = null;
    assert.throws(() => new Executable(graph, { "fetches": [result] }, options()), /Rewrite rule "test-wrong-shape" replaces a result of \[2, 4\] float32 with "variance", which gives \[\] float32/);
});
