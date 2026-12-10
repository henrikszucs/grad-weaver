// The CPU kernels that sum (products, convolutions, reductions, normalization, softmax, resampling,
// attention) against the interpreter, bit for bit, with numbers of full precision: the conformance
// sweep's numbers are multiples of 1/64, whose sums are exact in float32 in any order, so it cannot
// see a kernel that adds its terms in another order than the reference. Here every sum rounds, and
// -0, NaN and infinities are mixed in. Cases come from fixed seeds, on shapes with full blocks and
// leftovers, compiled as a model's steps are, without fusion and rewrites, and on three threads
// that share every job. Under `npm test -- --wasm` the kernels are those of "wasm".

import assert from "node:assert/strict";
import { test } from "node:test";
import "../../../src/index.js";
import { splitEveryJob } from "../../../src/backend/cpu/threads/run.js";
import { castValues } from "../../../src/core/dtype/index.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, CPU, newGraph, sizeOf } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "full-precision" });
// Three threads, an odd number, so that units do not split evenly; they take every job.
const threaded = await CPU.module.createDevice({ "resource": "full-precision-threads", "options": { "threads": 3 } });
splitEveryJob(threaded.pool);

const VARIANTS = [
    { "label": "compiled", device },
    { "label": "unfused", device, "fusion": false, "rewrites": false },
    { "label": "on 3 threads", "device": threaded }
];

// What a case's numbers are: plain; half of them zeros of either sign (terms that kernels may
// leave out); or with infinities and NaN among them.
const MODES = ["plain", "zeros", "plain", "special"];
const FLOATS = ["float32", "float64"];

function numbers(random, shape, dtype, mode) {
    const wide = dtype.startsWith("float") ? 2 : 60;
    return Array.from(castValues(Array.from({ "length": sizeOf(shape) }, () => {
        const chance = random.below(100);
        if (mode === "zeros" && chance < 50) {
            return chance < 25 ? 0 : -0;
        }
        if (mode === "special" && chance < 6) {
            return [Infinity, -Infinity, NaN, 0, -0, NaN][chance];
        }
        return random.normal() * wide;
    }), dtype));
}

/**
 * Runs `count` cases of a family: `build(random, ops, graph, dtype)` adds inputs with
 * `ops.input()` and returns the values to fetch, or null for a case its op refuses. Each is run
 * by the interpreter and in every variant, twice (the second run reuses the plan).
 */
function family(name, count, dtypes, build) {
    test(`${name}: at full precision, as the interpreter computes it`, () => {
        for (let index = 0; index < count; index++) {
            const random = new Random(index, name);
            const dtype = dtypes[index % dtypes.length];
            const mode = MODES[index % MODES.length];
            const { graph, ops } = newGraph();
            // The inputs a case adds: [name, shape, dtype].
            const given = [];
            const input = (...declared) => {
                given.push(declared);
                return ops.input(...declared);
            };
            const fetches = build(random, { ...ops, input }, graph, dtype);
            const feeds = {};
            for (const [name, shape, type] of given) {
                const values = type === "bool" ? Array.from({ "length": sizeOf(shape) }, () => (random.below(10) < 7 ? 1 : 0))
                    : (type === "uint32" && shape.length === 0 ? [random.below(2 ** 31) * 2 + 1] : numbers(random, shape, type, mode));
                feeds[name] = new Tensor(values, shape, { "dtype": type });
            }
            const expected = run(graph, { feeds, fetches });
            for (const { label, ...options } of VARIANTS) {
                const executable = new Executable(graph, { fetches }, { "backend": CPU.name, ...options });
                for (let round = 0; round < 2; round++) {
                    const actual = executable.run({ feeds });
                    actual.forEach((tensor, at) => {
                        assertSameValues(tensor[VALUES], expected[at][VALUES], `${name} case ${index} (${dtype}, ${mode}), ${label}, run ${round}, fetch ${at}`);
                        tensor.dispose();
                    });
                }
                executable.dispose();
            }
            [...expected, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
        }
    });
}

const between = (random, low, high) => low + random.below(high - low + 1);
const pick = (random, list) => list[random.below(list.length)];
const node = (graph, op, inputs, attrs = {}) => graph.addNode(op, inputs, attrs);

family("products", 120, [...FLOATS, ...FLOATS, "int32", "float16"], (random, ops, graph, dtype) => {
    const [rows, inner, columns, batch] = [between(random, 1, 13), between(random, 1, 11), between(random, 1, 19), between(random, 1, 4)];
    const input = (name, shape) => ops.input(name, shape, dtype);
    switch (random.below(4)) {
        case 0:
            return node(graph, "matmul", [input("a", [batch, rows, inner]), input("b", pick(random, [[batch, inner, columns], [inner, columns]]))]);
        case 1: {
            const [axesA, axesB] = [pick(random, [null, [1, 0]]), pick(random, [null, [1, 0]])];
            return node(graph, "matmulTransposed", [input("a", axesA ? [inner, rows] : [rows, inner]), input("b", axesB ? [columns, inner] : [inner, columns])], { axesA, axesB });
        }
        case 2:
            return node(graph, "dense", [input("x", [batch, rows, inner]), input("kernel", [inner, columns]), input("bias", [columns])], pick(random, [{}, { "activation": "relu" }]));
        default:
            return node(graph, "matmul", [input("a", [rows, inner]), input("b", [inner, columns])]);
    }
});

family("convolutions", 160, [...FLOATS, ...FLOATS, "int32"], (random, ops, graph, dtype) => {
    const groups = pick(random, [1, 1, 1, 2, 3]);
    const depthwise = groups > 1 && random.below(2) === 0;
    const groupChannels = depthwise ? 1 : between(random, 1, 5);
    const outChannels = groups * (depthwise ? 1 : between(random, 1, 4)) + (groups === 1 ? between(random, 0, 9) : 0);
    const [kernelHeight, kernelWidth] = [between(random, 1, 3), between(random, 1, 3)];
    const dilations = pick(random, [[1, 1], [1, 1], [2, 1], [1, 2]]);
    const strides = pick(random, [[1, 1], [1, 1], [2, 1], [1, 2], [2, 3]]);
    const [height, width] = [(kernelHeight - 1) * dilations[0] + 1 + between(random, 0, 5), (kernelWidth - 1) * dilations[1] + 1 + between(random, 0, 8)];
    const attrs = { strides, dilations, groups, ...(random.below(5) === 0 ? { "pads": [1, 0, 2, 1] } : { "padding": pick(random, ["valid", "same"]) }) };
    const x = ops.input("x", [between(random, 1, 3), height, width, groupChannels * groups], dtype);
    const kernel = ops.input("kernel", [kernelHeight, kernelWidth, groupChannels, outChannels], dtype);
    const [convolved] = node(graph, "conv2d", [x, kernel], attrs);
    switch (random.below(4)) {
        case 0:
            return [convolved];
        case 1:
            if (!dtype.startsWith("float")) {
                return [convolved];
            }
            return node(graph, "conv2dBias", [x, kernel, ops.input("bias", [outChannels], dtype)], { ...attrs, ...pick(random, [{}, { "activation": "relu" }]) });
        case 2:
            return node(graph, "conv2dKernelGradient", [x, ops.input("gradient", convolved.shape, dtype)], { ...attrs, "size": [kernelHeight, kernelWidth] });
        default:
            return node(graph, "conv2dTranspose", [ops.input("gradient", convolved.shape, dtype), kernel], { ...attrs, "size": [height, width] });
    }
});

family("reductions", 120, [...FLOATS, ...FLOATS, "int32", "float16"], (random, ops, graph, dtype) => {
    const shape = Array.from({ "length": between(random, 1, 5) }, () => pick(random, [1, 2, 3, 4, 5, 7, 9, 17, 33]));
    while (sizeOf(shape) > 6000) {
        shape[random.below(shape.length)] = 2;
    }
    const axes = shape.map((_, axis) => axis).filter(() => random.below(2) === 0);
    const keepDims = random.below(2) === 0;
    const x = ops.input("x", shape, dtype);
    const op = pick(random, ["reduceSum", "reduceMean", "reduceMax", "variance", "reduceMaxGrad"]);
    if (op === "variance" && !dtype.startsWith("float")) {
        return [ops.reduceSum(x, axes, keepDims)];
    }
    if (op !== "reduceMaxGrad") {
        return [ops[op](x, axes, keepDims)];
    }
    const largest = ops.reduceMax(x, axes, keepDims);
    return node(graph, op, [x, largest, ops.input("gradient", largest.shape, dtype)], { axes, keepDims });
});

family("normalization", 96, FLOATS, (random, ops, graph, dtype) => {
    const rank = between(random, 2, 4);
    const shape = Array.from({ "length": rank }, () => pick(random, [1, 2, 3, 4, 5, 7, 9, 18]));
    const all = shape.map((_, axis) => axis);
    // Per channel (batch normalization), over the last axes (layer normalization), or any axes.
    const forms = [all.slice(0, -1), all.slice(between(random, 1, rank - 1)), all.filter(() => random.below(2) === 0)];
    const axes = forms[random.below(3)];
    if (axes.length === 0) {
        axes.push(0);
    }
    // An operand that broadcasts to x: some axes of size 1, leading ones left out.
    const broadcast = () => {
        const sizes = shape.map((size) => (random.below(2) === 0 ? 1 : size));
        return sizes.slice(sizes.findIndex((size, axis) => size !== 1 || axis >= random.below(rank + 1)));
    };
    const attrs = { axes, "epsilon": pick(random, [0, 1e-5, 1e-2]) };
    const x = ops.input("x", shape, dtype);
    const scale = ops.input("scale", broadcast(), dtype);
    if (random.below(2) === 0) {
        return node(graph, "normalize", [x, scale, ops.input("offset", broadcast(), dtype)], attrs);
    }
    return node(graph, "normalizeGrad", [x, scale, ops.input("gradient", shape, dtype), ops.reduceMean(x, axes, true), ops.variance(x, axes, true)], attrs);
});

family("softmax", 24, FLOATS, (random, ops, graph, dtype) => {
    const shape = Array.from({ "length": between(random, 1, 4) }, () => between(random, 1, 7));
    return node(graph, pick(random, ["softmax", "logSoftmax"]), [ops.input("x", shape, dtype)], { "axis": between(random, -shape.length, shape.length - 1) });
});

family("resample", 40, [...FLOATS, "float32", "int32"], (random, ops, graph, dtype) => {
    const shape = Array.from({ "length": between(random, 1, 4) }, () => between(random, 1, 9));
    const attrs = { "axis": random.below(shape.length), "size": between(random, 1, 14), "method": pick(random, ["nearest", "linear", "cubic", "lanczos3", "area"]), "transposed": random.below(3) === 0 };
    return node(graph, "resample", [ops.input("x", shape, dtype)], attrs);
});

family("attention", 96, FLOATS, (random, ops, graph, dtype) => {
    const [batch, steps, heads, keyDim, valueDim] = [between(random, 1, 3), between(random, 1, 19), between(random, 1, 3), between(random, 1, 9), between(random, 1, 9)];
    const causal = random.below(2) === 0;
    const positions = causal ? steps : between(random, 1, 19);
    const query = ops.input("query", [batch, steps, heads, keyDim], dtype);
    const key = ops.input("key", [batch, positions, heads, keyDim], dtype);
    const value = ops.input("value", [batch, positions, heads, valueDim], dtype);
    const mask = ops.input("mask", pick(random, [[], [batch, 1, 1, positions], [1, 1, steps, positions], [batch, heads, steps, positions], [positions]]), "bool");
    const gradient = () => ops.input("gradient", [batch, steps, heads, valueDim], dtype);
    if (random.below(5) < 2) {
        const [rate, seed, stream] = [pick(random, [0, 0.1, 0.5, 0.9]), random.below(100), "full-precision"];
        const step = ops.input("step", [], "uint32");
        const attended = ops.attentionDropout(query, key, value, mask, step, causal, rate, seed, stream);
        return random.below(2) === 0 ? [attended] : [attended, ...node(graph, "attentionDropoutGrad", [query, key, value, mask, step, attended, gradient()], { causal, rate, seed, stream })];
    }
    const attended = ops.attention(query, key, value, mask, causal);
    return random.below(2) === 0 ? [attended] : [attended, ...node(graph, "attentionGrad", [query, key, value, mask, attended, gradient()], { causal })];
});

test("the threads computed some of the cases at full precision", () => {
    assert.ok(threaded.pool.jobs > 100, `the threads ran ${threaded.pool.jobs} jobs`);
    assert.ok(threaded.pool.workerChunks > 0, "the workers computed some chunks");
    device.destroy();
    threaded.destroy();
});
