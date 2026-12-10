// Resampling (src/ops/definitions/resample.js, resample-taps.js) and the ops made of it: its values
// against TensorFlow's algorithms written out here in float64 (resize_nearest_neighbor with
// half-pixel centres, resize_area, and scale_and_translate's spans of the triangle, Keys's cubic
// and Lanczos, normalized over the taps inside the input), and against numbers TensorFlow 2.22
// gave; NaN reaching only the results whose taps cover it; the transpose as the adjoint; the
// weights rounded to the dtype; nearest copying any dtype; resize, spaceToDepth and depthToSpace.
// Their rules are in graph.test.js, their gradients in autodiff.test.js, their compiled steps
// in compiler-kernels.test.js and threads.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Random } from "../../../src/core/random.js";
import { resampleTaps } from "../../../src/ops/definitions/resample-taps.js";
import { assertClose, assertSameValues, evaluate, newGraph } from "../../helpers/helpers.js";

async function compute(values, shape, dtype, build) {
    const { graph, ops } = newGraph();
    const x = ops.input("x", shape, dtype);
    const [result] = await evaluate(graph, [build(ops, x)], { "feeds": { "x": [values, shape, dtype] } });
    return result;
}

const FILTERS = {
    "linear": [1, (x) => (x < 1 ? 1 - x : 0)],
    "cubic": [2, (x) => (x >= 2 ? 0 : (x >= 1 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : (1.5 * x - 2.5) * x * x + 1))],
    "lanczos3": [3, (x) => (x === 0 ? 1 : (x >= 3 ? 0 : (3 * Math.sin(Math.PI * x) * Math.sin(Math.PI * x / 3)) / (Math.PI * Math.PI * x * x)))],
    "lanczos5": [5, (x) => (x === 0 ? 1 : (x >= 5 ? 0 : (5 * Math.sin(Math.PI * x) * Math.sin(Math.PI * x / 5)) / (Math.PI * Math.PI * x * x)))]
};

// TensorFlow's weights of an axis of n scaled to m, in float64: row i of the result.
function tensorflowWeights(n, m, method, antialias) {
    return Array.from({ "length": m }, (_, i) => {
        const row = new Float64Array(n);
        if (method === "nearest") {
            row[Math.min(Math.floor((i + 0.5) * n / m), n - 1)] = 1;
            return row;
        }
        if (method === "area") {
            const [low, high] = [i * n / m, (i + 1) * n / m];
            for (let j = Math.floor(low); j < high; j++) {
                row[j] = (Math.min(j + 1, high) - Math.max(j, low)) / (n / m);
            }
            return row;
        }
        const [radius, kernel] = FILTERS[method];
        const widen = antialias ? Math.max(n / m, 1) : 1;
        const sample = (i + 0.5) * n / m;
        const first = Math.max(Math.ceil(sample - radius * widen - 0.5), 0);
        const last = Math.min(Math.floor(sample + radius * widen - 0.5), n - 1);
        let total = 0;
        for (let j = first; j <= last; j++) {
            row[j] = kernel(Math.abs(j + 0.5 - sample) / widen);
            total += row[j];
        }
        return row.map((w) => w / total);
    });
}

const random = new Random(4, "resample");
const normals = (count) => Array.from({ "length": count }, () => random.normal());
const METHODS = ["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area"];
// Larger and smaller, by whole factors and not, to one position and from one, and the same size.
const SIZES = [[6, 12], [6, 3], [7, 3], [5, 8], [1, 4], [4, 1], [9, 9], [10, 4], [3, 10], [16, 5]];

test("resample gives TensorFlow's values for every filter, scaled up and down, with and without antialiasing", async () => {
    for (const method of METHODS) {
        for (const antialias of [false, true]) {
            for (const [n, m] of SIZES) {
                // [2, n, 3], along axis 1: the elements after it scaled together.
                const x = normals(6 * n);
                const result = await compute(x, [2, n, 3], "float64", (ops, v) => ops.resample(v, 1, m, method, antialias));
                const weights = tensorflowWeights(n, m, method, antialias);
                const expected = [];
                for (let o = 0; o < 2; o++) {
                    for (let i = 0; i < m; i++) {
                        for (let k = 0; k < 3; k++) {
                            expected.push(weights[i].reduce((sum, w, j) => sum + w * x[(o * n + j) * 3 + k], 0));
                        }
                    }
                }
                assert.deepEqual(result.shape, [2, m, 3]);
                assertClose(result.values, expected, 1e-12);
            }
        }
    }
});

test("an impulse at the edge gives the numbers TensorFlow 2.22 gave, its taps outside the input left out and the rest scaled", async () => {
    const impulse = [1, 0, 0, 0, 0, 0];
    const cases = [
        ["linear", 12, false, [1, 0.75, 0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        ["linear", 3, true, [0.4285715, 0, 0]],
        // Clamping the index would give 1.0703 first: TensorFlow's cubic does not clamp.
        ["cubic", 12, false, [1.0882354, 0.810219, 0.221374, -0.0703125, -0.0234375, 0, 0, 0, 0, 0, 0, 0]],
        ["cubic", 3, false, [0.5294118, 0, 0]],
        ["cubic", 3, true, [0.4644351, -0.0343511, 0]],
        ["lanczos3", 12, false, [1.1306502, 0.8092832, 0.2555211, -0.1374125, -0.0685027, 0.0301123, 0.0073783, 0, 0, 0, 0, 0]],
        ["lanczos3", 3, true, [0.4735199, -0.0646646, 0.0159714]],
        ["area", 12, true, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        ["area", 3, false, [0.5, 0, 0]],
        ["nearest", 12, true, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        ["nearest", 3, false, [0, 0, 0]]
    ];
    for (const [method, size, antialias, expected] of cases) {
        const result = await compute(impulse, [6], "float32", (ops, v) => ops.resample(v, 0, size, method, antialias));
        assertClose(result.values, expected, 1e-6);
    }
    // The 2-D names are the same filters.
    assert.deepEqual(resampleTaps(6, 12, "bilinear", false, "float32"), resampleTaps(6, 12, "linear", false, "float32"));
    assert.deepEqual(resampleTaps(6, 12, "bicubic", false, "float32"), resampleTaps(6, 12, "cubic", false, "float32"));
});

test("resample: NaN and infinities reach only the results whose taps cover them, and the same size is the input", async () => {
    for (const method of METHODS) {
        for (const [n, m] of SIZES) {
            const weights = tensorflowWeights(n, m, method, true);
            for (const [bad, kind] of [[NaN, "NaN"], [Infinity, "infinity"]]) {
                const p = Math.floor(n / 2);
                const x = new Array(n).fill(1);
                x[p] = bad;
                const result = await compute(x, [n], "float32", (ops, v) => ops.resample(v, 0, m, method, true));
                result.values.forEach((value, i) => {
                    const covered = Math.abs(weights[i][p]) > 1e-12;
                    assert.equal(Number.isFinite(value), !covered, `${method} ${n} to ${m}: ${kind} at ${p}, result ${i} is ${value}`);
                });
            }
        }
        // A position on a pixel's centre takes it alone: the same size is the input (-0 becomes +0,
        // a sum from +0; nearest copies).
        const x = [1.5, -2, NaN, Infinity, -Infinity, -0, 7];
        assertSameValues((await compute(x, [7], "float32", (ops, v) => ops.resample(v, 0, 7, method))).values, x.map((value) => (method === "nearest" ? value : value + 0)), method);
    }
});

test("resample's transpose is its adjoint, and the gradient", async () => {
    for (const method of METHODS) {
        for (const antialias of [false, true]) {
            for (const [n, m] of SIZES) {
                const [x, y] = [normals(n), normals(m)];
                const forward = await compute(x, [n], "float64", (ops, v) => ops.resample(v, 0, m, method, antialias));
                const backward = await compute(y, [m], "float64", (ops, v) => ops.resample(v, 0, n, method, antialias, true));
                assert.deepEqual(backward.shape, [n]);
                const left = forward.values.reduce((sum, value, i) => sum + value * y[i], 0);
                const right = backward.values.reduce((sum, value, j) => sum + value * x[j], 0);
                assert.ok(Math.abs(left - right) <= 1e-12 * Math.max(1, Math.abs(left)), `${method} ${antialias} ${n} to ${m}: ${left} != ${right}`);
            }
        }
    }
});

test("resample rounds its weights to the result's dtype once, and sums in doubles; nearest copies any dtype", async () => {
    const x = normals(9).map((value) => Math.fround(value * 3));
    for (const method of ["linear", "cubic", "lanczos3", "area"]) {
        const exact = resampleTaps(9, 4, method, true, "float64");
        const rounded = resampleTaps(9, 4, method, true, "float32");
        const expected = Array.from({ "length": 4 }, (_, r) => {
            let sum = 0;
            for (let t = r * exact.taps; t < (r + 1) * exact.taps && exact.indices[t] >= 0; t++) {
                assert.equal(rounded.weights[t], Math.fround(exact.weights[t]));
                sum += Math.fround(exact.weights[t]) * x[exact.indices[t]];
            }
            return Math.fround(sum);
        });
        assert.deepEqual((await compute(x, [9], "float32", (ops, v) => ops.resample(v, 0, 4, method))).values, expected, method);
    }
    // Integers and bools give float32; nearest keeps them, -0 too, and its transpose counts.
    const ints = await compute([1, 2, 3, 4], [4], "int32", (ops, v) => ops.resample(v, 0, 2, "area"));
    assert.equal(ints.dtype, "float32");
    assert.deepEqual(ints.values, [1.5, 3.5]);
    for (const [values, dtype] of [[[-0, 2.5, NaN, -(2 ** 100)], "float32"], [[-128, 127, 5, -1], "int8"], [[1, 0, 1, 1], "bool"], [[7, -8, 3, 0], "int4"], [[448, -0.5, 0.125, -448], "fp8_e4m3"]]) {
        const picked = await compute(values, [4], dtype, (ops, v) => ops.resample(v, 0, 8, "nearest"));
        assert.equal(picked.dtype, dtype);
        assertSameValues(picked.values, values.flatMap((value) => [value, value]), dtype);
    }
    const counted = await compute([1, 1, 0, 1, 1, 1], [6], "bool", (ops, v) => ops.resample(v, 0, 2, "nearest", true, true));
    assert.equal(counted.dtype, "int32");
    assert.deepEqual(counted.values, [2, 3]);
    assert.deepEqual((await compute([2 ** 31 - 1, 1, 5, 6], [4], "int32", (ops, v) => ops.resample(v, 0, 2, "nearest", true, true))).values, [-(2 ** 31), 11]);
});

test("resize scales each spatial axis in turn, nearest keeps any dtype, and spaceToDepth and depthToSpace move blocks of pixels", async () => {
    const image = normals(2 * 5 * 4 * 3);
    // As resample along height, then width, each rounded to float32.
    for (const method of METHODS) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [2, 5, 4, 3], "float32");
        const [resized, separate] = await evaluate(graph, [ops.resize(x, [3, 9], method), ops.resample(ops.resample(x, 1, 3, method), 2, 9, method)], { "feeds": { "x": [image, [2, 5, 4, 3], "float32"] } });
        assert.deepEqual(resized.shape, [2, 3, 9, 3]);
        assert.deepEqual(resized.values, separate.values, method);
    }
    for (const sizes of [[10, 12], [5, 8], [15, 4]]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [2, 5, 4, 3], "int8");
        const ints = image.map((value) => Math.round(value * 20));
        const [resized, picked] = await evaluate(graph, [ops.resize(x, sizes, "nearest"), ops.resample(ops.resample(x, 1, sizes[0], "nearest"), 2, sizes[1], "nearest")], { "feeds": { "x": [ints, [2, 5, 4, 3], "int8"] } });
        assert.equal(resized.dtype, "int8");
        assert.deepEqual(resized.values, picked.values, `nearest to ${sizes}`);
    }
    // An axis that keeps its size is left as it is; integers still give float32.
    const kept = await compute([1, -2, 3, 4], [1, 2, 2, 1], "int32", (ops, v) => ops.resize(v, [2, 2]));
    assert.equal(kept.dtype, "float32");
    assert.deepEqual(kept.values, [1, -2, 3, 4]);
    // TensorFlow's order: each block's pixels row by row, each pixel's channels together.
    const pixels = Array.from({ "length": 16 }, (_, i) => i);
    const deep = await compute(pixels, [1, 2, 4, 2], "int32", (ops, v) => ops.spaceToDepth(v, 2));
    assert.deepEqual(deep.shape, [1, 1, 2, 8]);
    assert.deepEqual(deep.values, [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15]);
    const back = await compute(deep.values, [1, 1, 2, 8], "int32", (ops, v) => ops.depthToSpace(v, 2));
    assert.deepEqual(back.shape, [1, 2, 4, 2]);
    assert.deepEqual(back.values, pixels);
});
