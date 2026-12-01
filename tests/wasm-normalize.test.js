// The "wasm" backend's normalization kernels (src/backend/wasm/kernels/normalize.js): variance,
// normalize and normalizeGrad in WebAssembly SIMD, bit for bit the interpreter's results (and so
// the "js" kernels'), in float32 and float64, for groups that are rows (layer normalization) and
// columns (batch normalization), whole blocks of lanes and groups left over, operands of every
// broadcast these kernels take, NaN, infinities, -0, groups whose elements are all equal, on one
// thread and on three. Forms they do not take run on the "js" kernels.

import assert from "node:assert/strict";
import { test } from "node:test";
import wasm from "../src/backend/wasm/index.js";
import { layoutOf, operandStrides } from "../src/backend/wasm/kernels/normalize.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { assertSameValues, newGraph } from "./helpers.js";

const random = new Random(29, "wasm-normalize");
const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);
const special = [NaN, Infinity, -Infinity, -0];

// Values of a shape: normal numbers of some size, with special values among them where asked; the
// first group of rows (the first row) all equal, so that its variance is 0.
function numbers(shape, { scale = 3, specials = true } = {}) {
    const row = shape.at(-1) ?? 1;
    return Array.from({ "length": sizeOf(shape) }, (_, index) => {
        if (index < row) {
            return 1.5;
        }
        return specials && random.below(40) === 0 ? special[random.below(4)] : random.normal() * scale + 0.5;
    });
}

/**
 * variance, normalize and normalizeGrad of x of `shape` over `axes`, with scale and offset of
 * their shapes, compared with the interpreter; returns the kernels that ran them.
 */
function compare(device, { dtype, shape, axes, scale: scaleShape, offset: offsetShape, specials = true }) {
    const { graph, ops } = newGraph();
    const x = ops.input("x", shape, dtype);
    const scale = ops.input("scale", scaleShape, dtype);
    const offset = ops.input("offset", offsetShape, dtype);
    const gradient = ops.input("gradient", shape, dtype);
    const mean = ops.reduceMean(x, axes, true);
    const variance = ops.variance(x, axes, true);
    const fetches = [
        variance,
        ops.variance(x, axes),
        ops.normalize(x, scale, offset, axes, 1e-3),
        ops.normalizeGrad(x, scale, gradient, mean, variance, axes, 1e-2)
    ];
    const feeds = {
        "x": new Tensor(numbers(shape, { specials }), shape, { dtype }),
        "scale": new Tensor(numbers(scaleShape, { "scale": 1, specials }), scaleShape, { dtype }),
        "offset": new Tensor(numbers(offsetShape, { "scale": 1, specials }), offsetShape, { dtype }),
        "gradient": new Tensor(numbers(shape, { specials }), shape, { dtype })
    };
    const expected = run(graph, { feeds, fetches });
    const executable = new Executable(graph, { fetches }, { "backend": "wasm", device });
    const actual = executable.run({ feeds });
    const label = `${dtype} [${shape}] over [${axes}], scale [${scaleShape}], offset [${offsetShape}]`;
    expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `${label}, fetch ${index}`));
    const kernels = executable.plan().nodes.filter((node) => ["variance", "normalize", "normalizeGrad"].includes(node.op)).map((node) => node.kernel);
    [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    return kernels;
}

// The forms of the layers, with groups left over a block of lanes, and operands of each broadcast.
const FORMS = [
    // Layer normalization: rows of 7, 15 of them; scale and offset per element of a row, one for all,
    // per group, per element of x.
    { "shape": [3, 5, 7], "axes": [2], "scale": [7], "offset": [7] },
    { "shape": [3, 5, 7], "axes": [-1], "scale": [], "offset": [1, 1, 7] },
    { "shape": [3, 5, 7], "axes": [2], "scale": [3, 5, 1], "offset": [3, 5, 7] },
    { "shape": [3, 5, 7], "axes": [1, 2], "scale": [5, 7], "offset": [3, 1, 1] },
    { "shape": [4, 2, 8], "axes": [2], "scale": [8], "offset": [] },
    // Batch normalization: a group per channel (columns), images [batch, height, width, channels].
    { "shape": [2, 3, 4, 6], "axes": [0, 1, 2], "scale": [6], "offset": [6] },
    { "shape": [2, 3, 4, 5], "axes": [0, 1, 2], "scale": [], "offset": [5] },
    { "shape": [9, 8], "axes": [0], "scale": [8], "offset": [9, 8] },
    { "shape": [9, 3], "axes": [0], "scale": [1, 3], "offset": [] },
    // Axes of size 1 do not count; one group; one element per group.
    { "shape": [5, 1, 6], "axes": [0, 1], "scale": [6], "offset": [6] },
    { "shape": [3, 1, 4], "axes": [1, 2], "scale": [4], "offset": [4] },
    { "shape": [2, 3, 4], "axes": [0, 1, 2], "scale": [2, 3, 4], "offset": [1, 1, 1] },
    { "shape": [6, 5], "axes": [], "scale": [6, 5], "offset": [] },
    { "shape": [6, 1], "axes": [1], "scale": [1], "offset": [] },
    // Empty groups (their mean is NaN), and no groups.
    { "shape": [3, 0], "axes": [1], "scale": [], "offset": [] },
    { "shape": [0, 5], "axes": [1], "scale": [5], "offset": [5] }
];

for (const threads of [1, 3]) {
    test(`normalization on ${threads} thread${threads === 1 ? "" : "s"}: every form, bit for bit`, async () => {
        const device = await wasm.createDevice({ "resource": `wasm-normalize-${threads}`, "options": { threads } });
        for (const dtype of ["float32", "float64"]) {
            for (const form of FORMS) {
                for (const specials of [true, false]) {
                    const kernels = compare(device, { dtype, ...form, specials });
                    assert.deepEqual(kernels, ["wasm.variance.simd", "wasm.variance.simd", "wasm.normalize.simd", "wasm.normalizeGrad.simd"], `${dtype} [${form.shape}] over [${form.axes}]`);
                }
            }
        }
        device.destroy();
    });
}

test("normalization in forms the kernels do not take runs on the \"js\" kernels", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-normalize-other", "options": {} });
    // Middle axes; reduced axes on both sides of a kept one; a scale that repeats within a group.
    const forms = [
        [{ "shape": [3, 5, 7], "axes": [1], "scale": [5, 1], "offset": [7] }, ["js.variance.groups", "js.variance.groups", "js.normalize.groups", "js.normalizeGrad.groups"]],
        [{ "shape": [3, 5, 7], "axes": [0, 2], "scale": [5, 1], "offset": [5, 1] }, ["js.variance.groups", "js.variance.groups", "js.normalize.groups", "js.normalizeGrad.groups"]],
        [{ "shape": [3, 4, 6], "axes": [1, 2], "scale": [1, 6], "offset": [4, 6] }, ["wasm.variance.simd", "wasm.variance.simd", "js.normalize.groups", "js.normalizeGrad.groups"]]
    ];
    for (const dtype of ["float32", "float64"]) {
        for (const [form, kernels] of forms) {
            assert.deepEqual(compare(device, { dtype, ...form }), kernels);
        }
    }
    device.destroy();
});

test("normalization's layouts and the strides of the operands", () => {
    assert.deepEqual(layoutOf([3, 5, 7], [2]), { "kind": "rows", "groups": 15, "size": 7, "a": 7, "b": 1 });
    assert.deepEqual(layoutOf([2, 3, 4, 6], [0, 1, 2]), { "kind": "columns", "groups": 6, "size": 24, "a": 1, "b": 6 });
    assert.deepEqual(layoutOf([5, 1, 6], [0, 1]), { "kind": "columns", "groups": 6, "size": 5, "a": 1, "b": 6 });
    assert.equal(layoutOf([3, 5, 7], [1]), null);
    // Per element of a row, per group, one for all, of the shape of x; per channel.
    assert.deepEqual(operandStrides([7], [3, 5, 7], [2]), { "a": 0, "b": 1 });
    assert.deepEqual(operandStrides([3, 5, 1], [3, 5, 7], [2]), { "a": 1, "b": 0 });
    assert.deepEqual(operandStrides([], [3, 5, 7], [2]), { "a": 0, "b": 0 });
    assert.deepEqual(operandStrides([3, 5, 7], [3, 5, 7], [2]), { "a": 7, "b": 1 });
    assert.deepEqual(operandStrides([6], [2, 3, 4, 6], [0, 1, 2]), { "a": 1, "b": 0 });
    // A value per element of the last axis only, where a group is two axes, or where each element
    // is a group: it repeats.
    assert.equal(operandStrides([1, 6], [3, 4, 6], [1, 2]), null);
    assert.equal(operandStrides([5], [6, 5], []), null);
});

test("normalization on several threads: the workers computing groups, with groups left over", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-normalize-workers", "options": { "threads": 3 } });
    // 1037 rows (blocks of 4, and 1 left over), and 37 channels (chunks of 16, blocks of 2, and 1
    // left over).
    const forms = [
        { "dtype": "float32", "shape": [17, 61, 64], "axes": [2], "scale": [64], "offset": [64] },
        { "dtype": "float64", "shape": [32, 8, 8, 37], "axes": [0, 1, 2], "scale": [37], "offset": [37] }
    ];
    for (const form of forms) {
        // Enough work for the threads (THREAD_WORK), and again until the workers took part.
        const { workerChunks } = device.pool;
        for (let round = 0; round < 50 && device.pool.workerChunks === workerChunks; round++) {
            compare(device, form);
        }
        assert.ok(device.pool.workerChunks > workerChunks, `the workers computed some groups of [${form.shape}]`);
    }
    device.destroy();
});
