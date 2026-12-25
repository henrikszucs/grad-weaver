// Pooling (src/ops/definitions/composite/pool.js), which is its decomposition into windows of
// slices and reshapes and a reduction: its values against direct loops over the windows in one
// to three dimensions, with NaN and infinities where the padding, a dropped rest and the
// positions between windows must not take them, and so max pooling's gradient (maxPoolGrad,
// pool-grad.js), with TensorFlow's padding and with PyTorch's (pads, ceil_mode,
// count_include_pad); windows that tile against the reshape the pooling layers used before; the
// dtypes. Its rules are in graph.test.js, its gradients in autodiff.test.js, and its compiled
// steps in compiler-kernels.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import { castValues } from "../../../src/core/dtype/index.js";
import { Random } from "../../../src/core/random.js";
import { assertClose, assertSameValues, evaluate, newGraph } from "../../helpers/helpers.js";

async function compute(values, shape, dtype, build) {
    const { graph, ops } = newGraph();
    const x = ops.input("x", shape, dtype);
    const [result] = await evaluate(graph, [build(ops, x)], { "feeds": { "x": [values, shape, dtype] } });
    return result;
}

const size = (shape) => shape.reduce((a, b) => a * b, 1);

// The position of each element of a shape, in order.
const positionsOf = (shape) => Array.from({ "length": size(shape) }, (_, offset) => {
    const position = [];
    for (let axis = shape.length - 1; axis >= 0; axis--) {
        position[axis] = offset % shape[axis];
        offset = Math.floor(offset / shape[axis]);
    }
    return position;
});
const offsetOf = (shape, position) => position.reduce((offset, at, axis) => offset * shape[axis] + at, 0);

/**
 * Where the windows go along each spatial axis of `sizes`, worked out here on their own: { out,
 * before, after }. "valid" pads nothing; "same" pads as a convolution does, an odd total putting
 * the extra position after; `pads` give [before, after] per axis in their place. ceilMode keeps
 * a last window that only partly fits where it starts inside x or its padding before, as
 * PyTorch's ceil_mode.
 */
function axesOf(sizes, { window, strides, padding = "valid", pads = null, ceilMode = false }) {
    return sizes.map((n, axis) => {
        let [before, after] = [0, 0];
        if (pads !== null) {
            [before, after] = pads.slice(2 * axis, 2 * axis + 2);
        } else if (padding === "same") {
            const total = Math.max((Math.ceil(n / strides[axis]) - 1) * strides[axis] + window[axis] - n, 0);
            [before, after] = [Math.floor(total / 2), total - Math.floor(total / 2)];
        }
        const span = n + before + after - window[axis];
        let out = (ceilMode ? Math.ceil(span / strides[axis]) : Math.floor(span / strides[axis])) + 1;
        if (ceilMode && (out - 1) * strides[axis] >= n + before) {
            out--;
        }
        return { out, before, after };
    });
}

/**
 * Pooling as a direct loop in float64: for each result position, the values of x inside its
 * window, and how many of its positions are inside x or (with countPadding) its padding.
 * `combine(values, counted)` makes the result of a window's values.
 */
function pooled(shape, x, settings, combine) {
    const { window, strides, countPadding = false } = settings;
    const sizes = shape.slice(1, -1);
    const axes = axesOf(sizes, settings);
    const resultShape = [shape[0], ...axes.map(({ out }) => out), shape.at(-1)];
    const values = positionsOf(resultShape).map(([b, ...rest]) => {
        const channel = rest.pop();
        const inside = [];
        let counted = 0;
        for (const taps of positionsOf(window)) {
            const at = rest.map((o, axis) => o * strides[axis] + taps[axis] - axes[axis].before);
            if (at.every((position, axis) => position >= 0 && position < sizes[axis])) {
                inside.push(x[offsetOf(shape, [b, ...at, channel])]);
                counted++;
            } else if (countPadding && at.every((position, axis) => position >= -axes[axis].before && position < sizes[axis] + axes[axis].after)) {
                counted++;
            }
        }
        return combine(inside, counted);
    });
    return { "shape": resultShape, values };
}

const largest = (values) => values.reduce((a, b) => Math.max(a, b), -Infinity);
const mean = (values, counted) => values.reduce((a, b) => a + b, 0) / counted;

// [shape, settings]: overlapping windows, a rest dropped, windows that tile, windows with
// positions between them, windows larger than the input, in one to three dimensions; then
// PyTorch's padding: pads on both sides or one, a last window of ceilMode, and averages that
// count the padding (but not past it).
const CASES = [
    [[2, 7, 3], { "window": [3], "strides": [2] }],
    [[2, 7, 3], { "window": [3], "strides": [1], "padding": "same" }],
    [[1, 3, 2], { "window": [4], "strides": [1], "padding": "same" }],
    [[2, 5, 6, 2], { "window": [2, 2], "strides": null }],
    [[2, 5, 6, 2], { "window": [3, 2], "strides": [2, 3], "padding": "same" }],
    [[1, 7, 8, 2], { "window": [2, 2], "strides": [3, 3] }],
    [[1, 6, 5, 1], { "window": [2, 3], "strides": [2, 2], "padding": "same" }],
    [[1, 4, 5, 5, 2], { "window": [2, 3, 2], "strides": [2, 1, 2], "padding": "same" }],
    [[2, 3, 4, 5, 1], { "window": [2, 2, 2], "strides": null }],
    [[1, 5, 3, 4, 2], { "window": [3, 1, 2], "strides": [1, 2, 3] }],
    [[2, 7, 3], { "window": [3], "strides": [2], "pads": [1, 1] }],
    [[2, 7, 3], { "window": [3], "strides": [2], "pads": [1, 1], "countPadding": true }],
    [[2, 8, 3], { "window": [3], "strides": [2], "pads": [1, 0], "ceilMode": true, "countPadding": true }],
    [[2, 5, 5, 1], { "window": [2, 2], "strides": [2, 2], "ceilMode": true }],
    [[1, 6, 7, 2], { "window": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1], "ceilMode": true }],
    [[1, 6, 7, 2], { "window": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1], "ceilMode": true, "countPadding": true }],
    [[1, 6, 7, 2], { "window": [3, 2], "strides": [2, 2], "pads": [1, 2, 0, 1], "countPadding": true }],
    [[1, 5, 4, 5, 2], { "window": [2, 3, 2], "strides": [2, 1, 2], "pads": [1, 0, 1, 1, 0, 1], "ceilMode": true, "countPadding": true }]
];

// The op's arguments after x of a case's settings: maxPool's, and avgPool's with countPadding.
const argumentsOf = ({ window, strides = null, padding = "valid", pads = null, ceilMode = false }) => [window, strides, padding, pads, ceilMode];
// The settings with their strides given (the window's where null), as the loops take them.
const stepped = (settings) => ({ ...settings, "strides": settings.strides ?? settings.window });
// A case's name.
const nameOf = (shape, settings, dtype) => `${shape}, ${JSON.stringify(settings)}, ${dtype}`;

test("maxPool and avgPool: the windows' largest values and means, NaN and infinities only where a window reads them", async () => {
    const random = new Random(29, "pooling values");
    // Small whole numbers, whose sums are exact in any order, and NaN and infinities among them.
    const numbers = (count) => Array.from({ "length": count }, () => {
        const pick = random.below(30);
        return pick === 0 ? NaN : pick === 1 ? Infinity : pick === 2 ? -Infinity : random.below(9) - 4;
    });
    for (const [shape, settings] of CASES) {
        const x = numbers(size(shape));
        for (const dtype of ["float32", "float64"]) {
            const name = nameOf(shape, settings, dtype);
            const max = await compute(x, shape, dtype, (ops, v) => ops.maxPool(v, ...argumentsOf(settings)));
            const expectedMax = pooled(shape, x, stepped(settings), largest);
            assert.deepEqual(max.shape, expectedMax.shape, name);
            assert.equal(max.dtype, dtype);
            assertSameValues(max.values, expectedMax.values, `maxPool, ${name}`);
            const average = await compute(x, shape, dtype, (ops, v) => ops.avgPool(v, ...argumentsOf(settings), settings.countPadding ?? false));
            const expectedAverage = pooled(shape, x, stepped(settings), mean).values;
            assertSameValues(average.values, dtype === "float32" ? expectedAverage.map(Math.fround) : expectedAverage, `avgPool, ${name}`);
        }
    }
});

/**
 * maxPoolGrad as a direct loop in float64: each window's gradient g shared by its positions that
 * its largest value is not above (ties and NaN share, a padded position, -Infinity, too), and
 * each element of x given the sum of its shares.
 */
function poolGradient(shape, x, g, settings) {
    const { window, strides } = settings;
    const sizes = shape.slice(1, -1);
    const { "shape": pooledShape, "values": largestOf } = pooled(shape, x, settings, largest);
    const before = axesOf(sizes, settings).map((axis) => axis.before);
    const gradient = new Array(size(shape)).fill(0);
    positionsOf(pooledShape).forEach(([b, ...rest], o) => {
        const channel = rest.pop();
        const y = largestOf[o];
        const sharing = [];
        let ties = 0;
        for (const taps of positionsOf(window)) {
            const at = rest.map((position, axis) => position * strides[axis] + taps[axis] - before[axis]);
            const inside = at.every((position, axis) => position >= 0 && position < sizes[axis]);
            const offset = inside ? offsetOf(shape, [b, ...at, channel]) : -1;
            if (!(y > (inside ? x[offset] : -Infinity))) {
                ties++;
                if (inside) {
                    sharing.push(offset);
                }
            }
        }
        sharing.forEach((offset) => {
            gradient[offset] += g[o] / ties;
        });
    });
    return gradient;
}

test("maxPoolGrad: a window's gradient shared by what nothing in it is above, the padding too, summed where windows overlap", async () => {
    const random = new Random(31, "pooling gradients");
    // Ties among small whole numbers, and NaN and infinities among them.
    const numbers = (count) => Array.from({ "length": count }, () => {
        const pick = random.below(30);
        return pick === 0 ? NaN : pick === 1 ? Infinity : pick === 2 ? -Infinity : random.below(5) - 2;
    });
    for (const [shape, settings] of CASES) {
        const x = numbers(size(shape));
        const pooledShape = pooled(shape, x, stepped(settings), largest).shape;
        const g = Array.from({ "length": size(pooledShape) }, () => random.below(9) - 4);
        const expected = poolGradient(shape, x, g, stepped(settings));
        for (const dtype of ["float32", "float64"]) {
            const name = nameOf(shape, settings, dtype);
            const { graph, ops } = newGraph();
            const [input, given] = [ops.input("x", shape, dtype), ops.input("g", pooledShape, dtype)];
            const result = ops.maxPoolGrad(input, ops.maxPool(input, ...argumentsOf(settings)), given, ...argumentsOf(settings));
            const [shares] = await evaluate(graph, [result], { "feeds": { "x": [x, shape, dtype], "g": [g, pooledShape, dtype] } });
            assert.deepEqual(shares.shape, shape, name);
            assert.equal(shares.dtype, dtype, name);
            assertClose(shares.values, expected, dtype === "float32" ? 1e-6 : 1e-12);
        }
    }
});

test("windows that tile the input give what the reshape and reduction of the pooling layers before gave, bit for bit", async () => {
    const random = new Random(30, "tiled pooling");
    const shape = [3, 6, 8, 4];
    const x = Array.from({ "length": size(shape) }, () => random.normal() * 10);
    const reshaped = (ops, v) => ops.reshape(v, [3, 3, 2, 2, 4, 4]);
    for (const [pool, reduce] of [["maxPool", "reduceMax"], ["avgPool", "reduceMean"]]) {
        const pooledValues = await compute(x, shape, "float32", (ops, v) => ops[pool](v, [2, 4]));
        const reducedValues = await compute(x, shape, "float32", (ops, v) => ops[reduce](reshaped(ops, v), [2, 4]));
        assert.deepEqual(pooledValues.shape, [3, 3, 2, 4]);
        assertSameValues(pooledValues.values, reducedValues.values, pool);
    }
});

test("max pooling keeps the dtype and pads with its lowest value; average pooling gives reduceMean's dtype", async () => {
    // int32's smallest value is a window's largest only where nothing inside is above it.
    const smallest = -(2 ** 31);
    const ints = await compute([smallest, 5, smallest, -7, smallest], [1, 5, 1], "int32", (ops, v) => ops.maxPool(v, [2], [1], "same"));
    assert.deepEqual(ints, { "shape": [1, 5, 1], "dtype": "int32", "values": [5, 5, -7, -7, smallest] });
    const bytes = await compute([0, 3, 0, 0], [1, 4, 1], "uint8", (ops, v) => ops.maxPool(v, [3], [2], "same"));
    assert.deepEqual(bytes, { "shape": [1, 2, 1], "dtype": "uint8", "values": [3, 0] });
    const bools = await compute([0, 0, 1, 0, 0], [1, 5, 1], "bool", (ops, v) => ops.maxPool(v, [2], [2], "same"));
    assert.deepEqual(bools, { "shape": [1, 3, 1], "dtype": "bool", "values": [0, 1, 0] });
    // A float without infinities pads with its lowest number, which is also a window's largest
    // where nothing inside is above it.
    const narrow = await compute([-448, -448, 1, -2], [1, 4, 1], "fp8_e4m3", (ops, v) => ops.maxPool(v, [3], [1], "same"));
    assert.deepEqual(narrow, { "shape": [1, 4, 1], "dtype": "fp8_e4m3", "values": [-448, 1, 1, 1] });
    const halves = await compute([NaN, -Infinity, 1, -Infinity], [1, 2, 2, 1], "float16", (ops, v) => ops.maxPool(v, [2, 2], [1, 1], "same"));
    assertSameValues(halves.values, [NaN, -Infinity, 1, -Infinity]);

    // Integers are averaged as floats: no sum wraps, and the padding is not counted.
    const big = 2 ** 30;
    const averaged = await compute([big, big, big, 3], [1, 4, 1], "int32", (ops, v) => ops.avgPool(v, [3], [1], "same"));
    assert.deepEqual(averaged, { "shape": [1, 4, 1], "dtype": "float32", "values": [big, big, Math.fround(Math.fround(2 * big + 3) / 3), Math.fround(Math.fround(big + 3) / 2)] });
    const valid = await compute([1, 2, 4, 8, 16], [1, 5, 1], "int8", (ops, v) => ops.avgPool(v, [2]));
    assert.deepEqual(valid, { "shape": [1, 2, 1], "dtype": "float32", "values": [1.5, 6] });
    // A narrow float is summed in float32, then rounded once more: its sum may be beyond its range.
    const wide = await compute([288, 384, 416], [1, 3, 1], "fp8_e4m3", (ops, v) => ops.avgPool(v, [3], [1], "same"));
    assert.equal(wide.dtype, "fp8_e4m3");
    assertSameValues(wide.values, Array.from(castValues(Float64Array.from([336, Math.fround(1088 / 3), 400]), "fp8_e4m3")));
    const halfMeans = await compute([1, 2, 3, 4, 5, 6], [1, 6, 1], "float16", (ops, v) => ops.avgPool(v, [4], [3], "same"));
    assert.equal(halfMeans.dtype, "float16");
    assertSameValues(halfMeans.values, [2.5, 5]);
    // Counting the padding, as PyTorch's count_include_pad: each window of 3 divided by 3.
    const counted = await compute([big, big, big, 3], [1, 4, 1], "int32", (ops, v) => ops.avgPool(v, [3], [1], "valid", [1, 1], false, true));
    assert.deepEqual(counted, { "shape": [1, 4, 1], "dtype": "float32", "values": [Math.fround(2 * big / 3), big, Math.fround(Math.fround(2 * big + 3) / 3), Math.fround(Math.fround(big + 3) / 3)] });
    // A max pool's pads hold the dtype's lowest value, as "same" padding does.
    const paddedInts = await compute([smallest, 5, smallest], [1, 3, 1], "int32", (ops, v) => ops.maxPool(v, [2], [1], "valid", [1, 1]));
    assert.deepEqual(paddedInts, { "shape": [1, 4, 1], "dtype": "int32", "values": [smallest, 5, 5, smallest] });
});
