// The conformance cases of the reductions, scans, softmax and normalization: over one axis, several
// and all, kept or not, with edge values (NaN, infinities and -0 in sums and maxima, ties in
// argMax) and with numbers from a seed. Free of Node.

import { BATCH } from "../../../src/core/graph/batch.js";

const x = (shape, extra = {}) => ({ shape, "dtype": "x", ...extra });
const edges = (shape, extra = {}) => x(shape, { "values": "edges", ...extra });

// The usual cases of a reduction with `axes` and `keepDims`.
const reduction = [
    { "name": "one axis, edges", "inputs": [edges([3, 9, 2])], "attrs": { "axes": [1] } },
    { "name": "all", "inputs": [x([4, 5])], "attrs": {} },
    { "name": "two axes kept, batch", "inputs": [x([BATCH, 3, 4], { "feed": [2, 3, 4] })], "attrs": { "axes": [0, 2], "keepDims": true } },
    { "name": "long", "inputs": [x([2, 300])], "attrs": { "axes": [1] } },
    { "name": "empty", "inputs": [x([0, 4])], "attrs": { "axes": [0] } }
];

// Long groups (a workgroup each on the GPUs, logsumexp.js), a row of each kind: finite values whose
// exps overflow unshifted, -Infinity among them; with +Infinity; with NaN; -Infinity alone.
const LONG_ROWS = [
    (i) => (i % 7 === 3 ? -Infinity : 60 + (i % 41)),
    (i) => (i === 150 ? Infinity : (i % 16) / 4),
    (i) => (i === 299 ? NaN : -(i % 9)),
    () => -Infinity
].flatMap((row) => Array.from({ "length": 300 }, (_, i) => row(i)));

// reduceWidened's: each reduction it widens, over one axis and all, to float32 and float64.
const widened = ["sum", "mean", "variance"].flatMap((reduction) => [
    { "name": `${reduction}, one axis, edges`, "inputs": [edges([3, 9, 2])], "attrs": { reduction, "axes": [1], "dtype": "float32" } },
    { "name": `${reduction}, all, kept`, "inputs": [x([4, 5])], "attrs": { reduction, "keepDims": true, "dtype": "float64" } }
]);

// The cases of argMax and argMin: ties (small whole numbers) and edge values.
const pick = [
    { "name": "edges", "inputs": [edges([3, 9])], "attrs": { "axis": -1 } },
    { "name": "ties", "inputs": [x([4, 6], { "values": [1, -1, 0, 1, 2, 2, -0] })], "attrs": { "axis": 0, "keepDims": true } }
];

// The cases of softmax and logSoftmax.
const softmax = [
    { "name": "edges", "inputs": [edges([3, 9])], "attrs": {} },
    { "name": "first axis", "inputs": [x([5, 3], { "range": [-60, 60] })], "attrs": { "axis": 0 } }
];

// Normalization's statistics, made from x as a layer makes them.
const statistics = (axes) => (ops, [input, scale, gradient]) => [input, scale, gradient, ops.reduceMean(input, axes, true), ops.variance(input, axes, true)];
const given = (axes, keepDims) => (ops, [input, scale, offset]) => [input, scale, offset, ops.reduceMean(input, axes, keepDims), ops.add(ops.variance(input, axes, keepDims), 1e-3)];

export const REDUCTION_CASES = [
    ["reduceSum", reduction],
    ["reduceMean", reduction],
    ["reduceMax", reduction],
    ["reduceMin", reduction],
    ["reduceAny", reduction],
    ["reduceAll", reduction],
    ["variance", reduction],
    ["reduceWidened", widened],
    ["logSumExp", [...reduction, { "name": "long rows of each kind", "inputs": [x([4, 300], { "values": LONG_ROWS })], "attrs": { "axes": [1] } }]],
    ["argMax", pick],
    ["argMin", pick],
    ["softmax", softmax],
    ["logSoftmax", softmax],
    ["cumulativeSum", [
        { "name": "edges", "inputs": [edges([3, 9])], "attrs": { "axis": 1 } },
        { "name": "exclusive, reversed", "inputs": [x([4, 5])], "attrs": { "axis": 0, "exclusive": true, "reverse": true } }
    ]],
    ["reduceMaxGrad", [
        {
            "name": "ties",
            "inputs": [x([3, 4, 5], { "values": [1, 2, 2, 0, -1, 2] }), x([3, 1, 5])],
            "prepare": (ops, [input, gradient]) => [input, ops.reduceMax(input, [1], true), gradient],
            "attrs": { "axes": [1], "keepDims": true }
        },
        {
            "name": "dropped axes",
            "inputs": [x([2, 3, 4]), x([2])],
            "prepare": (ops, [input, gradient]) => [input, ops.reduceMax(input, [1, 2]), gradient],
            "attrs": { "axes": [1, 2] }
        }
    ]],
    ["normalize", [
        { "name": "per channel", "inputs": [x([2, 3, 4, 5]), x([5]), x([5])], "attrs": { "axes": [0, 1, 2] } },
        { "name": "per sample", "inputs": [x([3, 4, 6]), x([6]), x([6])], "attrs": { "axes": [2], "epsilon": 1e-5 } }
    ]],
    // With x's own statistics, as batch normalization gives them: the mean, and the variance plus
    // epsilon, which the gradient's differences go through too.
    ["normalizeWith", [
        { "name": "per channel", "inputs": [x([2, 3, 4, 5]), x([5]), x([5])], "prepare": given([0, 1, 2], false), "attrs": { "axes": [0, 1, 2] } },
        { "name": "kept axes", "inputs": [x([3, 5, 2]), x([1, 5, 1]), x([5, 1])], "prepare": given([0, 2], true), "attrs": { "axes": [0, 2] } }
    ]],
    ["normalizeGrad", [
        { "name": "per channel", "inputs": [x([2, 3, 4, 5]), x([5]), x([2, 3, 4, 5])], "prepare": statistics([0, 1, 2]), "attrs": { "axes": [0, 1, 2] } },
        { "name": "per sample", "inputs": [x([3, 4, 6]), x([6]), x([3, 4, 6])], "prepare": statistics([2]), "attrs": { "axes": [2], "epsilon": 1e-2 } }
    ]]
];
