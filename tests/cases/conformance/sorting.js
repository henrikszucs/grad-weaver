// The conformance cases of sorting and the top k (argSort, sort, argTopK, topK): edge values (NaN,
// infinities, -0 beside +0), ties (small whole numbers, which every dtype holds), both directions,
// an inner axis, many short rows and rows longer than a workgroup's memory (which the GPUs sort
// in passes), the batch dimension, and rows of one element and of none. Free of Node.

import { BATCH } from "../../../src/core/graph/batch.js";

const x = (shape, extra = {}) => ({ shape, "dtype": "x", ...extra });
const TIES = [1, -1, 0, 1, 2, 2, -0, 0, -1];

// The cases of argSort and sort.
const sorting = [
    { "name": "edges", "inputs": [x([3, 27], { "values": "edges" })], "attrs": { "axis": -1 } },
    { "name": "edges, descending", "inputs": [x([3, 27], { "values": "edges" })], "attrs": { "axis": 1, "descending": true } },
    { "name": "ties along the first axis, descending", "inputs": [x([9, 4], { "values": TIES })], "attrs": { "axis": 0, "descending": true } },
    { "name": "an inner axis", "inputs": [x([3, 37, 5])], "attrs": { "axis": 1 } },
    { "name": "many short rows", "inputs": [x([200, 3], { "values": TIES })], "attrs": {} },
    { "name": "rows longer than a workgroup's memory", "inputs": [x([2, 5000])], "attrs": { "axis": 1, "descending": true } },
    { "name": "batch", "inputs": [x([BATCH, 6], { "feed": [3, 6], "values": TIES })], "attrs": { "axis": 1 } },
    { "name": "rows of one element", "inputs": [x([4, 1])], "attrs": {} },
    { "name": "empty rows", "inputs": [x([3, 0])], "attrs": {} }
];

// The cases of argTopK and topK.
const top = [
    { "name": "a k of 1, edges", "inputs": [x([4, 9], { "values": "edges" })], "attrs": { "k": 1 } },
    { "name": "a k of the whole row, the smallest", "inputs": [x([3, 7], { "values": "edges" })], "attrs": { "k": 7, "largest": false } },
    { "name": "ties, an inner axis", "inputs": [x([3, 6, 4], { "values": TIES })], "attrs": { "k": 3, "axis": 1 } },
    { "name": "a long row", "inputs": [x([1, 3000])], "attrs": { "k": 5 } },
    { "name": "a k of 0", "inputs": [x([2, 5])], "attrs": { "k": 0 } }
];

export const SORTING_CASES = [
    ["argSort", sorting],
    ["sort", sorting],
    ["argTopK", top],
    ["topK", top]
];
