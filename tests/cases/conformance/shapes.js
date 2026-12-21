// The conformance cases of the ops that move values without calculating: reshaping, transposing,
// broadcasting, slicing and joining, flipping, rolling, tiling, padding, and moving pixels to
// channels and back. Edge values, since a copy must keep -0 and NaN. Free of Node.

import { BATCH } from "../../../src/core/graph/batch.js";

const x = (shape, extra = {}) => ({ shape, "dtype": "x", "values": "edges", ...extra });

export const SHAPE_CASES = [
    ["reshape", [
        { "name": "regrouped", "inputs": [x([2, 3, 4])], "attrs": { "shape": [6, 4] } },
        { "name": "merged with the batch", "inputs": [x([BATCH, 3, 4], { "feed": [2, 3, 4] })], "attrs": { "shape": [BATCH, 12] } },
        { "name": "empty", "inputs": [x([0, 4])], "attrs": { "shape": [2, 0, 2] } }
    ]],
    ["transpose", [
        { "name": "reversed", "inputs": [x([2, 3, 4])], "attrs": {} },
        { "name": "rotated", "inputs": [x([2, 3, 4])], "attrs": { "axes": [2, 0, 1] } },
        { "name": "batch", "inputs": [x([BATCH, 5], { "feed": [3, 5] })], "attrs": { "axes": [1, 0] } }
    ]],
    ["broadcastTo", [
        { "name": "column", "inputs": [x([3, 1])], "attrs": { "shape": [2, 3, 4] } },
        { "name": "scalar", "inputs": [x([])], "attrs": { "shape": [2, 2] } }
    ]],
    ["dim", [
        { "name": "batch", "inputs": [x([BATCH, 3], { "feed": [5, 3] })], "attrs": { "axis": 0 } },
        { "name": "fixed", "inputs": [x([2, 7])], "attrs": { "axis": 1 } }
    ]],
    ["concat", [
        { "name": "columns", "inputs": [x([2, 3]), x([2, 1]), x([2, 0])], "attrs": { "axis": 1 } },
        { "name": "rows", "inputs": [x([1, 4]), x([3, 4])], "attrs": { "axis": 0 } },
        // More inputs than a dispatch of the GPUs joins (7), empty ones among them.
        { "name": "many", "inputs": [1, 2, 0, 3, 1, 1, 4, 0, 2, 1, 5, 1, 0, 2, 3, 1].map((width) => x([3, width, 2])), "attrs": { "axis": 1 } }
    ]],
    ["slice", [
        { "name": "middle", "inputs": [x([4, 6])], "attrs": { "axis": 1, "start": 1, "size": 3 } },
        { "name": "none", "inputs": [x([4, 6])], "attrs": { "axis": 0, "start": 2, "size": 0 } }
    ]],
    ["flip", [
        { "name": "two axes", "inputs": [x([2, 3, 4])], "attrs": { "axes": [0, 2] } }
    ]],
    ["roll", [
        { "name": "back", "inputs": [x([3, 5])], "attrs": { "shift": -2, "axis": 1 } },
        { "name": "more than around", "inputs": [x([3, 5])], "attrs": { "shift": 7, "axis": 0 } }
    ]],
    ["tile", [
        { "name": "three axes", "inputs": [x([2, 1, 3])], "attrs": { "reps": [2, 3, 1] } }
    ]],
    ["repeat", [
        { "name": "rows", "inputs": [x([3, 2])], "attrs": { "repeats": 2, "axis": 0 } },
        { "name": "columns", "inputs": [x([3, 2])], "attrs": { "repeats": 3, "axis": 1 } }
    ]],
    ["stack", [
        { "name": "middle", "inputs": [x([2, 3]), x([2, 3]), x([2, 3])], "attrs": { "axis": 1 } }
    ]],
    ["pad", [
        { "name": "constant", "inputs": [x([2, 3])], "attrs": { "pads": [1, 0, 2, 1], "value": 1.5 } },
        { "name": "reflect", "inputs": [x([3, 4])], "attrs": { "pads": [2, 1, 1, 3], "mode": "reflect" } },
        { "name": "replicate", "inputs": [x([3, 4])], "attrs": { "pads": [0, 2, 3, 0], "mode": "replicate" } }
    ]],
    ["spaceToDepth", [
        { "name": "blocks of 2", "inputs": [x([1, 4, 6, 2])], "attrs": { "blockSize": 2 } }
    ]],
    ["depthToSpace", [
        { "name": "blocks of 2", "inputs": [x([1, 2, 3, 8])], "attrs": { "blockSize": 2 } }
    ]],
    ["stopGradient", [
        { "name": "edges", "inputs": [x([27])] }
    ]]
];
