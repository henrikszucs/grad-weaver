// The conformance cases of gathering and scattering (along an axis too), the largest by index, one-hot
// rows, the value of a named class, random numbers and quantization (with the products of a
// quantized weight): indices that name nothing (-1, and one past the end) among the others, codes
// at their limits, and scales per tensor and per channel. Free of Node.

import { DTYPES } from "./values.js";

const x = (shape, extra = {}) => ({ shape, "dtype": "x", ...extra });
const indices = (shape, below) => ({ shape, "dtype": "int32", "values": "indices", below });
// Indices of the second swept dtype: the cases with them (`pairs`) meet every integer dtype as
// indices, which these ops take (-1 becomes the largest value of an unsigned one: still no row).
const anyIndices = (shape, below) => ({ shape, "dtype": "y", "values": "indices", below });
// Indices given, int32, or of the second swept dtype (`pairs`).
const named = (values, dtype = "int32") => ({ "shape": [values.length], dtype, values });
// indexMax's indices along 9 slices into 5 places: every place named, some by several slices, -1
// and 5 naming none. A place no index names keeps the dtype's smallest value, -Infinity for a
// float, which the gradient check cannot difference: only one case below leaves places unnamed.
const LARGEST = [2, 0, 4, 2, 1, 3, -1, 0, 5];

// A scale: float32, and differentiated in the gradient check (`grad`).
const scale = (shape, values = [0.75, 0.5, 2.25, 1e-3]) => ({ shape, "dtype": "float32", values, "grad": true });

// A float32 input of a product of codes, differentiated in the gradient check.
const floats = (shape) => ({ shape, "dtype": "float32", "grad": true });

// The integer dtypes of codes.
const CODES = ["int8", "int4", "int5", "uint8", "int32"];

export const INDEXING_CASES = [
    ["gather", [
        { "name": "rows", "inputs": [x([5, 3], { "values": "edges" }), indices([7], 5)] },
        { "name": "a matrix of indices", "inputs": [x([4, 2, 2]), indices([2, 3], 4)] },
        { "name": "indices of every dtype", "pairs": true, "inputs": [x([5, 3]), anyIndices([7], 5)] }
    ]],
    ["scatterAdd", [
        { "name": "rows", "inputs": [indices([8], 4), x([8, 3])], "attrs": { "rows": 4 } },
        { "name": "indices of every dtype", "pairs": true, "inputs": [anyIndices([8], 4), x([8, 3])], "attrs": { "rows": 4 } },
        { "name": "edges", "inputs": [indices([9], 3), x([9, 3], { "values": "edges" })], "attrs": { "rows": 3 } }
    ]],
    ["indexSelect", [
        { "name": "middle axis", "inputs": [x([3, 5, 2], { "values": "edges" }), indices([6], 5)], "attrs": { "axis": 1 } },
        { "name": "last axis", "inputs": [x([2, 4]), indices([3], 4)], "attrs": { "axis": 1 } },
        { "name": "indices of every dtype", "pairs": true, "inputs": [x([2, 4]), anyIndices([3], 4)], "attrs": { "axis": 1 } }
    ]],
    ["indexAdd", [
        { "name": "middle axis", "inputs": [x([3, 6, 2]), indices([6], 5)], "attrs": { "axis": 1, "size": 5 } },
        { "name": "indices of every dtype", "pairs": true, "inputs": [x([3, 6, 2]), anyIndices([6], 5)], "attrs": { "axis": 1, "size": 5 } },
        { "name": "edges", "inputs": [x([9, 3], { "values": "edges" }), indices([9], 4)], "attrs": { "axis": 0, "size": 4 } }
    ]],
    ["indexMax", [
        { "name": "middle axis", "inputs": [x([3, 9, 2]), named(LARGEST)], "attrs": { "axis": 1, "size": 5 } },
        { "name": "indices of every dtype", "pairs": true, "inputs": [x([3, 9, 2]), named(LARGEST, "y")], "attrs": { "axis": 1, "size": 5 } },
        // NaN, infinities, -0 beside +0, and ties.
        { "name": "edges", "inputs": [x([9, 3], { "values": "edges" }), named([3, 0, 1, 2, 0, 3, 1, -1, 2])], "attrs": { "axis": 0, "size": 4 } },
        // Places 1, 2 and 4 keep the smallest value: -Infinity, an integer's smallest, false, or
        // what a narrow float rounds -Infinity to. Its dtypes leave float64 out, which keeps the
        // case out of the gradient check (tests/cases/webgpu/kernels.js has float64's).
        { "name": "places no index names", "inputs": [x([2, 4, 3]), named([3, 3, 0, -1])], "attrs": { "axis": 1, "size": 5 }, "dtypes": DTYPES.filter((dtype) => dtype !== "float64") }
    ]],
    ["indexMaxGrad", [
        {
            "name": "ties, and an index that names no place",
            "inputs": [x([3, 9, 2], { "values": [1, 2, 2, 0, -1, 2, 2] }), named(LARGEST), x([3, 5, 2])],
            "prepare": (ops, [values, at, gradient]) => [values, at, ops.indexMax(values, at, 1, 5), gradient],
            "attrs": { "axis": 1 }
        }
    ]],
    ["takeAlong", [
        { "name": "middle axis", "inputs": [x([3, 5, 2], { "values": "edges" }), indices([3, 4, 2], 5)], "attrs": { "axis": 1 } },
        { "name": "last axis, more indices than positions", "inputs": [x([2, 4]), indices([2, 6], 4)], "attrs": { "axis": 1 } },
        { "name": "indices of every dtype", "pairs": true, "inputs": [x([2, 4]), anyIndices([2, 3], 4)], "attrs": { "axis": 1 } }
    ]],
    ["addAlong", [
        { "name": "middle axis", "inputs": [x([3, 6, 2]), indices([3, 6, 2], 5)], "attrs": { "axis": 1, "size": 5 } },
        { "name": "indices of every dtype", "pairs": true, "inputs": [x([3, 6, 2]), anyIndices([3, 6, 2], 5)], "attrs": { "axis": 1, "size": 5 } },
        { "name": "edges", "inputs": [x([9, 3], { "values": "edges" }), indices([9, 3], 4)], "attrs": { "axis": 0, "size": 4 } }
    ]],
    ["oneHot", ["float32", "int8", "bool"].map((dtype) => ({
        "name": `as ${dtype}`, "inputs": [x([6], { "values": "indices", "below": 4 })], "attrs": { "depth": 4, dtype }
    }))],
    ["classValue", [
        { "name": "rows", "inputs": [x([6, 5], { "values": "edges" }), indices([6], 5)] },
        { "name": "a sequence's", "inputs": [x([2, 3, 4]), indices([2, 3], 4)] },
        { "name": "targets of every dtype", "pairs": true, "inputs": [x([7, 3]), anyIndices([7], 3)] }
    ]],
    ["randomUniform", [
        { "name": "a matrix", "inputs": [{ "shape": [], "dtype": "uint32", "values": [7] }], "attrs": { "shape": [3, 40], "seed": 5, "stream": "conformance" } }
    ]],
    ["randomNormal", [
        { "name": "a matrix", "inputs": [{ "shape": [], "dtype": "uint32", "values": [7] }], "attrs": { "shape": [3, 41], "seed": 5, "stream": "conformance" } }
    ]],
    ["quantize", CODES.flatMap((dtype) => [
        { "name": `${dtype}, one scale`, "inputs": [x([27], { "values": "edges" }), scale([], [0.75])], "attrs": { dtype } },
        { "name": `${dtype}, per channel`, "inputs": [x([5, 4], { "range": [-300, 300] }), scale([4])], "attrs": { dtype } }
    ])],
    ["dequantize", [
        { "name": "per channel", "inputs": [x([5, 4], { "values": "edges" }), scale([4])], "dtypes": CODES },
        { "name": "one scale", "inputs": [x([6], { "values": "edges" }), scale([], [0.25])], "dtypes": CODES }
    ]],
    ["fakeQuantize", ["int8", "int4"].map((dtype) => ({
        "name": dtype, "inputs": [x([6, 4], { "range": [-9, 9] })], "attrs": { dtype }
    }))],
    ["quantizedMatmul", [
        {
            "name": "per row and column",
            "inputs": [x([3, 4], { "values": "edges" }), scale([3, 1]), x([4, 2], { "values": "edges" }), scale([2])],
            "dtypes": CODES
        },
        {
            "name": "one scale each",
            "inputs": [x([2, 5]), scale([], [0.5]), x([5, 3]), scale([], [0.125])],
            "dtypes": CODES
        }
    ]],
    ["dequantizedMatmul", [
        { "name": "per column", "inputs": [floats([3, 4]), x([4, 2], { "values": "edges" }), scale([2])], "dtypes": CODES },
        { "name": "one scale, a batch of rows", "inputs": [floats([2, 3, 5]), x([5, 3]), scale([], [0.25])], "dtypes": CODES }
    ]],
    ["dequantizedDense", [
        { "name": "per column", "inputs": [floats([3, 4]), x([4, 2], { "values": "edges" }), scale([1, 2]), floats([2])], "dtypes": CODES },
        { "name": "relu", "inputs": [floats([3, 5]), x([5, 3]), scale([], [0.25]), floats([3])], "attrs": { "activation": "relu" }, "dtypes": CODES }
    ]]
];
