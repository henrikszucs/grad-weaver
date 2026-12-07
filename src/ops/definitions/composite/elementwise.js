// Composite element-wise ops over the primitives of elementwise.js, math.js and logical.js: the
// other comparisons, logicalXor, trunc, square, reciprocal, rsqrt and clip. Each decomposition is
// exact (for NaN and -0 too), so the op means no more than its name.

import { promote } from "../../../core/dtype/index.js";
import { broadcastShapes } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { arithmetic, logicalOf, real } from "../rules.js";

const broadcast = ([a, b]) => broadcastShapes(a, b);

// A comparison of two values of any dtypes, as numbers, made of greater and equal: a bool, false
// where either is NaN.
function comparison(name, decompose) {
    defineOp({
        name,
        "inputs": ["a", "b"],
        "scalars": true,
        "elementwise": true,
        "shape": broadcast,
        "dtype": () => "bool",
        decompose,
        "grad": () => [null, null]
    });
}

comparison("less", (ops, [a, b]) => ops.greater(b, a));
comparison("lessEqual", (ops, [a, b]) => ops.logicalOr(ops.greater(b, a), ops.equal(a, b)));
comparison("greaterEqual", (ops, [a, b]) => ops.logicalOr(ops.greater(a, b), ops.equal(a, b)));
comparison("notEqual", (ops, [a, b]) => ops.logicalNot(ops.equal(a, b)));

// True where exactly one of two bools is.
defineOp({
    "name": "logicalXor",
    "inputs": ["a", "b"],
    "elementwise": true,
    "shape": broadcast,
    "dtype": logicalOf("logicalXor"),
    "decompose": (ops, [a, b]) => ops.logicalNot(ops.equal(a, b)),
    "grad": () => [null, null]
});

// Toward zero: ceil below 0, floor elsewhere (so -0.5 gives -0, and NaN stays NaN). An integer
// stays as it is; a bool counts, as int32.
defineOp({
    "name": "trunc",
    "inputs": ["x"],
    "elementwise": true,
    "shape": ([x]) => x,
    "dtype": ([x]) => arithmetic(x, x),
    "decompose": (ops, [x]) => ops.select(ops.greater(0, x), ops.ceil(x), ops.floor(x)),
    "grad": () => [null]
});

// x times x, in the dtype of x (bools count, as int32).
defineOp({
    "name": "square",
    "inputs": ["x"],
    "elementwise": true,
    "shape": ([x]) => x,
    "dtype": ([x]) => arithmetic(x, x),
    "decompose": (ops, [x]) => ops.mul(x, x)
});

// A float result in the op's dtype: next to a packed float, a 1 is a float32 constant, and the
// result float32 (see the op builder), rounded to the op's dtype once.
function inDType(ops, value, dtype) {
    return value.dtype === dtype ? value : ops.cast(value, dtype);
}

// 1 / x and 1 / sqrt(x). A float keeps its dtype; integers and bools give float32.
defineOp({
    "name": "reciprocal",
    "inputs": ["x"],
    "elementwise": true,
    "shape": ([x]) => x,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x]) => inDType(ops, ops.div(1, x), real(x.dtype))
});

defineOp({
    "name": "rsqrt",
    "inputs": ["x"],
    "elementwise": true,
    "shape": ([x]) => x,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x]) => inDType(ops, ops.div(1, ops.sqrt(x)), real(x.dtype))
});

// x limited to [min, max]: minimum(maximum(x, min), max), so NaN stays NaN, and where min is
// above max the result is max (as in NumPy and PyTorch). The dtype is the one the three promote
// to; a plain number takes the dtype of x where that holds it.
defineOp({
    "name": "clip",
    "inputs": ["x", "min", "max"],
    "scalars": true,
    "elementwise": true,
    "shape": ([x, min, max]) => broadcastShapes(x, broadcastShapes(min, max)),
    "dtype": ([x, min, max]) => promote(promote(x, min), max),
    "decompose": (ops, [x, min, max]) => ops.minimum(ops.maximum(x, min), max)
});
