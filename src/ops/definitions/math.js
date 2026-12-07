// Element-wise ops of mathematics beyond arithmetic (see elementwise.js for those): powers, the
// trigonometric functions, rounding, the floored remainder, erf, log1p and expm1. Their reference
// kernels are in ops/reference/math.js, the functions JavaScript lacks in ops/reference/functions.js.

import { broadcastShapes } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, real, unbroadcast } from "./rules.js";

const inputShape = ([x]) => x;
const broadcast = ([a, b]) => broadcastShapes(a, b);
const arithmeticOf = ([x]) => arithmetic(x, x);
const realOf = ([x]) => real(x);

// x to the power y, as Math.pow: NaN for a negative x and a y that is not whole; 1 where y is 0,
// even for NaN; NaN for 1 to an infinite or NaN power (where C's pow gives 1). The result is a
// float, as for division: a power of integers can be a fraction, or pass every integer dtype.
defineOp({
    "name": "pow",
    "inputs": ["x", "y"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([x, y]) => real(arithmetic(x, y)),
    // y x^(y-1) and log(x) x^y, as PyTorch has them: 0 for x where y is 0, and for y where x is 0
    // and y is not negative (where x^(y-1) and log(x) would be infinite).
    "grad": (ops, [x, y], [result], [g]) => [
        unbroadcast(ops, ops.mul(g, ops.select(ops.equal(y, 0), 0, ops.mul(y, ops.pow(x, ops.sub(y, 1))))), x.shape),
        unbroadcast(ops, ops.mul(g, ops.select(ops.logicalAnd(ops.equal(x, 0), ops.logicalNot(ops.greater(0, y))), 0, ops.mul(ops.log(x), result))), y.shape)
    ]
});

// Math.sin and Math.cos, in radians.
defineOp({
    "name": "sin",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": realOf,
    "grad": (ops, [x], outputs, [g]) => [ops.mul(g, ops.cos(x))]
});

defineOp({
    "name": "cos",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": realOf,
    "grad": (ops, [x], outputs, [g]) => [ops.neg(ops.mul(g, ops.sin(x)))]
});

// Rounding to an integer, in the dtype of x (bools count, as int32); an integer stays as it is.
// round takes halfway cases to the even integer, as PyTorch, NumPy and WGSL do (not Math.round,
// which takes them up). sign is -1, 0 or 1, as Math.sign: -0 stays -0 and NaN stays NaN. Each is
// flat almost everywhere, so no gradient flows through it, as through a comparison.
for (const name of ["floor", "ceil", "round", "sign"]) {
    defineOp({
        name,
        "inputs": ["x"],
        "elementwise": true,
        "shape": inputShape,
        "dtype": arithmeticOf,
        "grad": () => [null]
    });
}

// The floored remainder of x / y, which has the sign of y, as PyTorch's remainder, TensorFlow's
// floormod and Python's % (not JavaScript's %, whose result has the sign of x). By 0 it is NaN in
// a float, 0 in an integer dtype (as a typed array stores NaN).
defineOp({
    "name": "mod",
    "inputs": ["x", "y"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([x, y]) => arithmetic(x, y),
    // x - floor(x / y) y: 1 for x, -floor(x / y) for y.
    "grad": (ops, [x, y], outputs, [g]) => [
        unbroadcast(ops, g, x.shape),
        unbroadcast(ops, ops.neg(ops.mul(g, ops.floor(ops.div(x, y)))), y.shape)
    ]
});

// The error function, as fdlibm calculates it (see ops/reference/functions.js).
defineOp({
    "name": "erf",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": realOf,
    // 2 / sqrt(pi) exp(-x^2)
    "grad": (ops, [x], outputs, [g]) => [ops.mul(g, ops.mul(ops.exp(ops.neg(ops.mul(x, x))), 2 / Math.sqrt(Math.PI)))]
});

// log(1 + x) and exp(x) - 1, accurate where x is near 0 (Math.log1p and Math.expm1).
defineOp({
    "name": "log1p",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": realOf,
    "grad": (ops, [x], outputs, [g]) => [ops.div(g, ops.add(x, 1))]
});

defineOp({
    "name": "expm1",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": realOf,
    // From the result: exp(x) = y + 1.
    "grad": (ops, inputs, [y], [g]) => [ops.mul(g, ops.add(y, 1))]
});
