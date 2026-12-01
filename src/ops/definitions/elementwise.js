// Element-wise ops: each output element depends only on the matching input elements.
// Ops with several inputs follow NumPy's broadcasting rules.
//
// A gradient rule is `grad(ops, inputs, outputs, outputGradients, attrs)`. It returns one
// gradient per input, or null where no gradient flows. It may use the op's inputs and outputs,
// but nothing from inside the op.

import { promote } from "../../core/dtype/index.js";
import { broadcastShapes } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, real, unbroadcast } from "./rules.js";

const inputShape = ([x]) => x;
const broadcast = ([a, b]) => broadcastShapes(a, b);

// --- Two inputs -------------------------------------------------------------------------------

defineOp({
    "name": "add",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([a, b]) => arithmetic(a, b),
    "grad": (ops, [a, b], outputs, [g]) => [unbroadcast(ops, g, a.shape), unbroadcast(ops, g, b.shape)]
});

defineOp({
    "name": "sub",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([a, b]) => arithmetic(a, b),
    "grad": (ops, [a, b], outputs, [g]) => [unbroadcast(ops, g, a.shape), unbroadcast(ops, ops.neg(g), b.shape)]
});

defineOp({
    "name": "mul",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([a, b]) => arithmetic(a, b),
    "grad": (ops, [a, b], outputs, [g]) => [
        unbroadcast(ops, ops.mul(g, b), a.shape),
        unbroadcast(ops, ops.mul(g, a), b.shape)
    ]
});

// True division: integers divide to a float, as in Python and PyTorch.
defineOp({
    "name": "div",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([a, b]) => real(arithmetic(a, b)),
    // d(a/b)/da = 1/b and d(a/b)/db = -a/b^2 = -(a/b)/b.
    "grad": (ops, [a, b], [y], [g]) => [
        unbroadcast(ops, ops.div(g, b), a.shape),
        unbroadcast(ops, ops.neg(ops.div(ops.mul(g, y), b)), b.shape)
    ]
});

// A comparison is flat almost everywhere, so no gradient flows through it.
defineOp({
    "name": "greater",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": () => "bool",
    "grad": () => [null, null]
});

// The gradient of maximum and minimum: the input that was chosen gets all of it. Where neither
// is chosen (the two tie, or one is NaN), each gets half, as elements that tie for reduceMax's
// largest share its gradient.
function chosenGradients(ops, a, b, g, aChosen, bChosen) {
    const half = ops.mul(g, 0.5);
    return [
        unbroadcast(ops, ops.select(aChosen, g, ops.select(bChosen, 0, half)), a.shape),
        unbroadcast(ops, ops.select(bChosen, g, ops.select(aChosen, 0, half)), b.shape)
    ];
}

// The larger of two values, as Math.max finds it: NaN if either is NaN, and +0 rather than -0.
// The result has the dtype the two promote to, so the larger of two bools is their "or".
defineOp({
    "name": "maximum",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([a, b]) => promote(a, b),
    "grad": (ops, [a, b], outputs, [g]) => chosenGradients(ops, a, b, g, ops.greater(a, b), ops.greater(b, a))
});

// The smaller of two values, as Math.min finds it: NaN if either is NaN, and -0 rather than +0.
// The smaller of two bools is their "and".
defineOp({
    "name": "minimum",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([a, b]) => promote(a, b),
    "grad": (ops, [a, b], outputs, [g]) => chosenGradients(ops, a, b, g, ops.greater(b, a), ops.greater(a, b))
});

// --- One input --------------------------------------------------------------------------------

// The dtype of the input, except that arithmetic on booleans counts them and gives int32.
const arithmeticOf = ([x]) => arithmetic(x, x);

defineOp({
    "name": "neg",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": arithmeticOf,
    "grad": (ops, inputs, outputs, [g]) => [ops.neg(g)]
});

defineOp({
    "name": "abs",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": arithmeticOf,
    // The sign of x; zero at x = 0.
    "grad": (ops, [x], outputs, [g]) => [
        ops.select(ops.greater(x, 0), g, ops.select(ops.greater(0, x), ops.neg(g), 0))
    ]
});

defineOp({
    "name": "relu",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": arithmeticOf,
    // From the result, which is above 0 exactly where x is (for -0 and NaN too): then the backward
    // pass needs nothing from before the activation, and a layer's ops can become one (see
    // ops/rewrites.js).
    "grad": (ops, [x], [y], [g]) => [ops.select(ops.greater(y, 0), g, 0)]
});

defineOp({
    "name": "sqrt",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": ([x]) => real(x),
    "grad": (ops, inputs, [y], [g]) => [ops.div(g, ops.mul(y, 2))]
});

defineOp({
    "name": "exp",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": ([x]) => real(x),
    "grad": (ops, inputs, [y], [g]) => [ops.mul(g, y)]
});

defineOp({
    "name": "log",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": ([x]) => real(x),
    "grad": (ops, [x], outputs, [g]) => [ops.div(g, x)]
});

defineOp({
    "name": "tanh",
    "inputs": ["x"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": ([x]) => real(x),
    // From the result: 1 - y^2, as (1 - y)(1 + y), which loses no digits where y is near 1 or -1
    // and rounds no square to a narrow dtype.
    "grad": (ops, inputs, [y], [g]) => [ops.mul(g, ops.mul(ops.sub(1, y), ops.add(1, y)))]
});

// Converts to another dtype. The gradient passes straight through. For a cast to a narrow
// float this is the "straight-through estimator": the rounding is treated as if it were not
// there, which is what makes training through quantization possible.
defineOp({
    "name": "cast",
    "inputs": ["x"],
    "attrs": { "dtype": { "type": "dtype" } },
    "args": ["dtype"],
    "elementwise": true,
    "shape": inputShape,
    "dtype": (inputs, attrs) => attrs.dtype,
    "grad": (ops, inputs, outputs, [g]) => [g]
});

// Passes the value through and blocks the gradient.
defineOp({
    "name": "stopGradient",
    "inputs": ["x"],
    "passthrough": true,
    "shape": inputShape,
    "dtype": ([x]) => x,
    "grad": () => [null]
});

// --- Three inputs -----------------------------------------------------------------------------

// Takes elements from `a` where the condition is true, and from `b` elsewhere.
defineOp({
    "name": "select",
    "inputs": ["condition", "a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": ([condition, a, b]) => broadcastShapes(condition, broadcastShapes(a, b)),
    "dtype": ([condition, a, b]) => {
        if (condition !== "bool") {
            throw new TypeError(`The condition of "select" must be bool, but it is ${condition}.`);
        }
        return a === b ? a : arithmetic(a, b);
    },
    "grad": (ops, [condition, a, b], outputs, [g]) => [
        null,
        unbroadcast(ops, ops.select(condition, g, 0), a.shape),
        unbroadcast(ops, ops.select(condition, 0, g), b.shape)
    ]
});
