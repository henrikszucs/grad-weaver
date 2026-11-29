// Composite ops (see index.js) that turn scores into probabilities: softmax and logSoftmax
// along an axis, and sigmoid. Each is written so that exp() cannot overflow.

import { normalizeAxis } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { real } from "../rules.js";

const axisAttrs = { "axis": { "type": "int", "default": -1 } };

function alongAxis([x], { axis }) {
    normalizeAxis(axis, x.length);
    return x;
}

// The largest value along the axis, which softmax subtracts first: that changes nothing in the
// result but keeps exp() from overflowing, and needs no gradient.
const centred = (ops, x, axis) => ops.sub(x, ops.stopGradient(ops.reduceMax(x, [axis], true)));

// Probabilities along an axis: exp(x) divided by the sum of exp(x).
defineOp({
    "name": "softmax",
    "inputs": ["x"],
    "attrs": axisAttrs,
    "args": ["axis"],
    "shape": alongAxis,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x], { axis }) => {
        const exps = ops.exp(centred(ops, x, axis));
        return ops.div(exps, ops.reduceSum(exps, [axis], true));
    },
    // y (g - sum(g y)), from the output alone.
    "grad": (ops, [x], [y], [g], { axis }) => [ops.mul(y, ops.sub(g, ops.reduceSum(ops.mul(g, y), [axis], true)))]
});

// The log of softmax, calculated without taking the log of 0.
defineOp({
    "name": "logSoftmax",
    "inputs": ["x"],
    "attrs": axisAttrs,
    "args": ["axis"],
    "shape": alongAxis,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x], { axis }) => {
        const shifted = centred(ops, x, axis);
        return ops.sub(shifted, ops.log(ops.reduceSum(ops.exp(shifted), [axis], true)));
    },
    // g - softmax(x) sum(g), where softmax(x) = exp(y).
    "grad": (ops, [x], [y], [g], { axis }) => [ops.sub(g, ops.mul(ops.exp(y), ops.reduceSum(g, [axis], true)))]
});

// 1 / (1 + exp(-x)), written with exp(-|x|), which is at most 1: neither branch can overflow, so
// neither gives the gradient an Infinity or a NaN.
defineOp({
    "name": "sigmoid",
    "inputs": ["x"],
    "elementwise": true,
    "shape": ([x]) => x,
    "dtype": ([x]) => real(x),
    "decompose": (ops, [x]) => {
        const small = ops.exp(ops.neg(ops.abs(x)));
        const sum = ops.add(small, 1);
        const result = ops.select(ops.greater(x, 0), ops.div(1, sum), ops.div(small, sum));
        // Next to a packed float the 1s are float32 (see the op builder), and so is the result,
        // which is then rounded to the op's dtype once.
        const dtype = real(x.dtype);
        return result.dtype === dtype ? result : ops.cast(result, dtype);
    },
    // y (1 - y)
    "grad": (ops, [x], [y], [g]) => [ops.mul(g, ops.mul(y, ops.sub(1, y)))]
});
