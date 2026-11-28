// Ops that combine the elements along some axes into one.

import { normalizeAxes } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, expandReduced, keepReduced, real, reducedCount } from "./rules.js";

const attrs = {
    // null: all axes.
    "axes": { "type": "ints", "default": null },
    // true: reduced axes stay, with size 1.
    "keepDims": { "type": "bool", "default": false }
};

export function reducedShape([x], { axes, keepDims }) {
    const reduced = new Set(normalizeAxes(axes, x.length));
    const result = [];
    x.forEach((dimension, axis) => {
        if (!reduced.has(axis)) {
            result.push(dimension);
        } else if (keepDims) {
            result.push(1);
        }
    });
    return result;
}

defineOp({
    "name": "reduceSum",
    "inputs": ["x"],
    attrs,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": ([x]) => arithmetic(x, x),
    "grad": (ops, [x], outputs, [g], nodeAttrs) => [expandReduced(ops, g, x, nodeAttrs)]
});

defineOp({
    "name": "reduceMean",
    "inputs": ["x"],
    attrs,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": ([x]) => real(x),
    "grad": (ops, [x], outputs, [g], nodeAttrs) => [
        ops.div(expandReduced(ops, g, x, nodeAttrs), reducedCount(ops, x, nodeAttrs.axes, g.dtype))
    ]
});

// The largest element, as Math.max finds it: NaN if there is one, and +0 rather than -0. The
// largest of nothing (an axis of size 0) is the smallest value: -Infinity, or an integer
// dtype's smallest number, or false. The result keeps the dtype: the largest of bools is "or".
defineOp({
    "name": "reduceMax",
    "inputs": ["x"],
    attrs,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": ([x]) => x,
    // The gradient goes to the elements that are the largest; elements that tie share it. The
    // result and its gradient are broadcast over x by the element-wise ops, not copied to its
    // shape first: under max pooling, x is all of a layer's images.
    "grad": (ops, [x], [y], [g], nodeAttrs) => {
        const keep = (value) => keepReduced(ops, value, x, nodeAttrs);
        const largest = ops.sub(1, ops.cast(ops.greater(keep(y), x), g.dtype));
        const ties = ops.reduceSum(largest, nodeAttrs.axes, true);
        return [ops.div(ops.mul(keep(g), largest), ties)];
    }
});
