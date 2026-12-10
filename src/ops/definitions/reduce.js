// Ops that combine the elements along some axes into one, and argMax, the index of the largest
// along one axis. The other reductions are composite (composite/reduce.js).

import { normalizeAxes, normalizeAxis } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmeticOf, expandReduced, realOf, reducedCount } from "./rules.js";

// The attributes of a reduction: these, those of composite/reduce.js, variance and reduceMaxGrad.
export const REDUCTION_ATTRS = {
    // null: all axes.
    "axes": { "type": "ints", "default": null },
    // true: reduced axes stay, with size 1.
    "keepDims": { "type": "bool", "default": false }
};

// The attributes of argMax and argMin: one axis, the last by default.
export const ARGMAX_ATTRS = { "axis": { "type": "int", "default": -1 }, "keepDims": { "type": "bool", "default": false } };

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
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": arithmeticOf,
    "grad": (ops, [x], outputs, [g], nodeAttrs) => [expandReduced(ops, g, x, nodeAttrs)]
});

defineOp({
    "name": "reduceMean",
    "inputs": ["x"],
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": realOf,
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
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": ([x]) => x,
    // The gradient goes to the elements that are the largest; elements that tie share it
    // (reduceMaxGrad, a composite op that a kernel computes in one pass over x: under max pooling,
    // x is all of a layer's images).
    "grad": (ops, [x], [y], [g], nodeAttrs) => [ops.reduceMaxGrad(x, y, g, nodeAttrs.axes, nodeAttrs.keepDims)]
});

/**
 * The index of the largest element along `axis` (default the last), as int32: the first of those
 * that tie, as numbers (so -0 and +0 tie), and the first NaN if there is one, which reduceMax
 * finds the largest too. Of an axis of size 0, 0. No gradient flows through an index.
 */
defineOp({
    "name": "argMax",
    "inputs": ["x"],
    "attrs": ARGMAX_ATTRS,
    "args": ["axis", "keepDims"],
    "shape": ([x], { axis, keepDims }) => reducedShape([x], { "axes": [normalizeAxis(axis, x.length)], keepDims }),
    "dtype": () => "int32",
    "grad": () => [null]
});
