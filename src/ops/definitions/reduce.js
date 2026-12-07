// Ops that combine the elements along some axes into one, and argMax, the index of the largest
// along one axis. The other reductions are composite (composite/reduce.js).

import { normalizeAxes, normalizeAxis } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, expandReduced, real, reducedCount } from "./rules.js";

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
    "attrs": { "axis": { "type": "int", "default": -1 }, "keepDims": { "type": "bool", "default": false } },
    "args": ["axis", "keepDims"],
    "shape": ([x], { axis, keepDims }) => reducedShape([x], { "axes": [normalizeAxis(axis, x.length)], keepDims }),
    "dtype": () => "int32",
    "grad": () => [null]
});
