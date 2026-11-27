// Ops that combine the elements along some axes into one.

import { normalizeAxes } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, expandReduced, real, reducedCount } from "./rules.js";

const attrs = {
    // null: all axes.
    "axes": { "type": "ints", "default": null },
    // true: reduced axes stay, with size 1.
    "keepDims": { "type": "bool", "default": false }
};

function reducedShape([x], { axes, keepDims }) {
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
