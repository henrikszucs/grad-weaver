// Running sums along an axis (cumulativeSum), a scan: each element of the result adds up the
// elements of its row of x up to it.

import { normalizeAxis } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic } from "./rules.js";

/**
 * Element j of a row along `axis` is the sum of the row's elements up to j, added as reduceSum
 * adds them: in doubles, in order, and rounded once when stored; 32-bit integers wrap, and bools
 * count as int32. `exclusive` leaves out element j itself, so the first is 0; `reverse` adds from
 * the end of the row. Its gradient is the running sum of the gradient, taken the other way.
 */
defineOp({
    "name": "cumulativeSum",
    "inputs": ["x"],
    "attrs": {
        "axis": { "type": "int" },
        "exclusive": { "type": "bool", "default": false },
        "reverse": { "type": "bool", "default": false }
    },
    "args": ["axis", "exclusive", "reverse"],
    "shape": ([x], { axis }) => {
        normalizeAxis(axis, x.length);
        return [...x];
    },
    "dtype": ([x]) => arithmetic(x, x),
    "grad": (ops, inputs, outputs, [g], { axis, exclusive, reverse }) => [ops.cumulativeSum(g, axis, exclusive, !reverse)]
});
