// Ops made of argSort (../sort.js) and takeAlong (../along.js): sort, the values in argSort's
// order (PyTorch's sort with stable=True); argTopK, the positions of the k largest or smallest
// elements along an axis, in that order, the first k of argSort's (topk with sorted=True, ties by
// position); and topK, their values. The values' gradient is takeAlong's, addAlong: each element
// gets the gradient of the place it went to. A model that takes a top k's values and positions
// both has two equal argTopK nodes, which the program merges, as it merges all equal work.

import { formatShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { ownAxis } from "../rules.js";
import { SORT_ATTRS, TOP_K_ATTRS } from "../sort.js";

/** x's elements along `axis` in order, from the smallest, or from the largest if `descending`. */
defineOp({
    "name": "sort",
    "inputs": ["x"],
    "attrs": SORT_ATTRS,
    "args": ["axis", "descending"],
    "shape": ([x], { axis }) => {
        ownAxis(x, axis, "sort", "sort along");
        return [...x];
    },
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { axis, descending }) => ops.takeAlong(x, ops.argSort(x, axis, descending), axis)
});

// The shape of a top k: x's, with k along the axis, which k must not pass.
function topShape([x], { k, axis }, op) {
    const along = ownAxis(x, axis, op, "pick the best along");
    if (!Number.isInteger(k) || k < 0 || k > x[along]) {
        throw new RangeError(`${op} needs a k from 0 to ${x[along]}, the size of axis ${axis} of ${formatShape(x)}, not ${k}.`);
    }
    const result = [...x];
    result[along] = k;
    return result;
}

/**
 * The positions of the k largest elements along `axis` (or the k smallest, with `largest`
 * false), the best first, as int32: of elements that tie, the earlier.
 */
defineOp({
    "name": "argTopK",
    "inputs": ["x"],
    "attrs": TOP_K_ATTRS,
    "args": ["k", "axis", "largest"],
    "shape": (shapes, attrs) => topShape(shapes, attrs, "argTopK"),
    "dtype": () => "int32",
    "decompose": (ops, [x], { k, axis, largest }) => ops.slice(ops.argSort(x, axis, largest), axis, 0, k),
    // A kernel of its own (the CPU's heap, backend/js/kernels/top.js) takes a value of any dtype.
    "kernelInputs": () => true,
    "grad": () => [null]
});

/** The k largest elements along `axis` (or the k smallest), the best first: argTopK's values. */
defineOp({
    "name": "topK",
    "inputs": ["x"],
    "attrs": TOP_K_ATTRS,
    "args": ["k", "axis", "largest"],
    "shape": (shapes, attrs) => topShape(shapes, attrs, "topK"),
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { k, axis, largest }) => ops.takeAlong(x, ops.argTopK(x, k, axis, largest), axis)
});
