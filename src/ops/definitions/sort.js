// argSort, the order of a value's elements along one axis: their positions from the smallest to
// the largest, or from the largest to the smallest, as int32 (PyTorch's argsort with stable=True).
// Its order is argMax's (reduce.js): NaN above every number, -0 and +0 equal, and elements that
// tie in the order of their positions, the earlier first, when descending too. So it is the same
// on every backend. sort, argTopK and topK are made of it (composite/sort.js).

import { defineOp } from "../registry.js";
import { ownAxis } from "./rules.js";

// The attributes of argSort and sort: the axis, the last by default, and the direction.
export const SORT_ATTRS = { "axis": { "type": "int", "default": -1 }, "descending": { "type": "bool", "default": false } };

// The attributes of argTopK and topK: how many, along which axis, the largest or the smallest.
export const TOP_K_ATTRS = { "k": { "type": "int" }, "axis": { "type": "int", "default": -1 }, "largest": { "type": "bool", "default": true } };

/**
 * For each row along `axis`, the positions of its elements in order: position j of the result
 * holds the position in x of the element that comes j-th. No gradient flows through a position.
 */
defineOp({
    "name": "argSort",
    "inputs": ["x"],
    "attrs": SORT_ATTRS,
    "args": ["axis", "descending"],
    "shape": ([x], { axis }) => {
        ownAxis(x, axis, "argSort", "sort along");
        return [...x];
    },
    "dtype": () => "int32",
    "grad": () => [null]
});
