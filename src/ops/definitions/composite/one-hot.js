// oneHot: class numbers as vectors, 1 at the class and 0 elsewhere. Composite: each index compared
// (equal) with the class numbers 0 to depth - 1, then cast. An index that names no class, negative
// or not below `depth`, gives a vector of zeros, as in TensorFlow (PyTorch's refuses it).

import { getDType } from "../../../core/dtype/index.js";
import { defineOp } from "../../registry.js";
import { indexConstant } from "../pick.js";

/**
 * [...indices, depth] in `dtype` (default "float32"): for each index, true (1) at its class
 * and false (0) elsewhere.
 */
defineOp({
    "name": "oneHot",
    "inputs": ["indices"],
    "attrs": { "depth": { "type": "int" }, "dtype": { "type": "dtype", "default": "float32" } },
    "args": ["depth", "dtype"],
    "shape": ([indices], { depth }) => {
        if (depth < 0) {
            throw new RangeError(`oneHot needs a depth of at least 0, not ${depth}.`);
        }
        return [...indices, depth];
    },
    "dtype": ([indices], { dtype }) => {
        if (getDType(indices).kind !== "int") {
            throw new TypeError(`oneHot needs integer indices, not ${indices}.`);
        }
        return dtype;
    },
    "decompose": (ops, [indices], { depth, dtype }) => {
        const classes = indexConstant(ops, Array.from({ "length": depth }, (_, index) => index));
        const matches = ops.equal(ops.reshape(indices, [...indices.shape, 1]), classes);
        return dtype === "bool" ? matches : ops.cast(matches, dtype);
    },
    "grad": () => [null]
});
