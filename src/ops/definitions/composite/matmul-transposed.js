// matmulTransposed: a matrix product of transposes of its inputs (each with any axes, or none),
// which a kernel reads as they are, without the copies that transpose makes. The gradients of a
// Dense layer (x^T * g, g * W^T) and attention's heads are made of such products. A rewrite rule
// (ops/rewrites.js) puts it where a backend has a kernel for it; models are not written with it.

import { defineOp, getOp } from "../../registry.js";

// The shape of an input after its transpose, by the transpose's own rule.
function transposed(shape, axes) {
    return axes === null ? shape : getOp("transpose").shape([shape], { axes });
}

defineOp({
    "name": "matmulTransposed",
    "inputs": ["a", "b"],
    "attrs": { "axesA": { "type": "ints", "default": null }, "axesB": { "type": "ints", "default": null } },
    "args": ["axesA", "axesB"],
    "shape": ([a, b], { axesA, axesB }) => getOp("matmul").shape([transposed(a, axesA), transposed(b, axesB)], {}),
    "dtype": ([a, b]) => getOp("matmul").dtype([a, b], {}),
    "decompose": (ops, [a, b], { axesA, axesB }) => ops.matmul(axesA === null ? a : ops.transpose(a, axesA), axesB === null ? b : ops.transpose(b, axesB))
});
