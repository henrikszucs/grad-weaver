// Linear algebra ops.

import { BATCH } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic } from "./rules.js";

// Matrix product of [rows, inner] and [inner, columns].
// The batch dimension may be the rows of the first matrix (a layer applied to a batch), or
// the inner dimension of both (which is what the gradient with respect to weights needs).
defineOp({
    "name": "matmul",
    "inputs": ["a", "b"],
    "shape": ([a, b]) => {
        if (a.length !== 2 || b.length !== 2) {
            throw new RangeError(`"matmul" takes two matrices, but got shapes ${formatShape(a)} and ${formatShape(b)}.`);
        }
        if (a[1] !== b[0]) {
            throw new RangeError(`"matmul" shapes ${formatShape(a)} and ${formatShape(b)} do not match: ${String(a[1] === BATCH ? "batch" : a[1])} columns against ${String(b[0] === BATCH ? "batch" : b[0])} rows.`);
        }
        if (b[1] === BATCH) {
            throw new RangeError(`"matmul" does not allow the batch dimension as the columns of the second matrix, but got ${formatShape(a)} and ${formatShape(b)}.`);
        }
        return [a[0], b[1]];
    },
    "dtype": ([a, b]) => arithmetic(a, b),
    // d/da = g * b^T and d/db = a^T * g. If the batch is the inner dimension, b^T would have
    // it as its columns, which the shape rule does not allow; (b * g^T)^T is the same matrix.
    "grad": (ops, [a, b], outputs, [g]) => [
        b.shape[0] === BATCH ? ops.transpose(ops.matmul(b, ops.transpose(g))) : ops.matmul(g, ops.transpose(b)),
        ops.matmul(ops.transpose(a), g)
    ]
});
