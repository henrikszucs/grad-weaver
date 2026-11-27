// Linear algebra ops.

import { BATCH } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic } from "./rules.js";

// Matrix product of [rows, inner] and [inner, columns]. `rows` may be the batch dimension.
defineOp({
    "name": "matmul",
    "inputs": ["a", "b"],
    "shape": ([a, b]) => {
        if (a.length !== 2 || b.length !== 2) {
            throw new RangeError(`"matmul" takes two matrices, but got shapes ${formatShape(a)} and ${formatShape(b)}.`);
        }
        if (a[1] === BATCH || b[0] === BATCH || b[1] === BATCH) {
            throw new RangeError(`"matmul" only allows the batch dimension as the rows of the first matrix, but got ${formatShape(a)} and ${formatShape(b)}.`);
        }
        if (a[1] !== b[0]) {
            throw new RangeError(`"matmul" shapes ${formatShape(a)} and ${formatShape(b)} do not match: ${a[1]} columns against ${b[0]} rows.`);
        }
        return [a[0], b[1]];
    },
    "dtype": ([a, b]) => arithmetic(a, b)
});
