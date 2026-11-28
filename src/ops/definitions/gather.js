// Rows of a tensor picked by integer indices (gather), and rows added up into a tensor
// (scatterAdd). Each is the other's gradient, so gradients of any order stay among the two.
//
// An index that names no row (negative, or not below the number of rows) picks a row of zeros,
// and adds nothing. A GPU cannot report a bad index, so every backend treats it this way.

import { getDType } from "../../core/dtype/index.js";
import { BATCH } from "../../core/graph/batch.js";
import { formatShape, sameShape } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic } from "./rules.js";

function requireIndices(dtype, op) {
    if (getDType(dtype).kind !== "int") {
        throw new TypeError(`${op} needs integer indices, not ${dtype}.`);
    }
}

/**
 * For each index, the row of x it names: x is [rows, ...row] and the result
 * [...indices, ...row]. x has no batch dimension (it is a table, such as the vectors of an
 * Embedding); the indices may have one.
 */
defineOp({
    "name": "gather",
    "inputs": ["x", "indices"],
    "shape": ([x, indices]) => {
        if (x.length === 0) {
            throw new RangeError("gather takes rows of a tensor, but got a scalar.");
        }
        if (x.includes(BATCH)) {
            throw new RangeError(`gather takes rows of a tensor without the batch dimension, but got ${formatShape(x)}.`);
        }
        return [...indices, ...x.slice(1)];
    },
    "dtype": ([x, indices]) => {
        requireIndices(indices, "gather");
        return x;
    },
    // Each row gets the sum of the gradients of the places it was picked for.
    "grad": (ops, [x, indices], outputs, [g]) => [ops.scatterAdd(indices, g, x.shape[0]), null]
});

/**
 * A tensor of `rows` rows, each the sum of the rows of `values` whose index names it: values is
 * [...indices, ...row] and the result [rows, ...row]. Sums are added in the order of the
 * indices. The result's dtype is that of a sum (bools are counted as int32).
 */
defineOp({
    "name": "scatterAdd",
    "inputs": ["indices", "values"],
    "attrs": { "rows": { "type": "int" } },
    "args": ["rows"],
    "shape": ([indices, values], { rows }) => {
        if (rows < 0) {
            throw new RangeError(`scatterAdd needs at least 0 rows, not ${rows}.`);
        }
        if (values.length < indices.length || !sameShape(values.slice(0, indices.length), indices)) {
            throw new RangeError(`scatterAdd needs values whose shape begins with the shape of the indices, ${formatShape(indices)}, but got ${formatShape(values)}.`);
        }
        const row = values.slice(indices.length);
        if (row.includes(BATCH)) {
            throw new RangeError(`scatterAdd: the rows of ${formatShape(values)} have the batch dimension, which a result without it cannot hold.`);
        }
        return [rows, ...row];
    },
    "dtype": ([indices, values]) => {
        requireIndices(indices, "scatterAdd");
        return arithmetic(values, values);
    },
    "grad": (ops, [indices, values], outputs, [g]) => [null, ops.gather(g, indices)]
});
