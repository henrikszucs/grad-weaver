// Picking along one axis by indices of the value's own shape (takeAlong: PyTorch's gather, NumPy's
// take_along_axis, ONNX's GatherElements), and values added up into place along it (addAlong:
// PyTorch's scatter_add_ into zeros, ONNX's ScatterElements with the reduction "add"). Each is the
// other's gradient, as with gather and scatterAdd (gather.js) and indexSelect and indexAdd
// (pick.js), whose one list of indices serves every slice: here every position has an index of
// its own.
//
// An index that names no position (negative, or not below the axis's size) picks zeros and adds
// nothing, as with every picking op: a GPU cannot report it.

import { formatShape, sameShape } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, ownAxis, requireIndices } from "./rules.js";

// Checks that the indices have the shape of `shape` (the shape of `what`) but along the axis
// `along`, where neither is the batch dimension; returns the indices' length along it.
function requireAlong(shape, indices, along, op, what) {
    const others = (each) => each.filter((_, axis) => axis !== along);
    if (indices.length !== shape.length || !sameShape(others(indices), others(shape))) {
        throw new RangeError(`${op} needs indices of the shape of ${what}, ${formatShape(shape)}, but along axis ${along}, not ${formatShape(indices)}.`);
    }
    return indices[ownAxis(indices, along, op, "pick along")];
}

/**
 * For each position of the indices, x's element at its index along `axis`: the indices have x's
 * shape but along the axis, and the result theirs. x[i, indices[i, j, k], k] in three dimensions
 * along axis 1, as PyTorch's gather takes it.
 */
defineOp({
    "name": "takeAlong",
    "inputs": ["x", "indices"],
    "attrs": { "axis": { "type": "int" } },
    "args": ["axis"],
    "shape": ([x, indices], { axis }) => {
        const along = ownAxis(x, axis, "takeAlong", "pick along");
        requireAlong(x, indices, along, "takeAlong", "x");
        return [...indices];
    },
    "dtype": ([x, indices]) => {
        requireIndices(indices, "takeAlong");
        return x;
    },
    // Each element gets the sum of the gradients of the positions that picked it.
    "grad": (ops, [x, indices], outputs, [g], { axis }) => {
        const along = ownAxis(x.shape, axis, "takeAlong", "pick along");
        return [ops.addAlong(g, indices, axis, x.shape[along]), null];
    }
});

/**
 * A value of `size` positions along `axis`, each the sum of the values whose index names it,
 * added in the order of the indices along the axis: values and indices have one shape, and the
 * result theirs but `size` along the axis. The result's dtype is that of a sum (bools are counted
 * as int32).
 */
defineOp({
    "name": "addAlong",
    "inputs": ["values", "indices"],
    "attrs": { "axis": { "type": "int" }, "size": { "type": "int" } },
    "args": ["axis", "size"],
    "shape": ([values, indices], { axis, size }) => {
        const along = ownAxis(values, axis, "addAlong", "add along");
        if (!sameShape(values, indices)) {
            throw new RangeError(`addAlong needs indices of the shape of the values, ${formatShape(values)}, not ${formatShape(indices)}.`);
        }
        if (!Number.isInteger(size) || size < 0) {
            throw new RangeError(`addAlong needs a size of at least 0, not ${size}.`);
        }
        const result = [...values];
        result[along] = size;
        return result;
    },
    "dtype": ([values, indices]) => {
        requireIndices(indices, "addAlong");
        return arithmetic(values, values);
    },
    "grad": (ops, [values, indices], outputs, [g], { axis }) => [ops.takeAlong(g, indices, axis), null]
});
