// Picking slices along one axis by integer indices (indexSelect), and slices added up into place
// along it (indexAdd), or their largest kept (indexMax). indexSelect and indexAdd are each the
// other's gradient, so gradients of any order stay among the two, as with gather and scatterAdd
// (gather.js), which pick rows of a table without the batch dimension. These work on any axis of
// a value but the batch, with one list of indices for every sample: flip, roll and pad are made of
// them (composite/arrange.js, composite/pad.js).
//
// An index that names no slice (negative, or not below the axis's size) picks zeros and adds
// nothing, as with gather: a GPU cannot report it.

import { hasBatch } from "../../core/graph/batch.js";
import { formatShape, normalizeAxis } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, ownAxis, requireIndices } from "./rules.js";

// The list of indices, 1-D of a known length; returns its length.
function requireIndexList(shape, op) {
    if (shape.length !== 1 || hasBatch(shape)) {
        throw new RangeError(`${op} needs a 1-D list of indices of a known length, but got ${formatShape(shape)}.`);
    }
    return shape[0];
}

// The shape of slices of values put into `size` places along `axis` (indexAdd, indexMax).
function placedShape(values, indices, axis, size, op) {
    const along = ownAxis(values, axis, op, "pick along");
    const count = requireIndexList(indices, op);
    if (values[along] !== count) {
        throw new RangeError(`${op} needs a slice of values per index: ${count} along axis ${axis}, but ${formatShape(values)} has ${values[along]}.`);
    }
    if (size < 0) {
        throw new RangeError(`${op} needs a size of at least 0, not ${size}.`);
    }
    const result = [...values];
    result[along] = size;
    return result;
}

/**
 * x with the slices along `axis` that the indices name, in their order: slice i of the result
 * is slice indices[i] of x, or zeros. The result has as many slices as there are indices.
 */
defineOp({
    "name": "indexSelect",
    "inputs": ["x", "indices"],
    "attrs": { "axis": { "type": "int" } },
    "args": ["axis"],
    "shape": ([x, indices], { axis }) => {
        const along = ownAxis(x, axis, "indexSelect", "pick along");
        const result = [...x];
        result[along] = requireIndexList(indices, "indexSelect");
        return result;
    },
    "dtype": ([x, indices]) => {
        requireIndices(indices, "indexSelect");
        return x;
    },
    // Each slice gets the sum of the gradients of the places it was picked for.
    "grad": (ops, [x, indices], outputs, [g], { axis }) => [ops.indexAdd(g, indices, axis, x.shape[normalizeAxis(axis, x.shape.length)]), null]
});

/**
 * A value of `size` slices along `axis`, each the sum of the slices of `values` whose index names
 * it, added in the order of the indices; values has a slice per index there. The result's dtype is
 * that of a sum (bools are counted as int32).
 */
defineOp({
    "name": "indexAdd",
    "inputs": ["values", "indices"],
    "attrs": { "axis": { "type": "int" }, "size": { "type": "int" } },
    "args": ["axis", "size"],
    "shape": ([values, indices], { axis, size }) => placedShape(values, indices, axis, size, "indexAdd"),
    "dtype": ([values, indices]) => {
        requireIndices(indices, "indexAdd");
        return arithmetic(values, values);
    },
    "grad": (ops, [values, indices], outputs, [g], { axis }) => [ops.indexSelect(g, indices, axis), null]
});

/**
 * A value of `size` slices along `axis`, each element the largest of those of the slices of
 * `values` whose index names it: NaN where one of them is, +0 over -0, as reduceMax finds them. A
 * slice that no index names holds the dtype's smallest value (-Infinity, an integer's smallest,
 * false), as reduceMax of nothing does; an index that names no slice adds nothing. PyTorch's
 * index_reduce_(axis, indices, values, "amax", include_self=False) on a tensor of the smallest
 * value. The result keeps the values' dtype. Its gradient goes to the values that are their
 * slice's largest, those that tie sharing it (indexMaxGrad, composite/index-max-grad.js).
 */
defineOp({
    "name": "indexMax",
    "inputs": ["values", "indices"],
    "attrs": { "axis": { "type": "int" }, "size": { "type": "int" } },
    "args": ["axis", "size"],
    "shape": ([values, indices], { axis, size }) => placedShape(values, indices, axis, size, "indexMax"),
    "dtype": ([values, indices]) => {
        requireIndices(indices, "indexMax");
        return values;
    },
    "grad": (ops, [values, indices], [y], [g], { axis }) => [ops.indexMaxGrad(values, indices, y, g, axis), null]
});

/**
 * A constant list of indices for a decomposition to pick with: int16 where its values fit, which
 * every backend holds on its device ("webgl" holds no int32), else int32.
 */
export function indexConstant(ops, values) {
    const narrow = values.every((value) => value >= -32768 && value <= 32767);
    return ops.constant(values, [values.length], narrow ? "int16" : "int32");
}
