// Picking slices along one axis by integer indices (indexSelect), and slices added up into place
// along it (indexAdd). Each is the other's gradient, so gradients of any order stay among the
// two, as with gather and scatterAdd (gather.js), which pick rows of a table without the batch
// dimension. These work on any axis of a value but the batch, with one list of indices for every
// sample: flip, roll and pad are made of them (composite/arrange.js, composite/pad.js).
//
// An index that names no slice (negative, or not below the axis's size) picks zeros and adds
// nothing, as with gather: a GPU cannot report it.

import { getDType } from "../../core/dtype/index.js";
import { hasBatch, isBatch } from "../../core/graph/batch.js";
import { formatShape, normalizeAxis } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic } from "./rules.js";

// The list of indices, 1-D of a known length; returns its length.
function requireIndexList(shape, op) {
    if (shape.length !== 1 || hasBatch(shape)) {
        throw new RangeError(`${op} needs a 1-D list of indices of a known length, but got ${formatShape(shape)}.`);
    }
    return shape[0];
}

function requireIndexDType(dtype, op) {
    if (getDType(dtype).kind !== "int") {
        throw new TypeError(`${op} needs integer indices, not ${dtype}.`);
    }
}

// The axis, normalized, which must not be the batch dimension.
function requireAxis(shape, axis, op) {
    const along = normalizeAxis(axis, shape.length);
    if (isBatch(shape[along])) {
        throw new RangeError(`${op} cannot pick along the batch dimension (axis ${axis} of ${formatShape(shape)}).`);
    }
    return along;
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
        const along = requireAxis(x, axis, "indexSelect");
        const result = [...x];
        result[along] = requireIndexList(indices, "indexSelect");
        return result;
    },
    "dtype": ([x, indices]) => {
        requireIndexDType(indices, "indexSelect");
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
    "shape": ([values, indices], { axis, size }) => {
        const along = requireAxis(values, axis, "indexAdd");
        const count = requireIndexList(indices, "indexAdd");
        if (values[along] !== count) {
            throw new RangeError(`indexAdd needs a slice of values per index: ${count} along axis ${axis}, but ${formatShape(values)} has ${values[along]}.`);
        }
        if (size < 0) {
            throw new RangeError(`indexAdd needs a size of at least 0, not ${size}.`);
        }
        const result = [...values];
        result[along] = size;
        return result;
    },
    "dtype": ([values, indices]) => {
        requireIndexDType(indices, "indexAdd");
        return arithmetic(values, values);
    },
    "grad": (ops, [values, indices], outputs, [g], { axis }) => [ops.indexSelect(g, indices, axis), null]
});

/**
 * A constant list of indices for a decomposition to pick with: int16 where its values fit, which
 * every backend holds on its device ("webgl" holds no int32), else int32.
 */
export function indexConstant(ops, values) {
    const narrow = values.every((value) => value >= -32768 && value <= 32767);
    return ops.constant(values, [values.length], narrow ? "int16" : "int32");
}
