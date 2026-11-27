// Ops that rearrange or measure a tensor without calculating on its values.

import { BATCH } from "../../core/graph/batch.js";
import { broadcastShapes, formatShape, normalizeAxis, sameShape, sizeOf } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { unbroadcast } from "./rules.js";

const withoutBatch = (shape) => shape.filter((dimension) => dimension !== BATCH);
const batchCount = (shape) => shape.length - withoutBatch(shape).length;

// Same elements in the same order, with new dimensions. The batch dimension cannot be merged
// with others (shape rules cannot calculate with it), so it stays a dimension of its own, and
// each sample keeps its elements: the dimensions in front of the batch may be regrouped among
// themselves, and so may those behind it. [batch, 2, 3] can become [batch, 6] or
// [1, batch, 3, 2], but not [2, batch, 3].
defineOp({
    "name": "reshape",
    "inputs": ["x"],
    "attrs": { "shape": { "type": "shape" } },
    "args": ["shape"],
    "passthrough": true,
    "shape": ([x], { shape }) => {
        if (batchCount(x) !== batchCount(shape) || batchCount(x) > 1) {
            throw new RangeError(`Cannot reshape ${formatShape(x)} to ${formatShape(shape)}: the batch dimension must stay a dimension of its own.`);
        }
        if (sizeOf(withoutBatch(x)) !== sizeOf(withoutBatch(shape))) {
            throw new RangeError(`Cannot reshape ${formatShape(x)} to ${formatShape(shape)}: the number of elements differs.`);
        }
        if (batchCount(x) === 1 && sizeOf(x.slice(0, x.indexOf(BATCH))) !== sizeOf(shape.slice(0, shape.indexOf(BATCH)))) {
            throw new RangeError(`Cannot reshape ${formatShape(x)} to ${formatShape(shape)}: the batch dimension must stay between the same elements (the dimensions in front of it must keep their number of elements, and so must those behind it).`);
        }
        return shape;
    },
    "dtype": ([x]) => x,
    "grad": (ops, [x], outputs, [g]) => [ops.reshape(g, [...x.shape])]
});

// Reorders the dimensions. Without `axes`, reverses them.
defineOp({
    "name": "transpose",
    "inputs": ["x"],
    "attrs": { "axes": { "type": "ints", "default": null } },
    "args": ["axes"],
    "shape": ([x], { axes }) => transposeAxes(axes, x.length).map((axis) => x[axis]),
    "dtype": ([x]) => x,
    // Undone by the inverse reordering.
    "grad": (ops, [x], outputs, [g], { axes }) => {
        const forward = transposeAxes(axes, x.shape.length);
        const inverse = new Array(forward.length);
        forward.forEach((axis, position) => {
            inverse[axis] = position;
        });
        return [ops.transpose(g, inverse)];
    }
});

export function transposeAxes(axes, rank) {
    if (axes === null) {
        return Array.from({ "length": rank }, (_, index) => rank - 1 - index);
    }
    const normalized = axes.map((axis) => normalizeAxis(axis, rank));
    if (normalized.length !== rank || new Set(normalized).size !== rank) {
        throw new RangeError(`Transpose axes [${axes.join(", ")}] must list each of the ${rank} dimensions once.`);
    }
    return normalized;
}

// Repeats the tensor along dimensions of size 1 (and new leading dimensions) to reach `shape`.
defineOp({
    "name": "broadcastTo",
    "inputs": ["x"],
    "attrs": { "shape": { "type": "shape" } },
    "args": ["shape"],
    "shape": ([x], { shape }) => {
        if (x.length > shape.length || !sameShape(broadcastShapes(x, shape), shape)) {
            throw new RangeError(`Cannot broadcast ${formatShape(x)} to ${formatShape(shape)}.`);
        }
        return shape;
    },
    "dtype": ([x]) => x,
    "grad": (ops, [x], outputs, [g]) => [unbroadcast(ops, g, x.shape)]
});

// The size of one dimension as a scalar, known only when the graph runs.
// This is how a graph gets the batch size as a value.
defineOp({
    "name": "dim",
    "inputs": ["x"],
    "attrs": { "axis": { "type": "int" } },
    "args": ["axis"],
    "shape": ([x], { axis }) => {
        normalizeAxis(axis, x.length);
        return [];
    },
    "dtype": () => "int32",
    "grad": () => [null]
});
