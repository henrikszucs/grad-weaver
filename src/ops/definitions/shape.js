// Ops that rearrange or measure a tensor without calculating on its values.

import { promote, sameDType } from "../../core/dtype/index.js";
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

// Joins tensors along an axis. They must agree on their dtype and on every other dimension.
// The batch dimension cannot be joined: shape rules cannot add batch sizes.
defineOp({
    "name": "concat",
    "inputs": ["values"],
    "variadic": true,
    "attrs": { "axis": { "type": "int" } },
    "args": ["axis"],
    "shape": (shapes, { axis }) => {
        const [first] = shapes;
        const along = normalizeAxis(axis, first.length);
        let total = 0;
        for (const shape of shapes) {
            const fits = shape.length === first.length && shape.every((dimension, index) => index === along || dimension === first[index]);
            if (!fits) {
                throw new RangeError(`concat needs shapes that agree except along axis ${axis}, but got ${shapes.map(formatShape).join(", ")}.`);
            }
            if (shape[along] === BATCH) {
                throw new RangeError(`concat cannot join along the batch dimension (axis ${axis} of ${formatShape(shape)}).`);
            }
            total += shape[along];
        }
        const result = [...first];
        result[along] = total;
        return result;
    },
    "dtype": (dtypes) => {
        if (!dtypes.every((dtype) => sameDType(dtype, dtypes[0]))) {
            throw new TypeError(`concat needs values of one dtype, but got ${dtypes.join(", ")}. Cast them to one first.`);
        }
        return dtypes.reduce((a, b) => promote(a, b));
    },
    // Each input gets its part of the gradient.
    "grad": (ops, inputs, outputs, [g], { axis }) => {
        const along = normalizeAxis(axis, g.shape.length);
        let start = 0;
        return inputs.map((input) => {
            const size = input.shape[along];
            start += size;
            return ops.slice(g, axis, start - size, size);
        });
    }
});

// `size` elements of an axis, from `start` on. Not along the batch dimension.
defineOp({
    "name": "slice",
    "inputs": ["x"],
    "attrs": { "axis": { "type": "int" }, "start": { "type": "int" }, "size": { "type": "int" } },
    "args": ["axis", "start", "size"],
    "shape": ([x], { axis, start, size }) => {
        const along = normalizeAxis(axis, x.length);
        if (x[along] === BATCH) {
            throw new RangeError(`slice cannot cut the batch dimension (axis ${axis} of ${formatShape(x)}).`);
        }
        if (start < 0 || size < 0 || start + size > x[along]) {
            throw new RangeError(`slice: ${size} element(s) from ${start} do not fit in axis ${axis} of ${formatShape(x)}, which has ${x[along]}.`);
        }
        const result = [...x];
        result[along] = size;
        return result;
    },
    "dtype": ([x]) => x,
    // The gradient goes back where the part came from; the rest of x gets zeros.
    "grad": (ops, [x], outputs, [g], { axis, start, size }) => {
        const along = normalizeAxis(axis, x.shape.length);
        const zeros = (count) => {
            const shape = [...x.shape];
            shape[along] = count;
            return ops.broadcastTo(ops.constant(0, [], g.dtype), shape);
        };
        const after = x.shape[along] - start - size;
        const parts = [...(start > 0 ? [zeros(start)] : []), g, ...(after > 0 ? [zeros(after)] : [])];
        return [parts.length === 1 ? g : ops.concat(parts, axis)];
    }
});
