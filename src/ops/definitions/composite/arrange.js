// Composite ops that rearrange a value's elements without calculating: flip and roll pick slices
// along an axis (indexSelect, ../pick.js); tile and repeat copy the value with a broadcastTo
// between two reshapes; stack joins values along a new axis. Each copies elements exactly, of
// any dtype, and none works along the batch dimension.

import { promote, sameDType } from "../../../core/dtype/index.js";
import { isBatch } from "../../../core/graph/batch.js";
import { formatShape, normalizeAxis, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { indexConstant } from "../pick.js";

// An axis of a shape, normalized, which must not be the batch dimension.
function ownAxis(shape, axis, op) {
    const along = normalizeAxis(axis, shape.length);
    if (isBatch(shape[along])) {
        throw new RangeError(`${op} cannot work along the batch dimension (axis ${axis} of ${formatShape(shape)}).`);
    }
    return along;
}

// x as it is, as a value of its own: a reshape to its own shape, which shares its memory.
const unchanged = (ops, x) => ops.reshape(x, [...x.shape]);

// x with its slices along an axis picked by a list of indices.
const picked = (ops, x, indices, axis) => ops.indexSelect(x, indexConstant(ops, indices), axis);

// Each axis of `axes` once.
function flipAxes(shape, axes) {
    const normalized = axes.map((axis) => ownAxis(shape, axis, "flip"));
    if (new Set(normalized).size !== normalized.length) {
        throw new RangeError(`flip needs each axis once, but got [${axes.join(", ")}].`);
    }
    return normalized;
}

// The order of the elements reversed along each axis of `axes`.
defineOp({
    "name": "flip",
    "inputs": ["x"],
    "attrs": { "axes": { "type": "ints" } },
    "args": ["axes"],
    "shape": ([x], { axes }) => {
        flipAxes(x, axes);
        return x;
    },
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { axes }) => {
        const flipped = flipAxes(x.shape, axes).filter((axis) => x.shape[axis] > 1).reduce((value, axis) => {
            const size = x.shape[axis];
            return picked(ops, value, Array.from({ "length": size }, (_, index) => size - 1 - index), axis);
        }, x);
        return flipped === x ? unchanged(ops, x) : flipped;
    },
    "grad": (ops, inputs, outputs, [g], { axes }) => [ops.flip(g, axes)]
});

// The elements moved `shift` places along an axis, those that pass the end coming back at the
// start: element i of the result is element i - shift of x, modulo the axis's size.
defineOp({
    "name": "roll",
    "inputs": ["x"],
    "attrs": { "shift": { "type": "int" }, "axis": { "type": "int" } },
    "args": ["shift", "axis"],
    "shape": ([x], { axis }) => {
        ownAxis(x, axis, "roll");
        return x;
    },
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { shift, axis }) => {
        const along = ownAxis(x.shape, axis, "roll");
        const size = x.shape[along];
        const moved = size === 0 ? 0 : ((shift % size) + size) % size;
        return moved === 0 ? unchanged(ops, x) : picked(ops, x, Array.from({ "length": size }, (_, index) => (index - moved + size) % size), along);
    },
    "grad": (ops, inputs, outputs, [g], { shift, axis }) => [ops.roll(g, -shift, axis)]
});

/**
 * x copied `count` times along an axis: as a whole (`whole`: tile's abc to abcabc), or each
 * element in turn (repeat's abc to aabbcc). A new axis of `count` copies, made by broadcastTo,
 * goes before the axis or after it, and a reshape merges the two.
 */
function copied(ops, x, axis, count, whole) {
    const at = whole ? axis : axis + 1;
    const withAxis = (size) => [...x.shape.slice(0, at), size, ...x.shape.slice(at)];
    const result = [...x.shape];
    result[axis] = x.shape[axis] * count;
    return ops.reshape(ops.broadcastTo(ops.reshape(x, withAxis(1)), withAxis(count)), result);
}

// A positive whole number of copies.
function requireCopies(count, op) {
    if (!Number.isInteger(count) || count < 1) {
        throw new RangeError(`${op} needs whole numbers of copies of at least 1, not ${count}.`);
    }
}

// x repeated as a whole along every axis, `reps` times along each (1 along the batch dimension).
defineOp({
    "name": "tile",
    "inputs": ["x"],
    "attrs": { "reps": { "type": "ints" } },
    "args": ["reps"],
    "shape": ([x], { reps }) => {
        if (reps.length !== x.length) {
            throw new RangeError(`tile needs a number of copies for each of the ${x.length} axes of ${formatShape(x)}, but got [${reps.join(", ")}].`);
        }
        return x.map((size, axis) => {
            requireCopies(reps[axis], "tile");
            if (isBatch(size) && reps[axis] !== 1) {
                throw new RangeError(`tile cannot copy along the batch dimension (axis ${axis} of ${formatShape(x)}).`);
            }
            return isBatch(size) ? size : size * reps[axis];
        });
    },
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { reps }) => {
        const tiled = reps.reduce((value, count, axis) => (count > 1 ? copied(ops, value, axis, count, true) : value), x);
        return tiled === x ? unchanged(ops, x) : tiled;
    }
});

// Each element repeated `repeats` times in a row along an axis.
defineOp({
    "name": "repeat",
    "inputs": ["x"],
    "attrs": { "repeats": { "type": "int" }, "axis": { "type": "int" } },
    "args": ["repeats", "axis"],
    "shape": ([x], { repeats, axis }) => {
        const along = ownAxis(x, axis, "repeat");
        requireCopies(repeats, "repeat");
        const result = [...x];
        result[along] = x[along] * repeats;
        return result;
    },
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { repeats, axis }) => (repeats === 1 ? unchanged(ops, x) : copied(ops, x, ownAxis(x.shape, axis, "repeat"), repeats, false))
});

// The shape of one value with a new axis of `size` at `axis`, which counts the new axis.
function stackedShape(shape, axis, size) {
    const at = normalizeAxis(axis, shape.length + 1);
    return [...shape.slice(0, at), size, ...shape.slice(at)];
}

// Values of one shape and dtype joined along a new axis at `axis` (default 0).
defineOp({
    "name": "stack",
    "inputs": ["values"],
    "variadic": true,
    "attrs": { "axis": { "type": "int", "default": 0 } },
    "args": ["axis"],
    "shape": (shapes, { axis }) => {
        if (!shapes.every((shape) => sameShape(shape, shapes[0]))) {
            throw new RangeError(`stack needs values of one shape, but got ${shapes.map(formatShape).join(", ")}.`);
        }
        return stackedShape(shapes[0], axis, shapes.length);
    },
    "dtype": (dtypes) => {
        if (!dtypes.every((dtype) => sameDType(dtype, dtypes[0]))) {
            throw new TypeError(`stack needs values of one dtype, but got ${dtypes.join(", ")}. Cast them to one first.`);
        }
        return dtypes.reduce((a, b) => promote(a, b));
    },
    "decompose": (ops, values, { axis }) => {
        const parts = values.map((value) => ops.reshape(value, stackedShape(value.shape, axis, 1)));
        return parts.length === 1 ? parts[0] : ops.concat(parts, normalizeAxis(axis, values[0].shape.length + 1));
    }
});
