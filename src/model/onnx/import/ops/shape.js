// The ONNX ops that move values: Reshape (0 copies a dimension, -1 is worked out, and in a file of a
// fixed batch that number where the value's batch is becomes the batch), Flatten, Transpose (of an
// initializer, nothing: its variable is laid out once), Squeeze and Unsqueeze (axes an attribute
// before opset 13, an input from it), Concat, Slice (clamped as ONNX clamps; a step of -1 a flip),
// Split, Expand, Tile, Pad, ConstantOfShape, and Gather: an index ONNX counts from the end gets the
// axis's size added, so that the values are ONNX's wherever ONNX defines them.

import { BATCH, batchFactor, batchTimes, isBatch } from "../../../../core/graph/batch.js";
import { paddedBy, reshaped } from "../layout.js";
import { composed } from "../weights.js";

const positive = (axis, rank) => (axis < 0 ? axis + rank : axis);
const product = (sizes) => sizes.reduce((total, size) => total * size, 1);

// The product of dimensions that may hold the batch: a number, or a multiple of the batch.
function merged(sizes, ctx) {
    const batch = sizes.filter(isBatch);
    if (batch.length > 1) {
        throw ctx.fail("merges the batch with itself");
    }
    const rest = product(sizes.filter((size) => !isBatch(size)));
    return batch.length === 0 ? rest : batchTimes(batchFactor(batch[0]) * rest);
}

// The axes an op takes as an input from `opset`, as an attribute before it.
const axesOf = (ctx, opset, index = 1, fallback = null) => (ctx.opset >= opset ? (ctx.has(index) ? ctx.known(index, "axes") : fallback) : ctx.attr("axes", fallback));

// A value with a view (layout.js) is reshaped from its tensor; a reshape that would merge
// dimensions in front of the batch with it gives a view.
function reshape(ctx) {
    const record = ctx.record(0);
    const x = record.kind === "tensor" && record.view ? record.tensor : ctx.tensor(0);
    const from = record.kind === "tensor" && record.view ? record.view : x.shape;
    const wanted = ctx.known(1, "shape");
    const shape = wanted.map((size, axis) => {
        if (size === 0 && !ctx.attr("allowzero", 0)) {
            return from[axis];
        }
        // A file of a fixed batch: its number where the value's first dimension is the batch.
        return axis === 0 && size === ctx.fixedBatch && isBatch(from[0]) ? from[0] : size;
    });
    const target = unknownOf(x.shape, shape);
    // The result of a grouped normalization (normalize.js) back in the shape of what it normalized.
    if (record.grouped && target.length === record.grouped.shape.length && target.every((size, axis) => size === record.grouped.shape[axis])) {
        return [record.grouped.record];
    }
    const result = reshaped(ctx.ops, x, target);
    // A reshape of a value carried in a layout of its own says so, for the normalization after it.
    return [record.kind === "tensor" && record.perm ? { ...result, "reshapeOf": record } : result];
}

// A shape's -1 worked out from the elements of `from`, a multiple of the batch where `from` has it
// and the rest does not (a shape that does not divide is left for the builder's reshape to refuse).
function unknownOf(from, shape) {
    const unknown = shape.indexOf(-1);
    if (unknown < 0) {
        return shape;
    }
    const count = (sizes) => product(sizes.map((size) => (isBatch(size) ? batchFactor(size) : size)));
    const rest = shape.filter((_, axis) => axis !== unknown);
    const size = count(from) / count(rest);
    if (!Number.isInteger(size) || from.filter(isBatch).length !== (rest.some(isBatch) ? 1 : from.filter(isBatch).length)) {
        return shape;
    }
    return shape.map((each, axis) => (axis !== unknown ? each : from.some(isBatch) && !rest.some(isBatch) ? batchTimes(size) : size));
}

function flatten(ctx) {
    const x = ctx.tensor(0);
    const axis = positive(ctx.attr("axis", 1), x.shape.length);
    return ctx.ops.reshape(x, [merged(x.shape.slice(0, axis), ctx), merged(x.shape.slice(axis), ctx)]);
}

function transpose(ctx) {
    const record = ctx.record(0);
    const rank = record.kind === "tensor" ? record.tensor.shape.length : record.shape?.length ?? record.dims.length;
    const permutation = ctx.attr("perm", null) ?? Array.from({ "length": rank }, (_, axis) => rank - 1 - axis);
    if (record.kind === "weight") {
        return [{ ...record, "permutation": composed(record.permutation, permutation), "values": null }];
    }
    return ctx.transpose(ctx.tensor(0), permutation);
}

function squeeze(ctx) {
    const x = ctx.tensor(0);
    const axes = axesOf(ctx, 13)?.map((axis) => positive(axis, x.shape.length)) ?? x.shape.flatMap((size, axis) => (size === 1 ? [axis] : []));
    if (axes.some((axis) => x.shape[axis] !== 1)) {
        throw ctx.fail(`squeezes an axis of ${x.shape.map(String).join(" x ")} whose size is not 1`);
    }
    return ctx.ops.reshape(x, x.shape.filter((_, axis) => !axes.includes(axis)));
}

function unsqueeze(ctx) {
    const x = ctx.tensor(0);
    const given = axesOf(ctx, 13, 1, []);
    const shape = [...x.shape];
    given.map((axis) => positive(axis, x.shape.length + given.length)).sort((a, b) => a - b).forEach((axis) => shape.splice(axis, 0, 1));
    return ctx.ops.reshape(x, shape);
}

// Values of one perm are joined along their own axis, and keep it; others in the file's layout.
function concat(ctx) {
    const parts = Array.from({ "length": ctx.count }, (_, index) => ctx.layout(index));
    const [{ perm }] = parts;
    const axis = positive(ctx.attr("axis"), parts[0].tensor.shape.length);
    if (perm && parts.every((part) => part.perm && part.perm.every((each, at) => each === perm[at]))) {
        return ctx.permuted(ctx.ops.concat(parts.map((part) => part.tensor), perm[axis]), perm);
    }
    return ctx.ops.concat(parts.map((_, index) => ctx.tensor(index)), axis);
}

function slice(ctx) {
    const { ops } = ctx;
    let x = ctx.tensor(0);
    const opset10 = ctx.opset >= 10;
    const starts = opset10 ? ctx.known(1, "starts") : ctx.attr("starts");
    const ends = opset10 ? ctx.known(2, "ends") : ctx.attr("ends");
    const axes = (opset10 ? (ctx.has(3) ? ctx.known(3, "axes") : null) : ctx.attr("axes", null)) ?? starts.map((_, axis) => axis);
    const steps = opset10 && ctx.has(4) ? ctx.known(4, "steps") : axes.map(() => 1);
    axes.forEach((given, index) => {
        const axis = positive(given, x.shape.length);
        const size = x.shape[axis];
        const step = steps[index];
        if (isBatch(size)) {
            if (starts[index] === 0 && step === 1 && ends[index] >= 2 ** 31 - 1) {
                return;
            }
            throw ctx.fail("slices the batch, which an import keeps whole");
        }
        if (step !== 1 && step !== -1) {
            throw ctx.fail(`slices with a step of ${step}, where 1 and -1 are read`);
        }
        const clamp = (value, low, high) => Math.min(Math.max(value < 0 ? value + size : value, low), high);
        if (step === 1) {
            const start = clamp(starts[index], 0, size);
            const end = clamp(ends[index], 0, size);
            x = start === 0 && end === size ? x : ops.slice(x, axis, start, Math.max(end - start, 0));
        } else {
            // Backwards: the elements from start down to end (not included), as a flip of a slice.
            const start = clamp(starts[index], -1, size - 1);
            const end = clamp(ends[index], -1, size - 1);
            x = ops.flip(ops.slice(x, axis, end + 1, Math.max(start - end, 0)), [axis]);
        }
    });
    return x;
}

function split(ctx) {
    const x = ctx.tensor(0);
    const axis = positive(ctx.attr("axis", 0), x.shape.length);
    const count = ctx.node.outputs.length;
    const given = ctx.opset >= 13 ? (ctx.has(1) ? ctx.known(1, "sizes") : null) : ctx.attr("split", null);
    // Without sizes, equal parts (the last smaller where they do not divide, from opset 18).
    const size = x.shape[axis];
    const sizes = given ?? Array.from({ "length": count }, (_, index) => Math.min(Math.ceil(size / count), size - index * Math.ceil(size / count)));
    let start = 0;
    return sizes.map((each) => {
        const part = ctx.ops.slice(x, axis, start, each);
        start += each;
        return part;
    });
}

// Expand's shape broadcast with x's (a 1 keeps x's size there), as broadcastTo takes it.
function expand(ctx) {
    const x = ctx.tensor(0);
    const wanted = ctx.known(1, "shape");
    const rank = Math.max(wanted.length, x.shape.length);
    const shape = Array.from({ "length": rank }, (_, axis) => {
        const size = wanted[axis - rank + wanted.length] ?? 1;
        const own = x.shape[axis - rank + x.shape.length] ?? 1;
        return size === 1 || size === ctx.fixedBatch && isBatch(own) ? own : size;
    });
    return shape.length === x.shape.length && shape.every((size, axis) => size === x.shape[axis]) ? x : ctx.ops.broadcastTo(x, shape);
}

function gather(ctx) {
    const { ops } = ctx;
    const x = ctx.tensor(0);
    const axis = positive(ctx.attr("axis", 0), x.shape.length);
    const size = x.shape[axis];
    if (isBatch(size)) {
        throw ctx.fail("picks along the batch");
    }
    const record = ctx.record(1);
    let indices;
    if (record.kind === "constant") {
        const values = record.values.map((index) => (index < 0 ? index + size : index));
        // One index: a slice, the axis gone.
        if (record.shape.length === 0) {
            return ops.reshape(ops.slice(x, axis, values[0], 1), x.shape.filter((_, each) => each !== axis));
        }
        indices = ops.constant(values, record.shape, "int32");
    } else {
        const given = ops.cast(ctx.tensor(1), "int32");
        indices = ops.select(ops.less(given, 0), ops.add(given, size), given);
    }
    if (axis === 0) {
        return ops.gather(x, indices);
    }
    const picked = ops.indexSelect(x, ops.reshape(indices, [product(indices.shape)]), axis);
    return indices.shape.length === 1 ? picked : ops.reshape(picked, [...x.shape.slice(0, axis), ...indices.shape, ...x.shape.slice(axis + 1)]);
}

function pad(ctx) {
    const x = ctx.tensor(0);
    const given = ctx.opset >= 11 ? ctx.known(1, "pads") : ctx.attr("pads");
    const rank = x.shape.length;
    const axes = ctx.opset >= 18 && ctx.has(3) ? ctx.known(3, "axes").map((axis) => positive(axis, rank)) : Array.from({ "length": rank }, (_, axis) => axis);
    const pads = new Array(2 * rank).fill(0);
    axes.forEach((axis, index) => {
        pads[2 * axis] = given[index];
        pads[2 * axis + 1] = given[index + axes.length];
    });
    if (pads.some((each) => each < 0)) {
        throw ctx.fail("pads by a negative amount (a crop)");
    }
    const value = ctx.opset >= 11 ? (ctx.has(2) ? ctx.known(2, "value")[0] : 0) : ctx.attr("value", 0);
    const mode = { "constant": "constant", "reflect": "reflect", "edge": "replicate", "wrap": "circular" }[ctx.attr("mode", "constant")];
    // A border of an infinity or NaN (a maximum's, a mask's), which the pad op does not take.
    return mode === "constant" && !Number.isFinite(Number(value)) ? paddedBy(ctx.ops, x, pads, Number(value), 0) : ctx.ops.pad(x, pads, mode, value);
}

export const SHAPE = {
    "Reshape": reshape,
    "Flatten": flatten,
    "Transpose": transpose,
    "Squeeze": squeeze,
    "Unsqueeze": unsqueeze,
    "Concat": concat,
    "Slice": slice,
    "Split": split,
    "Expand": expand,
    "Tile": (ctx) => ctx.ops.tile(ctx.tensor(0), ctx.known(1, "repeats")),
    "Pad": pad,
    "Gather": gather,
    "ConstantOfShape": (ctx) => {
        const value = ctx.attr("value", null);
        const shape = ctx.known(0, "shape");
        const scalar = ctx.ops.constant(value === null ? [0] : value.values.slice(0, 1), [], value === null ? "float32" : value.dtype === "int64" ? "int32" : value.dtype);
        return ctx.ops.broadcastTo(scalar, shape.map((size, axis) => (axis === 0 && size === ctx.fixedBatch ? BATCH : size)));
    }
};
