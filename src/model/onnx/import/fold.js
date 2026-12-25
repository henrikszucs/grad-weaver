// Evaluating at import the ONNX ops whose inputs are all known (constants, and shapes): in plain
// JavaScript for the ops of shape arithmetic, whose values are ONNX's int64 (which GradWeaver
// lacks) and may hold the batch, a symbol (BATCH, or a multiple of it); Shape gives one from a
// value's shape. A constant here is { kind: "constant", values (an array of numbers and batch
// symbols), shape, dtype ("int64" or a GradWeaver dtype) }. foldOp() returns the result's constants,
// or undefined where it cannot evaluate the op (another op, or arithmetic the batch symbol does not
// allow); the caller then evaluates it with the reference kernels or puts it into the graph.

import { castValues, getDType } from "../../../core/dtype/index.js";
import { batchFactor, batchTimes, isBatch } from "../../../core/graph/batch.js";
import { DTYPES } from "./tensors.js";

/** A constant of values (an array), shape and dtype. */
export const constantOf = (values, shape, dtype) => ({ "kind": "constant", "values": Array.from(values), shape, dtype });

const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);
const stridesOf = (shape) => shape.map((_, axis) => sizeOf(shape.slice(axis + 1)));
const positive = (axis, rank) => (axis < 0 ? axis + rank : axis);

// Each element's index in a shape, from its position.
const indexOf = (position, shape) => stridesOf(shape).map((stride, axis) => Math.floor(position / stride) % shape[axis]);

// Numpy's broadcasting of shapes; null where they do not broadcast.
function broadcast(a, b) {
    const rank = Math.max(a.length, b.length);
    const shape = [];
    for (let axis = 0; axis < rank; axis++) {
        const x = a[axis - rank + a.length] ?? 1;
        const y = b[axis - rank + b.length] ?? 1;
        if (x !== y && x !== 1 && y !== 1) {
            return null;
        }
        shape.push(x === 1 ? y : x);
    }
    return shape;
}

// The element of `value` that position `index` of a broadcast shape reads.
function at(value, index) {
    const offset = index.length - value.shape.length;
    const strides = stridesOf(value.shape);
    return value.values[value.shape.reduce((sum, size, axis) => sum + (size === 1 ? 0 : index[axis + offset] * strides[axis]), 0)];
}

// An element-wise op of known values: `fn` of their elements, broadcast; undefined where `fn` gives
// undefined (arithmetic on the batch that it does not allow).
function elementwise(inputs, fn, dtype = inputs[0].dtype) {
    const shape = inputs.slice(1).reduce((result, input) => result && broadcast(result, input.shape), inputs[0].shape);
    if (shape === null) {
        return undefined;
    }
    const values = [];
    for (let position = 0; position < sizeOf(shape); position++) {
        const result = fn(...inputs.map((input) => at(input, indexOf(position, shape))));
        if (result === undefined) {
            return undefined;
        }
        values.push(result);
    }
    return constantOf(values, shape, dtype);
}

// Arithmetic with the batch: a multiple of it times or over a whole number gives another, where whole.
const times = (a, b) => {
    if (isBatch(a) && isBatch(b)) {
        return undefined;
    }
    if (isBatch(a) || isBatch(b)) {
        const [symbol, number] = isBatch(a) ? [a, b] : [b, a];
        return number === 1 ? symbol : Number.isInteger(number) && number > 0 ? batchTimes(batchFactor(symbol) * number) : undefined;
    }
    return a * b;
};
const over = (a, b, integer) => {
    if (isBatch(a) && isBatch(b)) {
        return batchFactor(a) % batchFactor(b) === 0 ? batchFactor(a) / batchFactor(b) : undefined;
    }
    if (isBatch(b)) {
        return undefined;
    }
    if (isBatch(a)) {
        return b === 1 ? a : batchFactor(a) % b === 0 ? batchTimes(batchFactor(a) / b) : undefined;
    }
    return integer ? Math.trunc(a / b) : a / b;
};
// Whether two sizes are equal: the batch is itself, and never a number below 1 (a shape's -1 or 0).
const equal = (a, b) => {
    if (!isBatch(a) && !isBatch(b)) {
        return Number(a === b);
    }
    return a === b ? 1 : isBatch(a) && isBatch(b) || (isBatch(a) ? b : a) >= 1 ? undefined : 0;
};
const plain = (fn) => (...args) => (args.some(isBatch) ? undefined : fn(...args));
const isInteger = (dtype) => dtype === "int64" || getDType(dtype).kind !== "float";

// Elements picked by an index along an axis, the result [...x before axis, ...indices, ...x after].
function gather(x, indices, axis) {
    const before = x.shape.slice(0, axis);
    const after = x.shape.slice(axis + 1);
    const shape = [...before, ...indices.shape, ...after];
    const values = [];
    const inner = sizeOf(after);
    for (let outer = 0; outer < sizeOf(before); outer++) {
        for (const index of indices.values) {
            const row = index < 0 ? index + x.shape[axis] : index;
            if (isBatch(index) || row < 0 || row >= x.shape[axis]) {
                return undefined;
            }
            values.push(...x.values.slice((outer * x.shape[axis] + row) * inner, (outer * x.shape[axis] + row + 1) * inner));
        }
    }
    return constantOf(values, shape, x.dtype);
}

// The elements of x at positions start, start + step, ... along each axis (ONNX's Slice, clamped).
function slice(x, starts, ends, axes, steps) {
    const ranges = x.shape.map((size) => ({ "start": 0, "step": 1, "count": size }));
    axes.forEach((given, index) => {
        const axis = positive(given, x.shape.length);
        const size = x.shape[axis];
        const step = steps[index] ?? 1;
        const clamp = (value, low, high) => Math.min(Math.max(value < 0 ? value + size : value, low), high);
        const start = step > 0 ? clamp(starts[index], 0, size) : clamp(starts[index], -1, size - 1);
        const end = step > 0 ? clamp(ends[index], 0, size) : clamp(ends[index], -1, size - 1);
        ranges[axis] = { start, step, "count": Math.max(0, Math.ceil((end - start) / step)) };
    });
    const shape = ranges.map(({ count }) => count);
    const strides = stridesOf(x.shape);
    const values = [];
    for (let position = 0; position < sizeOf(shape); position++) {
        const index = indexOf(position, shape);
        values.push(x.values[index.reduce((sum, each, axis) => sum + (ranges[axis].start + each * ranges[axis].step) * strides[axis], 0)]);
    }
    return constantOf(values, shape, x.dtype);
}

// The numbers of an optional input or of an attribute (opsets moved several from one to the other).
const listOf = (input, attribute) => (input ? input.values : attribute);

/**
 * The result of an ONNX op on known inputs (constants, or null for one left out), or undefined
 * where it is not evaluated here. `attr(name, fallback)` reads the node's attributes (a tensor
 * one as a constant). Shape and Size are given the shape of a value of the graph as `x`.
 */
export function foldOp(op, inputs, attr) {
    const [x, y] = inputs;
    const rank = x?.shape.length;
    switch (op) {
        case "Identity":
            return x;
        case "Shape": {
            const start = positive(attr("start", 0), rank);
            const end = attr("end", null) === null ? rank : positive(attr("end"), rank);
            const dims = x.shape.slice(Math.max(start, 0), Math.min(end, rank));
            return constantOf(dims, [dims.length], "int64");
        }
        case "Size":
            return x.shape.some(isBatch) ? undefined : constantOf([sizeOf(x.shape)], [], "int64");
        case "Cast":
        case "CastLike": {
            const dtype = op === "Cast" ? DTYPES.get(attr("to")) : y.dtype;
            if (dtype === undefined) {
                return undefined;
            }
            if (x.values.some(isBatch)) {
                return isInteger(dtype) ? constantOf(x.values, x.shape, dtype) : undefined;
            }
            return constantOf(dtype === "int64" ? x.values.map(Math.trunc) : castValues(Float64Array.from(x.values), dtype), x.shape, dtype);
        }
        case "Gather":
            return gather(x, y, positive(attr("axis", 0), rank));
        case "Concat": {
            const axis = positive(attr("axis"), rank);
            const parts = inputs.filter((input) => sizeOf(input.shape) > 0 || input.shape.length === rank);
            if (axis !== 0 || rank !== 1) {
                return undefined;
            }
            return constantOf(parts.flatMap((part) => part.values), [parts.reduce((sum, part) => sum + part.shape[0], 0)], x.dtype);
        }
        case "Unsqueeze": {
            const axes = listOf(y, attr("axes", [])).map((axis) => positive(axis, rank + listOf(y, attr("axes", [])).length)).sort((a, b) => a - b);
            const shape = [...x.shape];
            axes.forEach((axis) => shape.splice(axis, 0, 1));
            return constantOf(x.values, shape, x.dtype);
        }
        case "Squeeze": {
            const axes = listOf(y, attr("axes", null));
            const dropped = axes === null ? x.shape.map((size, axis) => (size === 1 ? axis : -1)) : axes.map((axis) => positive(axis, rank));
            return constantOf(x.values, x.shape.filter((_, axis) => !dropped.includes(axis)), x.dtype);
        }
        case "Slice":
            return slice(x, inputs[1].values, inputs[2].values, inputs[3]?.values ?? inputs[1].values.map((_, axis) => axis), inputs[4]?.values ?? []);
        case "Reshape": {
            const wanted = y.values.map((size, axis) => (size === 0 && !attr("allowzero", 0) ? x.shape[axis] : size));
            const known = sizeOf(wanted.filter((size) => size !== -1));
            const shape = wanted.map((size) => (size === -1 ? sizeOf(x.shape) / known : size));
            return shape.some((size) => isBatch(size) || !Number.isInteger(size)) ? undefined : constantOf(x.values, shape, x.dtype);
        }
        case "Flatten": {
            const axis = positive(attr("axis", 1), rank);
            return constantOf(x.values, [sizeOf(x.shape.slice(0, axis)), sizeOf(x.shape.slice(axis))], x.dtype);
        }
        case "Add": return elementwise(inputs, plain((a, b) => a + b));
        case "Sub": return elementwise(inputs, plain((a, b) => a - b));
        case "Mul": return elementwise(inputs, times);
        case "Div": return elementwise(inputs, (a, b) => over(a, b, isInteger(x.dtype)));
        case "Mod": return isInteger(x.dtype) && !attr("fmod", 0) ? elementwise(inputs, plain((a, b) => (b === 0 ? 0 : a - Math.floor(a / b) * b))) : undefined;
        case "Neg": return elementwise(inputs, plain((a) => -a));
        case "Abs": return elementwise(inputs, plain(Math.abs));
        case "Min": return elementwise(inputs, plain(Math.min));
        case "Max": return elementwise(inputs, plain(Math.max));
        case "Equal": return elementwise(inputs, equal, "bool");
        case "Less": return elementwise(inputs, plain((a, b) => Number(a < b)), "bool");
        case "Greater": return elementwise(inputs, plain((a, b) => Number(a > b)), "bool");
        case "LessOrEqual": return elementwise(inputs, plain((a, b) => Number(a <= b)), "bool");
        case "GreaterOrEqual": return elementwise(inputs, plain((a, b) => Number(a >= b)), "bool");
        case "Not": return elementwise(inputs, plain((a) => Number(!a)), "bool");
        case "And": return elementwise(inputs, plain((a, b) => Number(Boolean(a && b))), "bool");
        case "Or": return elementwise(inputs, plain((a, b) => Number(Boolean(a || b))), "bool");
        case "Where": return elementwise(inputs, (condition, a, b) => (isBatch(condition) ? undefined : condition ? a : b), y.dtype);
        case "ConstantOfShape": {
            if (x.values.some(isBatch)) {
                return undefined;
            }
            const value = attr("value", null) ?? constantOf([0], [1], "float32");
            return constantOf(new Array(sizeOf(x.values)).fill(value.values[0]), [...x.values], value.dtype);
        }
        case "Range": {
            if (inputs.some((input) => isBatch(input.values[0]))) {
                return undefined;
            }
            const [start, limit, delta] = inputs.map((input) => input.values[0]);
            const count = Math.max(Math.ceil((limit - start) / delta), 0);
            return constantOf(Array.from({ "length": count }, (_, index) => start + index * delta), [count], x.dtype);
        }
        case "ReduceProd": {
            if (rank !== 1 || y !== undefined && y !== null || x.values.some(isBatch)) {
                return undefined;
            }
            return constantOf([x.values.reduce((product, value) => product * value, 1)], attr("keepdims", 1) ? [1] : [], x.dtype);
        }
        default:
            return undefined;
    }
}
