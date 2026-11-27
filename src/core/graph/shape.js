// Shape helpers shared by tensors, op shape rules and kernels.
// A shape is an array of non-negative integers. A symbolic shape may also contain BATCH.

import { BATCH } from "./batch.js";

export function formatShape(shape) {
    return `[${shape.map((dimension) => (dimension === BATCH ? "batch" : dimension)).join(", ")}]`;
}

// Checks a shape and returns a frozen copy.
export function validateShape(shape, { allowBatch = false } = {}) {
    if (!Array.isArray(shape)) {
        throw new TypeError("A shape must be an array.");
    }
    for (const dimension of shape) {
        const valid = (Number.isInteger(dimension) && dimension >= 0) || (allowBatch && dimension === BATCH);
        if (!valid) {
            throw new TypeError(`Invalid dimension ${String(dimension)} in shape; dimensions are non-negative integers${allowBatch ? " or BATCH" : ""}.`);
        }
    }
    return Object.freeze([...shape]);
}

// Number of elements. Only for shapes without BATCH.
export function sizeOf(shape) {
    let size = 1;
    for (const dimension of shape) {
        size *= dimension;
    }
    return size;
}

export function sameShape(a, b) {
    return a.length === b.length && a.every((dimension, index) => dimension === b[index]);
}

// NumPy broadcasting: shapes are aligned at the end; a dimension of 1 stretches to the other.
export function broadcastShapes(a, b) {
    const rank = Math.max(a.length, b.length);
    const result = new Array(rank);
    for (let i = 1; i <= rank; i++) {
        const first = a[a.length - i] ?? 1;
        const second = b[b.length - i] ?? 1;
        if (first === second || second === 1) {
            result[rank - i] = first;
        } else if (first === 1) {
            result[rank - i] = second;
        } else {
            throw new RangeError(`Shapes ${formatShape(a)} and ${formatShape(b)} cannot be broadcast together.`);
        }
    }
    return result;
}

// Turns an axes attribute into a sorted list of valid, distinct axes. null means all axes.
export function normalizeAxes(axes, rank) {
    if (axes === null || axes === undefined) {
        return Array.from({ "length": rank }, (_, index) => index);
    }
    const result = axes.map((axis) => normalizeAxis(axis, rank));
    if (new Set(result).size !== result.length) {
        throw new RangeError(`Axes [${axes.join(", ")}] contain the same axis twice.`);
    }
    return result.sort((a, b) => a - b);
}

// Negative axes count from the end.
export function normalizeAxis(axis, rank) {
    const normalized = axis < 0 ? axis + rank : axis;
    if (!Number.isInteger(axis) || normalized < 0 || normalized >= rank) {
        throw new RangeError(`Axis ${axis} is out of range for a tensor with ${rank} dimensions.`);
    }
    return normalized;
}

// Replaces BATCH with the real batch size.
export function resolveShape(shape, batch) {
    return shape.map((dimension) => {
        if (dimension !== BATCH) {
            return dimension;
        }
        if (batch === undefined) {
            throw new Error("The batch size is not known: no fed input has a batch dimension.");
        }
        return batch;
    });
}
