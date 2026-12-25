// Shape helpers shared by tensors, op shape rules and kernels.
// A shape is an array of non-negative integers. A symbolic shape may also contain BATCH, or a
// multiple of it (see batch.js).

import { BATCH, batchCount, batchFactor, batchTimes, hasBatch, isBatch } from "./batch.js";

// A dimension as text: a number, or "batch" and "batch*4" for the batch dimension and its
// multiples (which is also how a saved graph holds them, encoding.js).
export function formatDimension(dimension) {
    if (!isBatch(dimension)) {
        return dimension;
    }
    return dimension === BATCH ? "batch" : `batch*${batchFactor(dimension)}`;
}

export function formatShape(shape) {
    return `[${shape.map(formatDimension).join(", ")}]`;
}

// Checks a shape and returns a frozen copy.
export function validateShape(shape, { allowBatch = false } = {}) {
    if (!Array.isArray(shape)) {
        throw new TypeError("A shape must be an array.");
    }
    for (const dimension of shape) {
        const valid = (Number.isInteger(dimension) && dimension >= 0) || (allowBatch && isBatch(dimension));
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
    if (a.length !== b.length) {
        return false;
    }
    for (let index = 0; index < a.length; index++) {
        if (a[index] !== b[index]) {
            return false;
        }
    }
    return true;
}

/** True if `shape` broadcasts to `target`, as NumPy broadcasts, without making it larger. */
export function broadcastsTo(shape, target) {
    if (shape.length > target.length) {
        return false;
    }
    try {
        return sameShape(broadcastShapes(shape, target), target);
    } catch {
        return false;
    }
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

// Replaces the batch dimension with the real batch size (times its factor, for a multiple).
export function resolveShape(shape, batch) {
    return shape.map((dimension) => {
        if (!isBatch(dimension)) {
            return dimension;
        }
        if (batch === undefined) {
            throw new Error("The batch size is not known: no fed input has a batch dimension.");
        }
        return batchFactor(dimension) * batch;
    });
}

// A shape with a batch dimension, as the number of elements in front of it, its factor, and the
// number of elements behind it.
function aroundBatch(shape) {
    const at = shape.findIndex(isBatch);
    return { "front": sizeOf(shape.slice(0, at)), "factor": batchFactor(shape[at]), "back": sizeOf(shape.slice(at + 1)) };
}

/**
 * Why `from` cannot be reshaped to `to` (same elements in the same order), or null if it can.
 * The number of elements stays, and so does a batch dimension, between the same elements: the
 * dimensions in front of it keep their number of elements, and it may take in dimensions behind
 * it, or give them back. [batch, 4, 3] can become [batch * 4, 3] or [batch * 12] and back, but not
 * [4, batch, 3]: each sample keeps its elements together.
 */
export function reshapeProblem(from, to) {
    if (batchCount(from) > 1 || batchCount(from) !== batchCount(to)) {
        return "the batch dimension must stay, as one dimension";
    }
    if (!hasBatch(from)) {
        return sizeOf(from) === sizeOf(to) ? null : "the number of elements differs";
    }
    const before = aroundBatch(from);
    const after = aroundBatch(to);
    if (before.front !== after.front) {
        return "the batch dimension must stay between the same elements (the dimensions in front of it must keep their number of elements)";
    }
    // A dimension of 0 in front of the batch dimension leaves both shapes without elements.
    return before.front === 0 || before.factor * before.back === after.factor * after.back ? null : "the number of elements differs";
}

/**
 * `to` with its -1, if it has one, worked out from `from`, as NumPy does. Where `from` has a
 * batch dimension and `to` names none, the -1 becomes it, a multiple if it takes in dimensions:
 * [batch, 4, 3] to [-1, 3] gives [batch * 4, 3], and [batch * 4, 3] to [-1, 4, 3] gives
 * [batch, 4, 3]. Throws if no whole number fits.
 */
export function inferShape(from, to) {
    const unknown = to.indexOf(-1);
    if (unknown < 0) {
        return to;
    }
    const fail = (why) => new RangeError(`Cannot reshape ${formatShape(from)} to ${formatShape(to)}: ${why}.`);
    if (to.indexOf(-1, unknown + 1) >= 0) {
        throw fail("only one dimension can be -1");
    }
    if (batchCount(to) > 1 || batchCount(from) > 1) {
        throw fail("the batch dimension must stay, as one dimension");
    }
    const known = to.filter((_, index) => index !== unknown);
    const solve = (total, rest) => {
        if (rest === 0 || total % rest !== 0) {
            throw fail("no whole number of elements fits the -1");
        }
        return total / rest;
    };
    const withUnknown = (dimension) => to.map((each, index) => (index === unknown ? dimension : each));
    if (!hasBatch(from)) {
        if (hasBatch(known)) {
            throw fail("the batch dimension must stay, as one dimension");
        }
        return withUnknown(solve(sizeOf(from), sizeOf(known)));
    }
    const before = aroundBatch(from);
    const at = to.findIndex(isBatch);
    if (at < 0) {
        // The -1 is the batch dimension.
        if (sizeOf(to.slice(0, unknown)) !== before.front) {
            throw fail("the batch dimension must stay between the same elements");
        }
        const factor = solve(before.factor * before.back, sizeOf(to.slice(unknown + 1)));
        if (factor === 0) {
            // [batch, 0, 3] to [-1, 3]: no multiple of the batch dimension has no elements.
            throw fail("the tensor has no elements, so the -1 cannot be the batch dimension; name the batch dimension and the 0");
        }
        return withUnknown(batchTimes(factor));
    }
    // An ordinary dimension, in front of the batch dimension or behind it.
    const others = (start, end) => sizeOf(to.slice(start, end).filter((dimension) => dimension !== -1));
    return unknown < at
        ? withUnknown(solve(before.front, others(0, at)))
        : withUnknown(solve(before.factor * before.back, batchFactor(to[at]) * others(at + 1)));
}
