// pad: a border added around a value, along any axes but the batch, in PyTorch's modes. Composite:
// "constant" joins blocks of the value to x (concat), the others pick x's own elements for the
// border (indexSelect, ../pick.js): mirrored ("reflect"), the edge repeated ("replicate"), or
// from the other end ("circular"). Each copies elements exactly, of any dtype.

import { isBatch } from "../../../core/graph/batch.js";
import { formatShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { indexConstant } from "../pick.js";

const MODES = ["constant", "reflect", "replicate", "circular"];

/**
 * For element i of an axis padded by `before`, the element of an axis of `size` that it holds
 * in a mode that picks: mirrored about the edges without repeating them (abc as ...cb abc ba...),
 * the nearest edge, or the axis as a loop. Pads longer than the axis go on doing the same.
 */
function sourceOf(mode, i, before, size) {
    const at = i - before;
    switch (mode) {
        case "replicate":
            return Math.min(Math.max(at, 0), size - 1);
        case "circular":
            return ((at % size) + size) % size;
        default: {
            const period = 2 * (size - 1);
            if (period === 0) {
                return 0;
            }
            const folded = ((at % period) + period) % period;
            return folded < size ? folded : period - folded;
        }
    }
}

// Checks the pads of a shape; returns the pairs [before, after] of each axis.
function padPairs(shape, pads, mode) {
    if (!MODES.includes(mode)) {
        throw new RangeError(`pad's mode is "constant", "reflect", "replicate" or "circular", not "${mode}".`);
    }
    if (pads.length !== 2 * shape.length) {
        throw new RangeError(`pad needs a pair [before, after] for each of the ${shape.length} axes of ${formatShape(shape)}: ${2 * shape.length} numbers, not ${pads.length}.`);
    }
    return shape.map((size, axis) => {
        const pair = pads.slice(2 * axis, 2 * axis + 2);
        if (pair.some((count) => count < 0)) {
            throw new RangeError(`pad adds no fewer than 0 elements, but got [${pair.join(", ")}] for axis ${axis}.`);
        }
        const padded = pair[0] + pair[1] > 0;
        if (padded && isBatch(size)) {
            throw new RangeError(`pad cannot pad the batch dimension (axis ${axis} of ${formatShape(shape)}).`);
        }
        if (padded && mode !== "constant" && size === 0) {
            throw new RangeError(`pad in mode "${mode}" picks from the axis, but axis ${axis} of ${formatShape(shape)} is empty.`);
        }
        return pair;
    });
}

/**
 * x with `pads[2 * axis]` elements before each axis and `pads[2 * axis + 1]` after it (0 for the
 * batch dimension). `mode` (default "constant") says what they hold: `value` (default 0, as x's
 * dtype holds it) or elements of x.
 */
defineOp({
    "name": "pad",
    "inputs": ["x"],
    "attrs": {
        "pads": { "type": "ints" },
        "mode": { "type": "string", "default": "constant" },
        "value": { "type": "number", "default": 0 }
    },
    "args": ["pads", "mode", "value"],
    "shape": ([x], { pads, mode }) => padPairs(x, pads, mode).map(([before, after], axis) => (isBatch(x[axis]) ? x[axis] : before + x[axis] + after)),
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { pads, mode, value }) => {
        const padded = padPairs(x.shape, pads, mode).reduce((result, [before, after], axis) => {
            if (before + after === 0) {
                return result;
            }
            const size = result.shape[axis];
            if (mode === "constant") {
                const block = (count) => {
                    const shape = [...result.shape];
                    shape[axis] = count;
                    return ops.broadcastTo(ops.constant(value, [], x.dtype), shape);
                };
                return ops.concat([...(before > 0 ? [block(before)] : []), result, ...(after > 0 ? [block(after)] : [])], axis);
            }
            const indices = Array.from({ "length": before + size + after }, (_, i) => sourceOf(mode, i, before, size));
            return ops.indexSelect(result, indexConstant(ops, indices), axis);
        }, x);
        return padded === x ? ops.reshape(x, [...x.shape]) : padded;
    }
});
