// resize: sequences, images and volumes scaled to a size, channels last, with the filters of
// resample (../resample.js). Composite: resample along each spatial axis in turn, the first
// first, its result rounded to the dtype before the next, as every separable implementation of
// these filters does. An axis that keeps its size is left as it is. Nearest by a whole factor is a
// resample too: on the CPU it copied 3 times faster than a repeat of each position (reshape and
// broadcastTo), and summed its gradient 4 times faster than the repeat's reduceSum (step 8 of
// docs/plans/done/2026-12-07-ops-and-layers.md).

import { isBatch } from "../../../core/graph/batch.js";
import { formatShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { methodOf } from "../resample-taps.js";
import { real } from "../rules.js";

// The sizes, checked against x: [batch, ...spatial, channels], one size per spatial axis.
function requireSizes(shape, size) {
    if (size.length < 1 || size.length > 3 || shape.length !== size.length + 2) {
        throw new RangeError(`resize scales 1 to 3 spatial axes of [batch, ...axes, channels]: ${size.length} sizes for ${formatShape(shape)}.`);
    }
    size.forEach((count, k) => {
        if (!Number.isInteger(count) || count < 1) {
            throw new RangeError(`resize scales to at least one position along each axis, not ${count}.`);
        }
        if (isBatch(shape[k + 1]) || shape[k + 1] < 1) {
            throw new RangeError(`resize needs spatial axes of a known size of at least 1, but axis ${k + 1} of ${formatShape(shape)} is not.`);
        }
    });
}

/**
 * x [batch, ...axes, channels] with its 1 to 3 spatial axes scaled to `size` (one per axis), with
 * resample's `method` and `antialias`. A float keeps its dtype; integers and bools give float32,
 * but for nearest, which keeps any dtype.
 */
defineOp({
    "name": "resize",
    "inputs": ["x"],
    "attrs": {
        "size": { "type": "ints" },
        "method": { "type": "string", "default": "linear" },
        "antialias": { "type": "bool", "default": true }
    },
    "args": ["size", "method", "antialias"],
    "shape": ([x], { size, method }) => {
        methodOf(method);
        requireSizes(x, size);
        return [x[0], ...size, x.at(-1)];
    },
    "dtype": ([x], { method }) => (methodOf(method) === "nearest" ? x : real(x)),
    "decompose": (ops, [x], { size, method, antialias }) => {
        let result = x;
        size.forEach((count, k) => {
            if (count !== result.shape[k + 1]) {
                result = ops.resample(result, k + 1, count, method, antialias);
            }
        });
        const dtype = methodOf(method) === "nearest" ? x.dtype : real(x.dtype);
        return result.dtype === dtype ? result : ops.cast(result, dtype);
    }
});
