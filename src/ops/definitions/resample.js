// Resampling along one axis (resample): each result position along it is a weighted sum of the
// input positions near the place it maps to, as a filter weighs them. Scaling an image is this
// along each of its axes in turn (composite/resize.js). The weights are a table that every kernel
// builds with one function (resample-taps.js), and the transpose, the gradient, is the same op
// with the table inverted, so that gradients of any order stay within it.

import { isBatch } from "../../core/graph/batch.js";
import { formatShape, normalizeAxis } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { methodOf } from "./resample-taps.js";
import { arithmetic, real } from "./rules.js";

// The axis, normalized: not the batch dimension, and of at least one position.
function requireAxis(shape, axis) {
    const along = normalizeAxis(axis, shape.length);
    if (isBatch(shape[along])) {
        throw new RangeError(`resample cannot scale the batch dimension (axis ${axis} of ${formatShape(shape)}).`);
    }
    if (shape[along] < 1) {
        throw new RangeError(`resample needs at least one position to scale, but axis ${axis} of ${formatShape(shape)} has none.`);
    }
    return along;
}

/**
 * x scaled along `axis` to `size` positions with a filter (`method`): "nearest" copies the input
 * position under each result position's centre; "linear", "cubic" (Keys's, a = -0.5), "lanczos3",
 * "lanczos5" and "area" sum the positions near it, weighted, in doubles from +0 in order of
 * position and rounded once, as an element of a product is. `antialias` widens every filter but
 * nearest and area by the scale when shrinking, so that every input position counts. The weights
 * are rounded to the result's dtype: a float keeps its dtype, and integers and bools give
 * float32, but for nearest, which keeps any dtype. Transposed, the result has `size` positions,
 * x is a result of the op along the axis, and each result position is the sum of the positions
 * of x it fed, times their weights: the gradient (nearest adds as a sum does: bools count as
 * int32, 32-bit integers wrap).
 */
defineOp({
    "name": "resample",
    "inputs": ["x"],
    "attrs": {
        "axis": { "type": "int" },
        "size": { "type": "int" },
        "method": { "type": "string", "default": "linear" },
        "antialias": { "type": "bool", "default": true },
        "transposed": { "type": "bool", "default": false }
    },
    "args": ["axis", "size", "method", "antialias", "transposed"],
    "shape": ([x], { axis, size, method }) => {
        methodOf(method);
        const along = requireAxis(x, axis);
        if (!Number.isInteger(size) || size < 1) {
            throw new RangeError(`resample scales to at least one position, not ${size}.`);
        }
        const result = [...x];
        result[along] = size;
        return result;
    },
    "dtype": ([x], { method, transposed }) => {
        if (methodOf(method) !== "nearest") {
            return real(x);
        }
        return transposed ? arithmetic(x, x) : x;
    },
    "grad": (ops, [x], outputs, [g], { axis, method, antialias, transposed }) => [ops.resample(g, axis, x.shape[normalizeAxis(axis, x.shape.length)], method, antialias, !transposed)]
});
