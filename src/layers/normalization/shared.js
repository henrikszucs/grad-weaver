// What the normalization layers share: the feature axis, given counting the batch dimension
// (featureAxis), the axes of an `axis` option of one axis or several (requireAxis, axesOf), the
// shape of a parameter of those axes (keptShape), the input in a native float (normalizable), and
// a parameter as a variable or a constant (parameterOf).

import { inDType } from "../../activations/shared.js";
import { getDType } from "../../core/dtype/index.js";
import { normalizeAxis } from "../../core/graph/shape.js";

// The axis of a normalization layer, given over the whole input with the batch dimension first
// (as in Keras: -1 is the last axis), as an axis of an input of `rank` dimensions.
export function featureAxis(layer, axis, rank) {
    const along = normalizeAxis(axis, rank);
    if (along === 0) {
        throw new RangeError(`Layer "${layer.name}": "axis" cannot be the batch dimension.`);
    }
    return along;
}

// Checks the `axis` option of a normalization over several axes: an axis, or a non-empty array of
// axes.
export function requireAxis(layer, axis) {
    const axes = Array.isArray(axis) ? axis : [axis];
    if (axes.length === 0 || !axes.every(Number.isInteger)) {
        throw new TypeError(`Layer "${layer.name}": "axis" must be an integer or a non-empty array of integers.`);
    }
    return Array.isArray(axis) ? [...axis] : axis;
}

// The axes of `axis` in an input of `rank` dimensions, in order, none the batch dimension.
export function axesOf(layer, axis, rank) {
    const axes = (Array.isArray(axis) ? axis : [axis]).map((each) => featureAxis(layer, each, rank));
    if (new Set(axes).size !== axes.length) {
        throw new RangeError(`Layer "${layer.name}": "axis" names the same axis twice.`);
    }
    return axes.sort((a, b) => a - b);
}

// The shape of a parameter of x's normalized `axes` (without the batch dimension), 1 along the
// others, so that it broadcasts over them.
export const keptShape = (x, axes) => x.shape.slice(1).map((dimension, index) => (axes.includes(index + 1) ? dimension : 1));

// What a normalization layer calculates on: its input in a native float (float16, float32 or
// float64), which the normalize op needs; integers and narrow floats become float32.
export function normalizable(ops, x) {
    const { kind, packed } = getDType(x.dtype);
    return kind === "float" && !packed ? x : ops.cast(x, "float32");
}

// A variable of a normalization layer in the dtype it calculates in, or a constant if the layer
// has none (center or scale turned off). `shape` makes it broadcast along the right axes.
export function parameterOf(ops, variable, fallback, dtype, shape) {
    if (!variable) {
        return ops.constant(fallback, [], dtype);
    }
    return ops.reshape(inDType(ops, ops.read(variable), dtype), shape);
}
