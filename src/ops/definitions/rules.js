// Dtype rules and gradient helpers shared by op definitions.

import { getDType, promote } from "../../core/dtype/index.js";
import { isBatch } from "../../core/graph/batch.js";
import { normalizeAxes, sameShape } from "../../core/graph/shape.js";

// Result of arithmetic on two dtypes. Arithmetic on booleans counts them, so it gives int32.
export function arithmetic(a, b) {
    const promoted = promote(a, b);
    return promoted === "bool" ? "int32" : promoted;
}

// Result of an op that only makes sense on real numbers (sqrt, exp, log, division, mean).
export function real(dtype) {
    return getDType(dtype).kind === "float" ? dtype : "float32";
}

// The dtype rule of a logical op (logicalAnd, ...), whose inputs must be bools: "bool".
export function logicalOf(name) {
    return (dtypes) => {
        if (!dtypes.every((dtype) => dtype === "bool")) {
            throw new TypeError(`The inputs of "${name}" must be bool, but they are ${dtypes.join(", ")}: compare or cast them first.`);
        }
        return "bool";
    };
}

/**
 * Undoes broadcasting for a gradient. An input of shape `shape` was broadcast to the shape of
 * `gradient`; every element of the input fed several elements of the result, so their
 * gradients are added up.
 */
export function unbroadcast(ops, gradient, shape) {
    const from = gradient.shape;
    if (sameShape(from, shape)) {
        return gradient;
    }
    const lead = from.length - shape.length;
    const axes = [];
    from.forEach((dimension, axis) => {
        if (axis < lead || (shape[axis - lead] === 1 && dimension !== 1)) {
            axes.push(axis);
        }
    });
    const summed = axes.length > 0 ? ops.reduceSum(gradient, axes, true) : gradient;
    return sameShape(summed.shape, shape) ? summed : ops.reshape(summed, [...shape]);
}

/**
 * A value of the shape of a reduction's result, reshaped as if the reduction had kept its axes
 * (with size 1). Element-wise ops with the input broadcast it from there without a copy.
 */
export function keepReduced(ops, value, x, { axes, keepDims }) {
    const reduced = normalizeAxes(axes, x.shape.length);
    const keptShape = x.shape.map((dimension, axis) => (reduced.includes(axis) ? 1 : dimension));
    return keepDims || sameShape(value.shape, keptShape) ? value : ops.reshape(value, keptShape);
}

/**
 * Spreads the gradient of a reduction back over the input: each input element gets the
 * gradient of the result element it was reduced into.
 */
export function expandReduced(ops, gradient, x, attrs) {
    const kept = keepReduced(ops, gradient, x, attrs);
    return sameShape(kept.shape, x.shape) ? kept : ops.broadcastTo(kept, [...x.shape]);
}

/**
 * The number of elements that a reduction over `axes` combines into one, as something a
 * gradient can be divided by: a plain number, or a tensor if the batch dimension is reduced
 * (its size is only known when the graph runs).
 */
export function reducedCount(ops, x, axes, dtype) {
    let count = 1;
    let batchAxis = -1;
    for (const axis of normalizeAxes(axes, x.shape.length)) {
        if (isBatch(x.shape[axis])) {
            batchAxis = axis;
        } else {
            count *= x.shape[axis];
        }
    }
    return batchAxis < 0 ? count : ops.mul(ops.cast(ops.dim(x, batchAxis), dtype), count);
}
