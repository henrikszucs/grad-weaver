// What op definitions share: shape and dtype rules, checks of axes and indices, and helpers of
// gradients and decompositions.

import { getDType, promote } from "../../core/dtype/index.js";
import { isBatch } from "../../core/graph/batch.js";
import { broadcastShapes, formatShape, normalizeAxes, normalizeAxis, sameShape } from "../../core/graph/shape.js";

// The shape rule of an op whose result has the shape of its input.
export const inputShape = ([x]) => x;

// The shape rule of an op of two inputs that broadcast together (NumPy's rules).
export const broadcast = ([a, b]) => broadcastShapes(a, b);

// Result of arithmetic on two dtypes. Arithmetic on booleans counts them, so it gives int32.
export function arithmetic(a, b) {
    const promoted = promote(a, b);
    return promoted === "bool" ? "int32" : promoted;
}

/**
 * The gradient `g` of a product (matmul, a convolution) whose result is `output`, as its gradient
 * products take it: where the result is float16 or bfloat16, rounded to that dtype, so that they
 * calculate in 16 bits too, as PyTorch's autocast has them (decision 6 of
 * docs/plans/done/2026-12-16-faster-than-pytorch.md); autodiff keeps a bfloat16 value's gradient in
 * float32 (core/compiler/autodiff.js).
 */
export function productGradient(ops, g, output) {
    const dtype = getDType(output.dtype).name;
    return (dtype === "float16" || dtype === "bfloat16") && getDType(g.dtype).name !== dtype ? ops.cast(g, dtype) : g;
}

// The dtype rule of arithmetic on one input: its dtype, but int32 for bools, which it counts.
export const arithmeticOf = ([x]) => arithmetic(x, x);

// Result of an op that only makes sense on real numbers (sqrt, exp, log, division, mean).
export function real(dtype) {
    return getDType(dtype).kind === "float" ? dtype : "float32";
}

// The dtype rule of such an op of one input: its dtype if a float, else float32.
export const realOf = ([x]) => real(x);

// `value` in `dtype`, cast only where its dtype differs: a decomposition's result in the op's
// dtype (next to a packed float the constants are float32, and so is the result, rounded to the
// op's dtype once).
export function inDType(ops, value, dtype) {
    return value.dtype === dtype ? value : ops.cast(value, dtype);
}

// x in the dtype an op on real numbers calculates in: its own if it is a float, float32 for
// integers and bools.
export const asReal = (ops, x) => inDType(ops, x, real(x.dtype));

// Zeros of `shape` (which may hold the batch dimension) and `dtype`: a scalar, broadcast.
export const zerosOf = (ops, shape, dtype) => ops.broadcastTo(ops.constant(0, [], dtype), shape);

// v with `before` and `after` elements of `value` (in v's dtype) around `axis`, joined along it:
// the block before, v, the block after.
export function filled(ops, v, axis, before, after, value) {
    if (before === 0 && after === 0) {
        return v;
    }
    const along = normalizeAxis(axis, v.shape.length);
    const block = (count) => ops.broadcastTo(ops.constant(value, [], v.dtype), v.shape.map((size, at) => (at === along ? count : size)));
    return ops.concat([...(before > 0 ? [block(before)] : []), v, ...(after > 0 ? [block(after)] : [])], axis);
}

// Checks that `op` takes integer indices: the dtype of its indices.
export function requireIndices(dtype, op) {
    if (getDType(dtype).kind !== "int") {
        throw new TypeError(`${op} needs integer indices, not ${dtype}.`);
    }
}

// An axis of a shape, normalized, which must not be the batch dimension: `op` cannot `verb` it
// ("pick along", "cut", ...).
export function ownAxis(shape, axis, op, verb) {
    const along = normalizeAxis(axis, shape.length);
    if (isBatch(shape[along])) {
        throw new RangeError(`${op} cannot ${verb} the batch dimension (axis ${axis} of ${formatShape(shape)}).`);
    }
    return along;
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
 * (its size is only known when the graph runs). The tensor is of `dtype`, or of float32 where
 * that is a narrower float, which could not hold the count (float16 ends at 65,504): as a plain
 * number becomes a constant of the dtype that holds it.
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
    const { kind, bits } = getDType(dtype);
    return batchAxis < 0 ? count : ops.mul(ops.cast(ops.dim(x, batchAxis), kind === "float" && bits < 32 ? "float32" : dtype), count);
}
