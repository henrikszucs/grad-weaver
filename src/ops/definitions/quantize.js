// Scaled quantization, symmetric (see "Scaled quantization" in
// docs/plans/2026-11-27-core-architecture.md): a real value is stored as an integer code and a
// scale, and stands for scale * code. The scale is an ordinary tensor that broadcasts to the codes:
// one number per tensor, or one per channel. There are no zero points: weights are quantized
// symmetrically.

import { getDType, integerRange, promote, scaledProblem } from "../../core/dtype/index.js";
import { broadcastsTo, formatShape } from "../../core/graph/shape.js";
import { defineOp, getOp } from "../registry.js";

function requireKind(dtype, kind, what) {
    if (getDType(dtype).kind !== kind) {
        throw new TypeError(`${what} must be of ${kind === "int" ? "an integer" : "a float"} dtype, not ${dtype}.`);
    }
}

// A scale broadcasts to `shape`.
function requireScale(op, scale, shape, name = "the scale") {
    if (!broadcastsTo(scale, shape)) {
        throw new RangeError(`${op}: ${name}, ${formatShape(scale)}, does not broadcast to ${formatShape(shape)}.`);
    }
}

/**
 * The codes of x: x / scale, calculated as kernels calculate the dtype x and scale promote to
 * (float32 for float32 and for packed floats, float16 for float16), rounded to the nearest
 * integer (halfway cases to the even one), and saturated to the range of `dtype`, an integer
 * dtype. NaN gives 0. Codes are integers, so no gradient flows through them (training through
 * quantization takes a straight-through op: fakeQuantize, below).
 */
defineOp({
    "name": "quantize",
    "inputs": ["x", "scale"],
    "attrs": { "dtype": { "type": "dtype" } },
    "args": ["dtype"],
    "elementwise": true,
    "shape": ([x, scale]) => {
        requireScale("quantize", scale, x);
        return x;
    },
    "dtype": ([x, scale], { dtype }) => {
        requireKind(x, "float", "quantize: x");
        requireKind(scale, "float", "quantize: the scale");
        requireKind(dtype, "int", "quantize: the codes");
        return dtype;
    },
    "grad": () => [null, null]
});

// The largest finite value of each native float, by bits.
const LARGEST_FINITE = { "16": 65504, "32": 3.4028234663852886e38, "64": Number.MAX_VALUE };

/**
 * The values that x's codes stand for, with one scale per channel of x's last axis: what a scaled
 * weight (core/dtype/scaled.js) calculates with while its float master trains. The scale is the
 * largest magnitude over the other axes, NaN left out, over the largest code (127 for int8, 7 for
 * int4), in x's dtype, or 1 where that is not a positive finite number; the result is the
 * dequantize of x's quantize with it. That is the arithmetic of a quantized export
 * (quantizeValues() in model/quantize.js), so a model file holds the values that the model
 * trained with. Composite; the gradient passes straight through, as a cast's does: the scale is
 * a statistic of x and is not differentiated, and with the largest magnitude as the scale no
 * value lies outside the codes' range.
 */
defineOp({
    "name": "fakeQuantize",
    "inputs": ["x"],
    "attrs": { "dtype": { "type": "dtype" } },
    "args": ["dtype"],
    "shape": ([x]) => {
        if (x.length < 2) {
            throw new RangeError(`fakeQuantize: x must have two dimensions or more, for a scale per channel of its last axis, but has shape ${formatShape(x)}.`);
        }
        return x;
    },
    "dtype": ([x], { dtype }) => {
        const problem = scaledProblem(dtype, x);
        if (problem !== null) {
            throw new TypeError(`fakeQuantize: ${problem}.`);
        }
        return x;
    },
    "decompose": (ops, [x], { dtype }) => {
        const magnitude = ops.abs(x);
        // NaN is left out: every comparison with it is false, so it counts as 0.
        const largest = ops.reduceMax(ops.select(ops.greater(magnitude, 0), magnitude, 0), x.shape.slice(0, -1).map((_, axis) => axis));
        const quotient = ops.div(largest, integerRange(dtype).largest);
        // 1 for a channel of zeros (or of values too small to divide) and for one with an infinity.
        const finite = ops.select(ops.greater(quotient, LARGEST_FINITE[getDType(x.dtype).bits]), 1, quotient);
        const scale = ops.select(ops.greater(finite, 0), finite, 1);
        return ops.dequantize(ops.quantize(x, scale, dtype), scale);
    },
    "grad": (ops, inputs, outputs, [g]) => [g]
});

// scale * codes, in the scale's dtype: the values that codes stand for.
defineOp({
    "name": "dequantize",
    "inputs": ["codes", "scale"],
    "shape": ([codes, scale]) => {
        requireScale("dequantize", scale, codes);
        return codes;
    },
    "dtype": ([codes, scale]) => {
        requireKind(codes, "int", "dequantize: the codes");
        requireKind(scale, "float", "dequantize: the scale");
        return promote(scale, scale);
    },
    "decompose": (ops, [codes, scale]) => ops.mul(ops.cast(codes, scale.dtype), scale),
    // Its kernels take integer codes and a scale of the result's dtype.
    "kernelInputs": ([codes, scale], output) => getDType(codes).kind === "int" && scale === output
});

/**
 * The product of two quantized matrices: a [rows, inner] and b [inner, columns] are codes, with
 * aScale one per row (or one in all) and bScale one per column (or one in all). The codes are
 * multiplied and added up as int32, which is exact (and wraps as int32 does beyond 2^31), then
 * the sum is converted to the scales' dtype and multiplied by aScale, then by bScale. The first
 * integer op: a kernel calculates it on integers.
 */
defineOp({
    "name": "quantizedMatmul",
    "inputs": ["a", "aScale", "b", "bScale"],
    "shape": ([a, aScale, b, bScale]) => {
        if (a.length !== 2 || b.length !== 2) {
            throw new RangeError(`quantizedMatmul takes two matrices, but got shapes ${formatShape(a)} and ${formatShape(b)}.`);
        }
        const product = getOp("matmul").shape([a, b], {});
        requireScale("quantizedMatmul", aScale, [product[0], 1], "the scale of a");
        requireScale("quantizedMatmul", bScale, [1, product[1]], "the scale of b");
        return product;
    },
    "dtype": ([a, aScale, b, bScale]) => {
        requireKind(a, "int", "quantizedMatmul: a");
        requireKind(b, "int", "quantizedMatmul: b");
        requireKind(aScale, "float", "quantizedMatmul: the scale of a");
        if (bScale !== aScale) {
            throw new TypeError(`quantizedMatmul takes scales of one dtype, but got ${aScale} and ${bScale}.`);
        }
        return aScale;
    },
    "decompose": (ops, [a, aScale, b, bScale]) => {
        const sums = ops.matmul(ops.cast(a, "int32"), ops.cast(b, "int32"));
        return ops.mul(ops.mul(ops.cast(sums, aScale.dtype), aScale), bScale);
    },
    "kernelInputs": ([a, aScale, b, bScale], output) => getDType(a).kind === "int" && getDType(b).kind === "int" && aScale === output && bScale === output
});
