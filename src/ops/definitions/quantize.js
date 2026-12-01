// Scaled quantization, symmetric (see "Scaled quantization" in
// docs/plans/2026-11-27-core-architecture.md): a real value is stored as an integer code and a
// scale, and stands for scale * code. The scale is an ordinary tensor that broadcasts to the codes:
// one number per tensor, or one per channel. There are no zero points: weights are quantized
// symmetrically.

import { getDType, promote } from "../../core/dtype/index.js";
import { broadcastShapes, formatShape, sameShape } from "../../core/graph/shape.js";
import { defineOp, getOp } from "../registry.js";

function requireKind(dtype, kind, what) {
    if (getDType(dtype).kind !== kind) {
        throw new TypeError(`${what} must be of ${kind === "int" ? "an integer" : "a float"} dtype, not ${dtype}.`);
    }
}

// A scale broadcasts to `shape`.
function requireScale(op, scale, shape, name = "the scale") {
    let fits;
    try {
        fits = sameShape(broadcastShapes(shape, scale), shape);
    } catch {
        fits = false;
    }
    if (!fits) {
        throw new RangeError(`${op}: ${name}, ${formatShape(scale)}, does not broadcast to ${formatShape(shape)}.`);
    }
}

/**
 * The codes of x: x / scale, calculated as kernels calculate the dtype x and scale promote to
 * (float32 for float32 and for packed floats, float16 for float16), rounded to the nearest
 * integer (halfway cases to the even one), and saturated to the range of `dtype`, an integer
 * dtype. NaN gives 0. Codes are integers, so no gradient flows through them (training through
 * quantization would need a straight-through op).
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
