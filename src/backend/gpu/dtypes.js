// What the GPU backends share of how they hold a dtype (webgpu/dtypes.js, webgl/dtypes.js):
// how a result is rounded to the dtype's values, roundingOf(), and the work of a saturating
// integer whose exact result can overflow on the way, overflows(), which the backends leave to
// the host. Each backend maps a dtype to its own storage and arithmetic. How narrow floats and
// codebooks round is in formats.js.

import { codebookRounding, FLOAT16, floatFormat } from "./formats.js";

// The most levels of a codebook a GPU holds.
const CODEBOOK_LEVELS = 256;

// Where packed integers are calculated in 32-bit integers ("webgpu", "webgl2"), a sum or
// difference of two cannot overflow with up to 30 bits, a product only with up to 15.
const PACKED_INT_PRODUCT_BITS = 15;

// The ops whose results are long sums of products or values.
export const LONG_SUMS = new Set(["matmul", "matmulTransposed", "reduceSum", "cumulativeSum", "conv2d", "conv2dTranspose", "conv2dKernelGradient", "scatterAdd", "indexAdd", "addAlong", "resample"]);

/**
 * How a GPU rounds a result to the values of `dtype` (resolved: getDType()), holding packed
 * integers of up to `packedIntBits` bits:
 * - null for a dtype it calculates in natively: float32, int32, uint32 and bool;
 * - { kind: "wrap", bits, signed } for the 8- and 16-bit integers, whose results wrap;
 * - { kind: "float", ...format } for float16 and the packed floats that float32 holds, rounded
 *   half to even with the format's rules (formats.js);
 * - { kind: "table", levels, thresholds, ... } for a codebook of up to 256 levels;
 * - { kind: "clamp", min, max, bits, signed } for a packed integer, whose results saturate;
 * - undefined for what no GPU type holds exactly: float64, wider packed integers, packed floats
 *   wider than float32 and larger codebooks, which only the host holds.
 */
export function roundingOf(dtype, packedIntBits) {
    switch (dtype.name) {
        case "float32":
        case "int32":
        case "uint32":
        case "bool":
            return null;
        case "int8":
        case "int16":
        case "uint8":
        case "uint16":
            return { "kind": "wrap", "bits": dtype.bits, "signed": dtype.signed };
        case "float16":
            return { "kind": "float", ...FLOAT16 };
        default:
    }
    if (!dtype.packed) {
        return undefined;   // float64
    }
    if (dtype.levels) {
        return dtype.levels.length > CODEBOOK_LEVELS ? undefined : { "kind": "table", ...codebookRounding(dtype) };
    }
    if (dtype.kind === "int") {
        if (dtype.bits > packedIntBits) {
            return undefined;
        }
        const count = 2 ** dtype.bits;
        const [min, max] = dtype.signed ? [-count / 2, count / 2 - 1] : [0, count - 1];
        return { "kind": "clamp", min, max, "bits": dtype.bits, "signed": dtype.signed };
    }
    return dtype.widen === "float32" ? { "kind": "float", ...floatFormat(dtype) } : undefined;
}

/**
 * True where the exact result of `op` on values rounded as `rounding` says (roundingOf()) can
 * overflow a 32-bit integer on the way, on a GPU that calculates packed integers in them: a
 * saturating integer's long sum (LONG_SUMS: a product, a reduction's or a convolution's sum,
 * scatterAdd, indexAdd, resample's transpose) can wrap where the host saturates, and so can a
 * product of wide ones. Such work runs on the host.
 */
export function overflows(op, rounding) {
    return rounding?.kind === "clamp" && (LONG_SUMS.has(op) || (op === "mul" && rounding.bits > PACKED_INT_PRODUCT_BITS));
}
