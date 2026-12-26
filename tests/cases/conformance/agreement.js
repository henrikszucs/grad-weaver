// When a GPU's result agrees with the interpreter's in the conformance sweep (gpu.js). A GPU
// calculates float32 in float32, where the CPU sums in float64, and in its own order:
// - integers and booleans agree exactly, and so do the floats of the ops that only move or pick
//   values (EXACT), -0 included;
// - other floats where the reference has NaN must be NaN, where it has an infinity that infinity,
//   and otherwise within float32 precision: TOLERANCE relative to the larger of 1, the result,
//   and for a sum (SUMS) the sum of its terms' magnitudes and its largest input (weights of its
//   own, as resampling's, may cancel); a narrow float within a step of its own, since a float32
//   near a tie may round either way;
// - the ops whose results come through a chain of roundings of their values' dtype, a
//   recurrence's steps one after another (CHAINS), each op of which may differ by a step: of
//   values of a narrow float within CHAIN_STEPS steps of it, whatever the dtype of their result
//   (bfloat16's gradients are float32);
// - a sum whose finite terms' magnitudes pass float32's largest number may overflow on the way:
//   then any infinity or NaN agrees;
// - float32's subnormal numbers may be read and written as zero (WGSL and GLSL allow it): a value
//   also agrees where it is ±0 for a subnormal one or a subnormal one for ±0 (which a GPU
//   compares as equal: its maximum may pick either), or agrees with the reference run on the
//   inputs with their subnormal numbers flushed to zero;
// - so may float64's, where the device does not promise to keep them (Vulkan's
//   shaderDenormPreserveFloat64, which lavapipe lacks: Mesa 25.0 kept them, Mesa 26.2 flushes
//   them): a value also agrees with the reference run on the inputs with float64's subnormal
//   numbers flushed to zero (flushedWide(); gpu.js asks the device's target);
// - an element-wise op that calculates in floats rounds a 32-bit integer operand to float32 first
//   (docs/architecture/webgpu.md): a value also agrees with the reference run on such operands
//   fed as float32 (gpu.js makes both references).
// "webgl" promises less (GLSL ES 1.00 sees no bits, docs/architecture/webgl.md): neither NaN and
// infinities nor -0 (PROMISES). Its cases are fed no NaN or infinities, any value agrees where the
// reference has one, and 0 agrees with -0. Free of Node.

import { getDType } from "../../../src/core/dtype/index.js";
import { stepOf } from "../webgpu/checks.js";

const TOLERANCE = 1e-5;
const SMALLEST_NORMAL = 2 ** -126;
const SMALLEST_NORMAL_64 = 2 ** -1022;
const LARGEST = 3.4028234663852886e38;

// The ops whose float results are the values of their inputs, moved or picked.
export const EXACT = new Set([
    "reshape", "transpose", "broadcastTo", "concat", "slice", "flip", "roll", "tile", "repeat", "stack",
    "pad", "spaceToDepth", "depthToSpace", "stopGradient", "gather", "indexSelect", "indexMax", "takeAlong", "sort", "topK", "oneHot", "select",
    "maximum", "minimum", "neg", "abs", "relu", "reduceMax", "reduceMin", "maxPool", "floor", "ceil", "round"
]);

// The ops whose results are sums of many terms.
export const SUMS = new Set([
    "matmul", "matmulTransposed", "dense", "einsum", "conv2d", "conv2dBias", "conv2dTranspose", "conv2dKernelGradient",
    "conv3d", "conv3dTranspose", "conv3dKernelGradient", "avgPool", "maxPoolGrad", "resample", "resize", "reduceSum",
    "reduceMean", "variance", "logSumExp", "cumulativeSum", "scatterAdd", "indexAdd", "addAlong", "quantizedMatmul",
    "dequantizedMatmul", "dequantizedDense",
    "attention", "attentionGrad", "attentionDropout", "attentionDropoutGrad", "normalize", "normalizeWith", "normalizeGrad", "softmax", "logSoftmax"
]);

// The ops whose results come through a chain of roundings of their values' dtype, and how many
// steps of a narrow one they may differ by (the cases' recurrences on "webgpu" differed by up to
// 5 of float16's, a GRU's gradient of 3 steps).
export const CHAINS = new Set(["lstm", "gru", "lstmGrad", "gruGrad"]);
const CHAIN_STEPS = 8;

// What a backend promises beyond float32 precision: NaN and infinities (`specials`), and -0.
export const PROMISES = {
    "webgpu": { "specials": true, "signedZeros": true },
    "vulkan": { "specials": true, "signedZeros": true },
    "cuda": { "specials": true, "signedZeros": true },
    "webgl2": { "specials": true, "signedZeros": true },
    "webgl": { "specials": false, "signedZeros": false }
};

const subnormal = (value) => value !== 0 && Math.abs(value) < SMALLEST_NORMAL;
// Values that a GPU may take for one another: a subnormal number and another or ±0.
const tiny = (value) => Math.abs(value) < SMALLEST_NORMAL;

// Values with float64's subnormal numbers flushed to zero, keeping their signs (no value of a
// narrower float is so small).
export function flushedWide(values) {
    return values.map((value) => (value !== 0 && Math.abs(value) < SMALLEST_NORMAL_64 ? (value < 0 ? -0 : 0) : value));
}

// Values with float32's subnormal numbers flushed to zero, keeping their signs.
export function flushed(values) {
    return values.map((value) => (subnormal(value) ? (value < 0 ? -0 : 0) : value));
}

// The relative tolerance of a float dtype's results.
function toleranceOf(dtype) {
    return dtype === "float32" || dtype === "float64" ? TOLERANCE : Math.max(TOLERANCE, stepOf(dtype));
}

// The relative tolerance of `op`'s results of `dtype`, from values of `values` (CHAINS).
function toleranceFor(op, dtype, values) {
    const own = toleranceOf(dtype);
    return CHAINS.has(op) && toleranceOf(values) > TOLERANCE ? Math.max(own, CHAIN_STEPS * toleranceOf(values)) : own;
}

// True if `a` agrees with the reference's `e`, where `scale` is the magnitude a sum's error
// grows with; under `promise` (PROMISES).
function close(a, e, exact, tolerance, scale, promise) {
    if (Object.is(a, e) || (Number.isNaN(a) && Number.isNaN(e)) || (!promise.signedZeros && a === e)) {
        return true;
    }
    if (!promise.specials && !Number.isFinite(e)) {
        return true;
    }
    if (exact || !Number.isFinite(e) || !Number.isFinite(a)) {
        return false;
    }
    return Math.abs(a - e) <= tolerance * Math.max(1, Math.abs(e), scale);
}

/**
 * The index of the first value of `actual` (a device's result of `op` in `dtype`) that does not
 * agree with `expected` (the interpreter's), or -1. `references`: others that a value may agree
 * with instead (on flushed inputs, where they had subnormal numbers, and on 32-bit integer
 * operands rounded to float32); `magnitudes`: for a sum, the reference on the
 * inputs' absolute values, their infinities and NaN as 0, else null; `largest`, for a sum, its
 * largest finite input; `promise`, the backend's (PROMISES); `values`, the dtype of the case's
 * values, where it is not the result's.
 */
export function firstDisagreement(op, dtype, actual, expected, { references, magnitudes, largest, promise, values = dtype }) {
    const { kind } = getDType(dtype);
    const exact = kind !== "float" || EXACT.has(op);
    const tolerance = exact ? 0 : toleranceFor(op, dtype, values);
    for (let i = 0; i < expected.length; i++) {
        const a = actual[i];
        const scale = magnitudes === null ? 0 : Math.max(Math.abs(magnitudes[i]), largest);
        if (close(a, expected[i], exact, tolerance, scale, promise)) {
            continue;
        }
        if (references.some((reference) => close(a, reference[i], exact, tolerance, scale, promise))) {
            continue;
        }
        const e = expected[i];
        if (kind === "float" && tiny(a) && tiny(e) && (subnormal(a) || subnormal(e) || references.some((reference) => subnormal(reference[i])))) {
            continue;
        }
        if (kind === "float" && !exact && scale > LARGEST && !Number.isFinite(a)) {
            continue;
        }
        return i;
    }
    return -1;
}
