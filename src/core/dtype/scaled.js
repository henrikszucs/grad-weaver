// Scaled weights (see docs/plans/done/2026-12-06-integer-weights.md): a variable whose dtype is a
// signed integer and whose master is a float is used as integer codes with one scale per channel
// of its last axis, and kept and trained in the float. Every read rounds it with fakeQuantize
// (ops/definitions/quantize.js); a model file holds its codes and scales.

import { getDType } from "./registry.js";

/** True for a variable, or a variable's saved form ({ dtype, masterDType }), that is a scaled weight. */
export function isScaledWeight({ dtype, masterDType }) {
    return dtype !== masterDType && getDType(dtype).kind === "int";
}

/**
 * Why values of the float dtype `values` cannot be rounded to codes of `codes` with a scale per
 * channel (a scaled weight, fakeQuantize), or null if they can: the codes are a signed integer
 * of 2 bits or more (a largest code of 1 or more), and the values a native float, which the
 * scales are kept in.
 */
export function scaledProblem(codes, values) {
    const code = getDType(codes);
    const value = getDType(values);
    if (code.kind !== "int" || !code.signed || code.bits < 2) {
        return `the codes must be of a signed integer dtype of 2 bits or more, not ${code.name}`;
    }
    if (value.kind !== "float" || value.packed) {
        return `the values must be of a native float dtype (float16, float32 or float64), not ${value.name}`;
    }
    if (value.bits === 16 && code.bits > 16) {
        return `float16 values have codes of 16 bits at most (it holds no larger code), not ${code.name}`;
    }
    return null;
}
