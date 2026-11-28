// Fixed helper functions in WGSL, which a Shader adds once where it uses them: a float converted
// to a 32-bit integer as a typed array does it, max as Math.max finds it, sigmoid, and the
// rounding of quantize's codes.

// A float32 converted to a 32-bit integer as a typed array does it (ToUint32 in JavaScript):
// rounded toward zero and wrapped modulo 2^32, with NaN and infinities as 0. Below 2^31 WGSL
// converts exactly; beyond, the remainder modulo 2^32 is calculated exactly in float32 (each
// product is a power-of-two scaling, and the difference is exact by Sterbenz's lemma).
export const WRAP_TO_U32 = [
    "fn wrapToU32(x: f32) -> u32 {",
    "    if ((bitcast<u32>(x) & 0x7fffffffu) >= 0x7f800000u) {",
    "        return 0u;",
    "    }",
    "    let t = trunc(x);",
    "    if (abs(t) < 2147483648.0) {",
    "        return bitcast<u32>(i32(t));",
    "    }",
    "    return u32(t - floor(t * 2.3283064365386963e-10) * 4294967296.0);",
    "}"
].join("\n");

// The larger of two floats as Math.max finds it: NaN if either is NaN, and +0 rather than -0
// (the AND of the bits of two zeros). NaN is tested on the bits, because WGSL may assume that
// there is none, and its own max() returns the other operand.
export const MAX_F32 = [
    "fn maxF32(a: f32, b: f32) -> f32 {",
    "    let aBits = bitcast<u32>(a);",
    "    let bBits = bitcast<u32>(b);",
    "    if ((aBits & 0x7fffffffu) > 0x7f800000u) {",
    "        return a;",
    "    }",
    "    if ((bBits & 0x7fffffffu) > 0x7f800000u) {",
    "        return b;",
    "    }",
    "    if (a == b) {",
    "        return bitcast<f32>(aBits & bBits);",
    "    }",
    "    return select(a, b, b > a);",
    "}"
].join("\n");

// 1 / (1 + exp(-x)) as the decomposition of sigmoid writes it (ops/definitions/composite/softmax.js):
// with exp(-|x|), which is at most 1, so that neither branch overflows.
export const SIGMOID_F32 = [
    "fn sigmoidF32(x: f32) -> f32 {",
    "    let small = exp(-abs(x));",
    "    let sum = small + 1.0;",
    "    return select(small / sum, 1.0 / sum, x > 0.0);",
    "}"
].join("\n");

// quantize's code from the quotient x / scale, as an f32 holding an integer: rounded half to even
// (WGSL's round), saturated; NaN gives 0 (tested on the bits, because WGSL may assume that there
// is no NaN).
export const QUANTIZE_F32 = [
    "fn quantizeF32(quotient: f32, smallest: f32, largest: f32) -> f32 {",
    "    if ((bitcast<u32>(quotient) & 0x7fffffffu) > 0x7f800000u) {",
    "        return 0.0;",
    "    }",
    "    return clamp(round(quotient), smallest, largest);",
    "}"
].join("\n");
