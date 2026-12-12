// Fixed helper functions in WGSL, which a Shader adds once where it uses them: a float converted
// to a 32-bit integer as a typed array does it, max and min as Math.max and Math.min find them,
// relu, sigmoid, tanh, and the rounding of quantize's codes.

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

// relu as the host's (x < 0 ? 0 : x): NaN and -0 kept. Decided on the bits, below 0 being the
// words above -0's up to -Infinity's: drivers make max(x, 0.0) of a float comparison, and of a
// mask of the bits by one (D3D12's do), which loses both.
export const RELU_F32 = [
    "fn reluF32(x: f32) -> f32 {",
    "    let bits = bitcast<u32>(x);",
    "    return bitcast<f32>(select(bits, 0u, bits > 0x80000000u && bits <= 0xff800000u));",
    "}"
].join("\n");

// The smaller of two floats as Math.min finds it: NaN if either is NaN, and -0 rather than +0
// (the OR of the bits of two zeros). NaN is tested on the bits, as in maxF32.
export const MIN_F32 = [
    "fn minF32(a: f32, b: f32) -> f32 {",
    "    let aBits = bitcast<u32>(a);",
    "    let bBits = bitcast<u32>(b);",
    "    if ((aBits & 0x7fffffffu) > 0x7f800000u) {",
    "        return a;",
    "    }",
    "    if ((bBits & 0x7fffffffu) > 0x7f800000u) {",
    "        return b;",
    "    }",
    "    if (a == b) {",
    "        return bitcast<f32>(aBits | bBits);",
    "    }",
    "    return select(a, b, b < a);",
    "}"
].join("\n");

// 1 / (1 + exp(-x)) as the decomposition of sigmoid writes it (ops/definitions/composite/softmax.js):
// with exp(-|x|), which is at most 1, so that neither branch overflows; NaN kept, tested on the
// bits (WGSL's exp of NaN may be anything).
export const SIGMOID_F32 = [
    "fn sigmoidF32(x: f32) -> f32 {",
    "    if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) {",
    "        return x;",
    "    }",
    "    let small = exp(-abs(x));",
    "    let sum = small + 1.0;",
    "    return select(small / sum, 1.0 / sum, x > 0.0);",
    "}"
].join("\n");

// tanh(x) to within a unit or two in the last place, as Cephes' tanhf (S. L. Moshier) calculates
// it: an odd polynomial below |x| = 0.625, 1 - 2 / (exp(2|x|) + 1) above. WGSL's own tanh is not
// used: on some GPUs it is off by a hundred units in the last place, and some calculate it
// through exp(), which overflows for large |x| and gives NaN. Beyond |x| = 15 (the bits
// 0x41700000) float32's tanh is 1 or -1 (from about 9.01 on), which takes the sign of x; below
// 2^-12 (0x39800000) it is x itself, -0 included. NaN stays NaN, tested on the bits, because
// WGSL may assume that there is none.
export const TANH_F32 = [
    "fn tanhF32(x: f32) -> f32 {",
    "    let bits = bitcast<u32>(x);",
    "    let magnitude = bits & 0x7fffffffu;",
    "    if (magnitude > 0x7f800000u || magnitude < 0x39800000u) {",
    "        return x;",
    "    }",
    "    if (magnitude > 0x41700000u) {",
    "        return bitcast<f32>((bits & 0x80000000u) | 0x3f800000u);",
    "    }",
    "    let a = bitcast<f32>(magnitude);",
    "    var t: f32;",
    "    if (a < 0.625) {",
    "        let z = a * a;",
    "        t = ((((-5.70498872745e-3 * z + 2.06390887954e-2) * z - 5.37397155531e-2) * z + 1.33314422036e-1) * z - 3.33332819422e-1) * z * a + a;",
    "    } else {",
    "        t = 1.0 - 2.0 / (exp(a + a) + 1.0);",
    "    }",
    "    return bitcast<f32>((bits & 0x80000000u) | bitcast<u32>(t));",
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
