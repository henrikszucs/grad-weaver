// Helper functions for numbers of every dtype, in GLSL ES 3.00 (key 2) and 1.00 (key 1), which
// functions.js adds to the others: exact powers of two, rounding half to even (GLSL ES 1.00 has
// no roundEven()), the conversions of a float to an integer as the host makes them (castValues()
// in core/dtype/values.js), and quantize's codes. GLSL ES 1.00 has no integers: there they are
// whole floats.

import { literal } from "../../gpu/math.js";

// The largest float32: only an infinity is above it.
export const LARGEST_F32 = 3.4028234663852886e38;
const LARGEST = literal(LARGEST_F32);

export const NUMBERS = {
    // 2^e, exact, for whole e from -126 to 127: from the bits in GLSL ES 3.00; by squaring in
    // 1.00, since exp2() need not be exact.
    "pow2": {
        "2": "float pow2(int e) {\n    return uintBitsToFloat(uint(e + 127) << 23);\n}",
        "1": [
            "float pow2(float e) {",
            "    float n = abs(e);",
            "    float base = e < 0.0 ? 0.5 : 2.0;",
            "    float p = 1.0;",
            "    for (float bit = 0.0; bit < 7.0; bit += 1.0) {",
            "        float h = floor(n * 0.5);",
            "        if (n - 2.0 * h > 0.5) {",
            "            p *= base;",
            "        }",
            "        base *= base;",
            "        n = h;",
            "    }",
            "    return p;",
            "}"
        ].join("\n")
    },
    // x * 2^e, exact where the result is a normal float32.
    "scaled": {
        "needs": ["pow2"],
        "2": "float scaled(float x, int e) {\n    return x * pow2(e);\n}",
        "1": "float scaled(float x, float e) {\n    return x * pow2(e);\n}"
    },
    // The nearest whole number, halfway cases to the even one (as roundHalfEven() of
    // core/packed/integer.js): exact for every float, since x - floor(x) is.
    "roundEvenF": {
        "1": [
            "float roundEvenF(float x) {",
            "    float r = floor(x);",
            "    float f = x - r;",
            "    if (f > 0.5 || (f == 0.5 && r - 2.0 * floor(r * 0.5) != 0.0)) {",
            "        r += 1.0;",
            "    }",
            "    return r;",
            "}"
        ].join("\n")
    },
    // An int as the nearest float, as the host converts it: its two 16-bit halves convert
    // exactly, and their sum is rounded once. The high half comes from the bits as a uint,
    // because some drivers shift a negative int right as a uint (ANGLE on Direct3D 11, AMD).
    "intToFloat": {
        "2": [
            "float intToFloat(int x) {",
            "    uint bits = uint(x);",
            "    float high = float(bits >> 16u);",
            "    return (bits >= 0x80000000u ? high - 65536.0 : high) * 65536.0 + float(bits & 65535u);",
            "}"
        ].join("\n")
    },
    // Infinity: GLSL has no literal for it. GLSL ES 1.00 makes it from an overflow while the shader
    // runs, of a value the compiler cannot know: some compilers (ANGLE on Direct3D 11) saturate
    // an overflow that they calculate themselves, exp(1000.0) or 1e38 * 1e38, to the largest float.
    "infinity": {
        "2": "float infinity() {\n    return uintBitsToFloat(0x7f800000u);\n}",
        "1": "float infinity() {\n    return max(gl_FragCoord.x, 2.0) * 1e38 * 1e38;\n}"
    },
    // A float32 converted to a 32-bit integer as a typed array does it (ToUint32): rounded toward
    // zero and wrapped modulo 2^32, NaN and infinities as 0 (WRAP_TO_U32 of webgpu/wgsl/functions.js).
    "wrapToU32": {
        "2": [
            "uint wrapToU32(float x) {",
            "    if ((floatBitsToUint(x) & 0x7fffffffu) >= 0x7f800000u) {",
            "        return 0u;",
            "    }",
            "    float t = trunc(x);",
            "    if (abs(t) < 2147483648.0) {",
            "        return uint(int(t));",
            "    }",
            "    return uint(t - floor(t * 2.3283064365386963e-10) * 4294967296.0);",
            "}"
        ].join("\n")
    },
    // A float32 as a packed integer from lo to hi: rounded half to even and saturated, NaN as 0
    // (integerCodec() of core/packed/integer.js). Clamped as a float first, since int() of a
    // float beyond int's range is undefined.
    "clampToInt": {
        "2": [
            "int clampToInt(float x, int lo, int hi) {",
            "    if ((floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u) {",
            "        return 0;",
            "    }",
            "    return clamp(int(clamp(roundEven(x), -2147483648.0, 2147483520.0)), lo, hi);",
            "}"
        ].join("\n")
    },
    // GLSL ES 1.00: a float32 rounded toward zero, NaN and infinities as 0, before it is wrapped
    // to an integer dtype. NaN seen by isNaNF(): a compiler that assumes there is none could make
    // !(abs(x) <= largest) false for it.
    "truncToWhole": {
        "needs": ["isNaNF"],
        "1": [
            "float truncToWhole(float x) {",
            `    if (isNaNF(x) || abs(x) > ${LARGEST}) {`,
            "        return 0.0;",
            "    }",
            "    return x < 0.0 ? ceil(x) : floor(x);",
            "}"
        ].join("\n")
    },
    // GLSL ES 1.00: whether x is NaN, where the GPU keeps it (no bits to see). Not x != x, which a
    // compiler that assumes there is no NaN can make false (ANGLE's on Direct3D 11 does, for the
    // result of a function): x times a 1 that it cannot know (twice the fraction of the pixel's
    // centre, or 1 if more), unequal to x. Not x plus a 0 that it cannot know, which Mesa's
    // compiler made that 0 unequal to 0 (its x + b != x is b != 0), so that Firefox on Linux
    // (llvmpipe) lost NaN; and not x times twice the fraction alone, which Direct3D's compiler took
    // for (x times the fraction) times 2, whose x / 2 its GPU flushes to 0 below 2^-125.
    "isNaNF": {
        "1": "bool isNaNF(float x) {\n    return x * max(2.0 * fract(gl_FragCoord.x), 1.0) != x;\n}"
    },
    // GLSL ES 1.00: as clampToInt(), in floats.
    "clampToWhole": {
        "needs": ["roundEvenF", "isNaNF"],
        "1": [
            "float clampToWhole(float x, float lo, float hi) {",
            "    if (isNaNF(x)) {",
            "        return 0.0;",
            "    }",
            "    return clamp(roundEvenF(clamp(x, lo - 1.0, hi + 1.0)), lo, hi);",
            "}"
        ].join("\n")
    },
    // quantize's code from the quotient x / scale, as a float holding a whole number: rounded
    // half to even, saturated; NaN gives 0 (QUANTIZE_F32 of webgpu/wgsl/functions.js), seen on the
    // bits in GLSL ES 3.00 and by isNaNF() in 1.00 (not quotient != quotient, which ANGLE folds).
    "quantizeF32": {
        "needs": ["roundEvenF", "isNaNF"],
        "2": [
            "float quantizeF32(float quotient, float smallest, float largest) {",
            "    if ((floatBitsToUint(quotient) & 0x7fffffffu) > 0x7f800000u) {",
            "        return 0.0;",
            "    }",
            "    return clamp(roundEven(quotient), smallest, largest);",
            "}"
        ].join("\n"),
        "1": [
            "float quantizeF32(float quotient, float smallest, float largest) {",
            "    if (isNaNF(quotient)) {",
            "        return 0.0;",
            "    }",
            "    return roundEvenF(clamp(quotient, smallest, largest));",
            "}"
        ].join("\n")
    },
    // GLSL ES 1.00, texels of bytes (device/textures.js): the float32 whose four bytes an RGBA8
    // texel holds, least significant in red. Each channel is k / 255, which floor(c * 255 + 0.5)
    // turns back into k; the float is built with one exact power of two. (Never two in a row:
    // compilers fold x * 2^a * 2^b into x * 2^(a + b), which can overflow; ANGLE's does.)
    "decodeFloat": {
        "needs": ["scaled", "infinity", "notANumber"],
        "1": [
            "float decodeFloat(vec4 texel) {",
            "    vec4 b = floor(texel * 255.0 + 0.5);",
            "    float exponent = mod(b.a, 128.0) * 2.0 + floor(b.b / 128.0);",
            "    float mantissa = mod(b.b, 128.0) * 65536.0 + b.g * 256.0 + b.r;",
            "    float sign = b.a >= 128.0 ? -1.0 : 1.0;",
            "    if (exponent == 255.0) {",
            "        return mantissa == 0.0 ? sign * infinity() : notANumber();",
            "    }",
            "    if (exponent == 0.0) {",
            // A subnormal, mantissa * 2^-149, where the GPU keeps them; 0 and -0.
            "        return sign * (mantissa * 1.1920928955078125e-7) * 1.1754943508222875e-38;",
            "    }",
            "    return sign * scaled(1.0 + mantissa * 1.1920928955078125e-7, exponent - 127.0);",
            "}"
        ].join("\n")
    },
    // GLSL ES 1.00: the RGBA8 texel of a float32's four bytes, as decodeFloat() reads them. The
    // exponent e comes from log2(), corrected with exact powers of two; the mantissa is
    // (a - 2^e) * 2^(23 - e), exact (a - 2^e by Sterbenz's lemma), with a and e moved up by 64
    // for the smallest numbers, whose 2^(23 - e) is beyond float32. A subnormal's is
    // ((a + 2^-126) * 2^126 - 1) * 2^23, exact the same way. Each channel is written as (k + 0.25) / 255, which a GPU
    // that rounds to nearest and one that rounds down both store as k. NaN (where the GPU keeps
    // it) becomes the bits 0x7fc00000; -0 is told by 1 / x.
    "encodeFloat": {
        "needs": ["scaled", "isNaNF"],
        "1": [
            "vec4 encodeFloat(float x) {",
            "    if (isNaNF(x)) {",
            "        return vec4(0.25, 0.25, 192.25, 127.25) / 255.0;",
            "    }",
            "    float sign = (x < 0.0 || (x == 0.0 && 1.0 / x < 0.0)) ? 128.0 : 0.0;",
            "    float a = abs(x);",
            `    if (a > ${LARGEST}) {`,
            "        return vec4(0.25, 0.25, 128.25, sign + 127.25) / 255.0;",
            "    }",
            "    float biased = 0.0;",
            "    float mantissa = 0.0;",
            "    if (a >= 1.1754943508222875e-38) {",
            "        float e = clamp(floor(log2(a)), -126.0, 127.0);",
            "        if (pow2(e) > a) {",
            "            e -= 1.0;",
            "        } else if (e < 127.0 && pow2(e + 1.0) <= a) {",
            "            e += 1.0;",
            "        }",
            "        biased = e + 127.0;",
            "        if (e < -64.0) {",
            "            a *= 18446744073709551616.0;",
            "            e += 64.0;",
            "        }",
            "        mantissa = scaled(a - pow2(e), 23.0 - e);",
            "    } else {",
            "        mantissa = ((a + 1.1754943508222875e-38) * 8.507059173023462e37 - 1.0) * 8388608.0;",
            "    }",
            "    float high = floor(mantissa / 65536.0);",
            "    float middle = floor((mantissa - high * 65536.0) / 256.0);",
            "    float low = mantissa - high * 65536.0 - middle * 256.0;",
            "    return (vec4(low, middle, high + mod(biased, 2.0) * 128.0, floor(biased / 2.0) + sign) + 0.25) / 255.0;",
            "}"
        ].join("\n")
    }
};
