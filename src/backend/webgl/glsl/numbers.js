// Helper functions for numbers of every dtype, in GLSL ES 3.00 (key 2) and 1.00 (key 1), which
// functions.js adds to the others: exact powers of two, rounding half to even (GLSL ES 1.00 has
// no roundEven()), the conversions of a float to an integer as the host makes them (castValues()
// in core/dtype/values.js), and quantize's codes. GLSL ES 1.00 has no integers: there they are
// whole floats.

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
    // Infinity: GLSL has no literal for it.
    "infinity": {
        "2": "float infinity() {\n    return uintBitsToFloat(0x7f800000u);\n}",
        "1": "float infinity() {\n    return exp(1000.0);\n}"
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
    // to an integer dtype.
    "truncToWhole": {
        "1": [
            "float truncToWhole(float x) {",
            "    if (!(abs(x) <= 3.4028234663852886e38)) {",
            "        return 0.0;",
            "    }",
            "    return x < 0.0 ? ceil(x) : floor(x);",
            "}"
        ].join("\n")
    },
    // GLSL ES 1.00: as clampToInt(), in floats.
    "clampToWhole": {
        "needs": ["roundEvenF"],
        "1": [
            "float clampToWhole(float x, float lo, float hi) {",
            "    if (x != x) {",
            "        return 0.0;",
            "    }",
            "    return clamp(roundEvenF(clamp(x, lo - 1.0, hi + 1.0)), lo, hi);",
            "}"
        ].join("\n")
    },
    // quantize's code from the quotient x / scale, as a float holding a whole number: rounded
    // half to even, saturated; NaN gives 0 (QUANTIZE_F32 of webgpu/wgsl/functions.js).
    "quantizeF32": {
        "needs": ["roundEvenF"],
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
            "    if (quotient != quotient) {",
            "        return 0.0;",
            "    }",
            "    return roundEvenF(clamp(quotient, smallest, largest));",
            "}"
        ].join("\n")
    }
};
