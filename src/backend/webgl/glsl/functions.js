// Fixed helper functions of the shaders, in GLSL ES 3.00 (key 2) and 1.00 (key 1), which a Glsl
// adds once where it uses them (Glsl.use()). GLSL ES 3.00 tests NaN on the bits, as the WGSL
// functions do (webgpu/wgsl/functions.js), because a compiler may assume that there is none.
// GLSL ES 1.00 has no way to see the bits, so its versions keep NaN only where the GPU's
// arithmetic does: the WebGL backends promise results within float32 precision, not NaN. The
// helpers for numbers of every dtype are in numbers.js, the math functions of element-wise ops in
// math.js. A function's `needs` are the others it calls, where the dialect has them.

import { MATH } from "./math.js";
import { NUMBERS } from "./numbers.js";

export const FUNCTIONS = {
    ...NUMBERS,
    ...MATH,
    // The quotient of two non-negative integers held in floats, rounded down: the float quotient,
    // which can be off by a few near a multiple (GLSL ES 1.00 promises no precision of a division,
    // and the probe allows 2^-20), corrected by the quotient of the remainder, which is small, and
    // then by one where that is off (a remainder that is a multiple). Exact below 2^24.
    // GLSL ES 1.00 only.
    "idiv": {
        "1": [
            "float idiv(float a, float b) {",
            "    float q = floor((a + 0.5) / b);",
            "    q += floor((a - q * b + 0.5) / b);",
            "    float r = a - q * b;",
            "    if (r < 0.0) {",
            "        q -= 1.0;",
            "    } else if (r >= b) {",
            "        q += 1.0;",
            "    }",
            "    return q;",
            "}"
        ].join("\n")
    },
    // The larger of two floats as Math.max finds it: NaN if either is NaN, +0 rather than -0.
    "maxF32": {
        "2": [
            "float maxF32(float a, float b) {",
            "    uint aBits = floatBitsToUint(a);",
            "    uint bBits = floatBitsToUint(b);",
            "    if ((aBits & 0x7fffffffu) > 0x7f800000u) {",
            "        return a;",
            "    }",
            "    if ((bBits & 0x7fffffffu) > 0x7f800000u) {",
            "        return b;",
            "    }",
            "    if (a == b) {",
            "        return uintBitsToFloat(aBits & bBits);",
            "    }",
            "    return b > a ? b : a;",
            "}"
        ].join("\n"),
        "1": "float maxF32(float a, float b) {\n    return b > a ? b : a;\n}"
    },
    // The smaller of two floats as Math.min finds it: NaN if either is NaN, -0 rather than +0.
    "minF32": {
        "2": [
            "float minF32(float a, float b) {",
            "    uint aBits = floatBitsToUint(a);",
            "    uint bBits = floatBitsToUint(b);",
            "    if ((aBits & 0x7fffffffu) > 0x7f800000u) {",
            "        return a;",
            "    }",
            "    if ((bBits & 0x7fffffffu) > 0x7f800000u) {",
            "        return b;",
            "    }",
            "    if (a == b) {",
            "        return uintBitsToFloat(aBits | bBits);",
            "    }",
            "    return b < a ? b : a;",
            "}"
        ].join("\n"),
        "1": "float minF32(float a, float b) {\n    return b < a ? b : a;\n}"
    },
    // 1 where x is no smaller than the largest of its group, as reduceMaxGrad's decomposition's
    // 1 - (largest > x): ties count, and NaN on either side. A compiler that assumes there is no NaN
    // may turn the comparison round (Mesa's llvmpipe 26.2 did, in a loop of sums: no element counted).
    "tieF32": {
        "2": [
            "float tieF32(float largest, float x) {",
            "    if ((floatBitsToUint(largest) & 0x7fffffffu) > 0x7f800000u || (floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u) {",
            "        return 1.0;",
            "    }",
            "    return largest > x ? 0.0 : 1.0;",
            "}"
        ].join("\n"),
        "1": "float tieF32(float largest, float x) {\n    return largest > x ? 0.0 : 1.0;\n}"
    },
    // relu as the host's, NaN and -0 kept, decided on the bits as the WGSL one (RELU_F32 in
    // webgpu/wgsl/functions.js); GLSL ES 3.00 only (values.js's reluOf()).
    "reluF32": {
        "2": [
            "float reluF32(float x) {",
            "    uint bits = floatBitsToUint(x);",
            "    return bits > 0x80000000u && bits <= 0xff800000u ? 0.0 : x;",
            "}"
        ].join("\n")
    },
    // 1 / (1 + exp(-x)), with exp(-|x|), which is at most 1, so that neither branch overflows;
    // NaN kept where the bits show it.
    "sigmoidF32": {
        "2": "float sigmoidF32(float x) {\n    if ((floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u) {\n        return x;\n    }\n    float small = exp(-abs(x));\n    float sum = small + 1.0;\n    return x > 0.0 ? 1.0 / sum : small / sum;\n}",
        "1": "float sigmoidF32(float x) {\n    float small = exp(-abs(x));\n    float sum = small + 1.0;\n    return x > 0.0 ? 1.0 / sum : small / sum;\n}"
    },
    // tanh as Cephes' tanhf calculates it (see TANH_F32 in webgpu/wgsl/functions.js): GLSL's own
    // tanh is not in GLSL ES 1.00, and calculated through exp() it overflows for large |x|.
    "tanhF32": {
        "2": [
            "float tanhF32(float x) {",
            "    uint bits = floatBitsToUint(x);",
            "    uint magnitude = bits & 0x7fffffffu;",
            "    if (magnitude > 0x7f800000u || magnitude < 0x39800000u) {",
            "        return x;",
            "    }",
            "    if (magnitude > 0x41700000u) {",
            "        return uintBitsToFloat((bits & 0x80000000u) | 0x3f800000u);",
            "    }",
            "    float a = uintBitsToFloat(magnitude);",
            "    float t;",
            "    if (a < 0.625) {",
            "        float z = a * a;",
            "        t = ((((-5.70498872745e-3 * z + 2.06390887954e-2) * z - 5.37397155531e-2) * z + 1.33314422036e-1) * z - 3.33332819422e-1) * z * a + a;",
            "    } else {",
            "        t = 1.0 - 2.0 / (exp(a + a) + 1.0);",
            "    }",
            "    return uintBitsToFloat((bits & 0x80000000u) | floatBitsToUint(t));",
            "}"
        ].join("\n"),
        "1": [
            "float tanhF32(float x) {",
            "    float a = abs(x);",
            "    if (a < 2.44140625e-4) {",
            "        return x;",
            "    }",
            "    if (a > 15.0) {",
            "        return x > 0.0 ? 1.0 : -1.0;",
            "    }",
            "    float t;",
            "    if (a < 0.625) {",
            "        float z = a * a;",
            "        t = ((((-5.70498872745e-3 * z + 2.06390887954e-2) * z - 5.37397155531e-2) * z + 1.33314422036e-1) * z - 3.33332819422e-1) * z * a + a;",
            "    } else {",
            "        t = 1.0 - 2.0 / (exp(a + a) + 1.0);",
            "    }",
            "    return x < 0.0 ? -t : t;",
            "}"
        ].join("\n")
    },
    // -Infinity: where reduceMax starts for an axis of size 0, as on the host. GLSL has no literal
    // for it, so it is made from bits (GLSL ES 3.00) or as -infinity() (1.00, numbers.js).
    "negativeInfinity": {
        "needs": ["infinity"],
        "2": "float negativeInfinity() {\n    return uintBitsToFloat(0xff800000u);\n}",
        "1": "float negativeInfinity() {\n    return -infinity();\n}"
    },
    // A value as an 8-bit pixel stores it, for a draw into one (pixels.js): rounded, 0 to 255,
    // NaN as 0 (on GLSL ES 1.00, as the GPU's clamp() gives it), divided by 255.
    "pixelByte": {
        "2": [
            "float pixelByte(float v) {",
            "    if ((floatBitsToUint(v) & 0x7fffffffu) > 0x7f800000u) {",
            "        return 0.0;",
            "    }",
            "    return floor(clamp(v, 0.0, 255.0) + 0.5) / 255.0;",
            "}"
        ].join("\n"),
        "1": "float pixelByte(float v) {\n    return floor(clamp(v, 0.0, 255.0) + 0.5) / 255.0;\n}"
    },
    // NaN: what reduceMean of nothing gives, 0 / 0 on the host. GLSL ES 1.00 divides, while the
    // shader runs, two zeros that the compiler cannot know (as infinity() of numbers.js
    // overflows), and not one by itself: ANGLE's on Direct3D 11 makes 1 of z / z.
    "notANumber": {
        "2": "float notANumber() {\n    return uintBitsToFloat(0x7fc00000u);\n}",
        "1": "float notANumber() {\n    return min(gl_FragCoord.x, 0.0) / min(gl_FragCoord.y, 0.0);\n}"
    }
};
