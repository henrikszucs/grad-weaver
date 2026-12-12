// The math functions of the element-wise ops that GLSL lacks, or calculates too loosely, as the
// WGSL ones (webgpu/wgsl/math.js) calculate them, in GLSL ES 3.00 (key 2) and 1.00 (key 1), which
// functions.js adds to the others: division, exp and log at their limits, pow (pow.js), erf,
// log1p, expm1, and the floored remainder of floats and of ints; sin and cos are in trig.js. GLSL
// ES 3.00 tests NaN and infinities on the bits; GLSL ES 1.00 sees no bits, and keeps them only
// where the GPU's arithmetic does.

import { ERF } from "../../../ops/reference/functions.js";
import { horner, literal, MOD_STEPS, SERIES } from "../../gpu/math.js";
import { LARGEST_F32 } from "./numbers.js";
import { POW_F32 } from "./pow.js";
import { TRIG_F32 } from "./trig.js";

const LARGEST = literal(LARGEST_F32);

// exp, which keeps NaN and gives the limits at the infinities (GLSL ES 3.00; 1.00 keeps what the
// GPU's exp gives).
function exp(version) {
    return [
        "float expF32(float x) {",
        ...(version === 2 ? [
            "    uint bits = floatBitsToUint(x);",
            "    if ((bits & 0x7fffffffu) > 0x7f800000u || bits == 0x7f800000u) {",
            "        return x;",
            "    }",
            "    if (bits == 0xff800000u) {",
            "        return 0.0;",
            "    }"
        ] : []),
        "    return exp(x);",
        "}"
    ].join("\n");
}

// log: NaN below 0 (and for NaN, in GLSL ES 3.00), -Infinity at ±0 and at the subnormal numbers
// (which a GPU may take for 0), Infinity at Infinity, as the host's; GLSL's log may give anything
// there (-88 at 0 on SwiftShader).
function log(version) {
    const words = version === 2;
    return [
        "float logF32(float x) {",
        ...(words ? [
            "    uint bits = floatBitsToUint(x);",
            "    if ((bits & 0x7fffffffu) > 0x7f800000u || bits > 0x80000000u) {",
            "        return uintBitsToFloat(0x7fc00000u);",
            "    }",
            "    if ((bits & 0x7fffffffu) < 0x00800000u) {",
            "        return uintBitsToFloat(0xff800000u);",
            "    }"
        ] : [
            "    if (x < 0.0) {",
            "        return notANumber();",
            "    }",
            "    if (x < 1.17549435e-38) {",
            "        return -infinity();",
            "    }"
        ]),
        `    if (x > ${LARGEST}) {`,
        "        return x;",
        "    }",
        "    return log(x);",
        "}"
    ].join("\n");
}

function erf(version) {
    const words = version === 2;
    return [
        "float erfF32(float x) {",
        ...(words ? ["    if ((floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u) {", "        return x;", "    }"] : []),
        "    float a = abs(x);",
        "    float y = 1.0;",
        "    if (a < 0.84375) {",
        "        float z = a * a;",
        `        y = a + a * (${horner(ERF.pp, "z")} / ${horner(ERF.qq, "z")});`,
        "    } else if (a < 1.25) {",
        "        float s = a - 1.0;",
        `        y = ${literal(ERF.erx)} + ${horner(ERF.pa, "s")} / ${horner(ERF.qa, "s")};`,
        "    } else if (a < 6.0) {",
        "        float s = 1.0 / (a * a);",
        `        float q = ${horner(ERF.ra, "s")} / ${horner(ERF.sa, "s")};`,
        `        if (a >= ${literal(ERF.split)}) {`,
        `            q = ${horner(ERF.rb, "s")} / ${horner(ERF.sb, "s")};`,
        "        }",
        "        float z = floor(a * 64.0) / 64.0;",
        "        y = 1.0 - exp(-z * z - 0.5625) * exp((z - a) * (z + a) + q) / a;",
        "    }",
        words ? "    return uintBitsToFloat((floatBitsToUint(x) & 0x80000000u) | floatBitsToUint(y));" : "    return x < 0.0 ? -y : y;",
        "}"
    ].join("\n");
}

// log1p and expm1 as the WGSL ones: near 0 by the series of SERIES (gpu/math.js).
function log1p(version) {
    return [
        "float log1pF32(float x) {",
        `    if (x > ${literal(SERIES.log1pRange[0])} && x < ${literal(SERIES.log1pRange[1])}) {`,
        "        float s = x / (2.0 + x);",
        "        float w = s * s;",
        `        return s * ${horner(SERIES.log1p, "w")};`,
        "    }",
        "    float u = 1.0 + x;",
        ...(version === 2 ? [
            "    if (u <= 0.0 || (floatBitsToUint(u) & 0x7fffffffu) > 0x7f800000u) {",
            "        return uintBitsToFloat(u == 0.0 ? 0xff800000u : 0x7fc00000u);",
            "    }"
        ] : [
            "    if (u <= 0.0) {",
            "        return u == 0.0 ? -infinity() : notANumber();",
            "    }"
        ]),
        `    if (u > ${LARGEST}) {`,
        "        return u;",
        "    }",
        "    return log(u);",
        "}"
    ].join("\n");
}

function expm1(version) {
    return [
        "float expm1F32(float x) {",
        `    if (abs(x) < ${literal(SERIES.expm1Below)}) {`,
        `        return x * ${horner(SERIES.expm1, "x")};`,
        "    }",
        ...(version === 2 ? ["    if ((floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u) {", "        return x;", "    }"] : []),
        "    return exp(x) - 1.0;",
        "}"
    ].join("\n");
}

// The floored remainder of floats as the WGSL one, exact (MOD_STEPS in gpu/math.js); GLSL ES 1.00
// without the tests of the bits, and a remainder of 0 with a's sign only where the GPU keeps -0.
function mod(version) {
    const words = version === 2;
    return [
        "float modF32(float a, float b) {",
        ...(words ? [
            "    uint x = floatBitsToUint(a) & 0x7fffffffu;",
            "    uint y = floatBitsToUint(b) & 0x7fffffffu;",
            "    if (x >= 0x7f800000u || y > 0x7f800000u || y < 0x00800000u) {",
            "        return uintBitsToFloat(0x7fc00000u);",
            "    }",
            "    if (y == 0x7f800000u) {",
            "        return x != 0u && (a < 0.0) != (b < 0.0) ? b : a;",
            "    }"
        ] : [
            "    if (abs(b) < 1.17549435e-38) {",
            "        return notANumber();",
            "    }"
        ]),
        "    float d = abs(b);",
        "    float r = abs(a);",
        "    float s = d;",
        `    for (int k = 0; k < ${MOD_STEPS}; k++) {`,
        "        if (s > r * 0.5) {",
        "            break;",
        "        }",
        "        s = s + s;",
        "    }",
        `    for (int k = 0; k < ${MOD_STEPS}; k++) {`,
        "        if (r >= s) {",
        "            r = r - s;",
        "        }",
        "        if (s <= d) {",
        "            break;",
        "        }",
        "        s = s * 0.5;",
        "    }",
        `    float m = ${words ? "uintBitsToFloat((floatBitsToUint(a) & 0x80000000u) | floatBitsToUint(r))" : "a < 0.0 ? -r : r"};`,
        "    return r != 0.0 && (a < 0.0) != (b < 0.0) ? m + b : m;",
        "}"
    ].join("\n");
}

export const MATH = {
    // a / b, as the WGSL one (divF32 of webgpu/wgsl/math.js): by 1/4 each first for |b| from 2^126
    // on, where a GPU's a * (1 / b) makes 0 of 1 / b (ANGLE's on D3D11 does).
    "divF32": {
        "2": [
            "float divF32(float a, float b) {",
            "    return (floatBitsToUint(b) & 0x7fffffffu) >= 0x7e800000u ? (a * 0.25) / (b * 0.25) : a / b;",
            "}"
        ].join("\n"),
        "1": [
            "float divF32(float a, float b) {",
            `    return abs(b) >= ${literal(2 ** 126)} ? (a * 0.25) / (b * 0.25) : a / b;`,
            "}"
        ].join("\n")
    },
    "expF32": { "2": exp(2), "1": exp(1) },
    "logF32": { "needs": ["infinity", "notANumber"], "2": log(2), "1": log(1) },
    // See pow.js.
    "powF32": POW_F32,
    // See trig.js.
    "trigF32": TRIG_F32,
    "erfF32": { "2": erf(2), "1": erf(1) },
    "log1pF32": { "needs": ["infinity", "notANumber"], "2": log1p(2), "1": log1p(1) },
    "expm1F32": { "2": expm1(2), "1": expm1(1) },
    // On "webgl", for integers too (whole floats).
    "modF32": { "needs": ["notANumber"], "2": mod(2), "1": mod(1) },
    // The floored remainder of ints, from their magnitudes as uints: GLSL ES 3.00 leaves % of a
    // negative int undefined. 0 by 0 and by -1, as the host's.
    "modI32": {
        "2": [
            "int modI32(int a, int b) {",
            "    uint magnitude = a < 0 ? 0u - uint(a) : uint(a);",
            "    int r = int(magnitude % max(b < 0 ? 0u - uint(b) : uint(b), 1u));",
            "    r = a < 0 ? 0 - r : r;",
            "    return r != 0 && (r < 0) != (b < 0) ? r + b : r;",
            "}"
        ].join("\n")
    }
};
