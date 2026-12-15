// pow in GLSL ES 3.00 (key 2) and 1.00 (key 1), as the WGSL one (webgpu/wgsl/pow.js): 1 where y
// is 0, NaN where either is NaN (seen on the bits in GLSL ES 3.00); 0 or Infinity for x = 0 or
// ±Infinity and for y = ±Infinity, but NaN for |x| = 1 there; a whole y up to 32 by squaring (of
// 1/|x| for a negative y where |x|^-y is not a normal number), which keeps the sign of a negative
// x; otherwise NaN for a negative x, and 2^(y log2|x|) as the WGSL one calculates it: log2|x| as
// e + log2(m), and 2^t as 2^f 2^n. GLSL ES 1.00 has no bits: it finds e with log2(), corrected
// with exact powers of two (pow2() of numbers.js), as the rounding functions do.

import { horner, literal, SERIES } from "../../gpu/math.js";
import { LARGEST_F32 } from "./numbers.js";

const LARGEST = literal(LARGEST_F32);

// pow's lines, `odd` and `negative` (whether x is below 0) in each dialect's terms.
function pow(version) {
    const words = version === 2;
    return [
        "float powF32(float x, float y) {",
        "    if (y == 0.0) {",
        "        return 1.0;",
        "    }",
        ...(words ? [
            "    if ((floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u || (floatBitsToUint(y) & 0x7fffffffu) > 0x7f800000u) {",
            "        return uintBitsToFloat(0x7fc00000u);",
            "    }"
        ] : []),
        "    float a = abs(x);",
        `    float infinite = ${words ? "uintBitsToFloat(0x7f800000u)" : "infinity()"};`,
        `    if (abs(y) > ${LARGEST}) {`,
        `        return a == 1.0 ? ${words ? "uintBitsToFloat(0x7fc00000u)" : "notANumber()"} : ((a > 1.0) == (y > 0.0) ? infinite : 0.0);`,
        "    }",
        `    bool whole = ${words ? "trunc(y)" : "floor(y)"} == y;`,
        "    float p = 1.0;",
        "    if (a == 0.0) {",
        "        p = y > 0.0 ? 0.0 : infinite;",
        `    } else if (a > ${LARGEST}) {`,
        "        p = y > 0.0 ? infinite : 0.0;",
        "    } else if (whole && abs(y) <= 32.0) {",
        // a^|y| by squaring, for y < 0 its reciprocal; but where a^|y| is below the normal
        // numbers (Direct3D flushes those to 0, whose reciprocal is Infinity), (1/a)^|y|.
        "        float base = a;",
        "        for (int attempt = 0; attempt < 2; attempt++) {",
        "            float n = abs(y);",
        "            float b = base;",
        "            p = 1.0;",
        "            for (int k = 0; k < 6; k++) {",
        "                float h = floor(n * 0.5);",
        "                if (n - 2.0 * h > 0.5) {",
        "                    p *= b;",
        "                }",
        "                n = h;",
        "                if (n == 0.0) {",
        "                    break;",
        "                }",
        "                b *= b;",
        "            }",
        "            if (attempt == 1 || y > 0.0) {",
        "                break;",
        "            }",
        "            if (p >= 1.17549435e-38) {",
        "                p = 1.0 / p;",
        "                break;",
        "            }",
        "            base = 1.0 / a;",
        "        }",
        "    } else if (x < 0.0 && !whole) {",
        "        return notANumber();",
        "    } else {",
        "        bool small = a < 1.17549435e-38;",
        "        float c = small ? a * 4294967296.0 : a;",
        "        if (c == 0.0) {",
        "            p = y > 0.0 ? 0.0 : infinite;",
        "        } else {",
        ...(words ? [
            "            uint bits = floatBitsToUint(c);",
            "            float e = float(int(bits >> 23u) - 127);",
            "            float m = uintBitsToFloat((bits & 0x007fffffu) | 0x3f800000u);"
        ] : [
            // log2() is close, not exact: the exponent is corrected to 2^e <= c < 2^(e + 1), from
            // within pow2()'s range (SwiftShader's log2 of the largest float is 128).
            "            float e = clamp(floor(log2(c)), -126.0, 127.0);",
            "            if (pow2(e) > c) {",
            "                e -= 1.0;",
            "            } else if (e < 127.0 && pow2(e + 1.0) <= c) {",
            "                e += 1.0;",
            "            }",
            "            float m = e > 126.0 ? scaled(c * 0.5, 1.0 - e) : scaled(c, -e);"
        ]),
        "            e -= small ? 32.0 : 0.0;",
        "            if (m > 1.41421356) {",
        "                m *= 0.5;",
        "                e += 1.0;",
        "            }",
        "            float s = (m - 1.0) / (m + 1.0);",
        "            float w = s * s;",
        `            float t = clamp(y * e + y * (s * ${horner(SERIES.log2, "w")}), -256.0, 256.0);`,
        "            float n = floor(t);",
        "            float f = exp2(t - n);",
        `            p = n >= 128.0 ? infinite : (n < -126.0 ? 0.0 : f * pow2(${words ? "int(n)" : "n"}));`,
        "        }",
        "    }",
        "    bool odd = whole && abs(y) < 16777216.0 && y - 2.0 * floor(y * 0.5) != 0.0;",
        `    return odd && ${words ? "(floatBitsToUint(x) & 0x80000000u) != 0u" : "x < 0.0"} ? -p : p;`,
        "}"
    ].join("\n");
}

export const POW_F32 = { "needs": ["infinity", "notANumber", "pow2", "scaled"], "2": pow(2), "1": pow(1) };
