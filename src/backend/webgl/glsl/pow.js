// pow in GLSL ES 3.00 (key 2) and 1.00 (key 1), as the WGSL one (webgpu/wgsl/math.js): 1 where y
// is 0, NaN where either is NaN (seen on the bits in GLSL ES 3.00); 0 or Infinity for x = 0 or
// ±Infinity and for y = ±Infinity, but NaN for |x| = 1 there; a whole y up to 32 by squaring,
// which keeps the sign of a negative x; otherwise exp2(y log2|x|), NaN for a negative x, with
// log2 of a subnormal |x| as log2(|x| 2^32) - 32: a GPU's log2 may take a subnormal's exponent for
// the smallest normal one's (llvmpipe does), and a GPU that takes it for 0 makes |x| 2^32 0.

import { literal } from "../../gpu/math.js";

// The largest float32: only an infinity is above it.
const LARGEST = literal(3.4028234663852886e38);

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
        "        float n = abs(y);",
        "        float base = a;",
        "        for (int k = 0; k < 6; k++) {",
        "            float h = floor(n * 0.5);",
        "            if (n - 2.0 * h > 0.5) {",
        "                p *= base;",
        "            }",
        "            n = h;",
        "            if (n == 0.0) {",
        "                break;",
        "            }",
        "            base *= base;",
        "        }",
        "        if (y < 0.0) {",
        "            p = 1.0 / p;",
        "        }",
        "    } else if (x < 0.0 && !whole) {",
        "        return notANumber();",
        "    } else {",
        "        bool small = a < 1.17549435e-38;",
        "        float scaled = small ? a * 4294967296.0 : a;",
        "        p = scaled == 0.0 ? (y > 0.0 ? 0.0 : infinite) : exp2(y * (log2(scaled) - (small ? 32.0 : 0.0)));",
        "    }",
        "    bool odd = whole && abs(y) < 16777216.0 && y - 2.0 * floor(y * 0.5) != 0.0;",
        `    return odd && ${words ? "(floatBitsToUint(x) & 0x80000000u) != 0u" : "x < 0.0"} ? -p : p;`,
        "}"
    ].join("\n");
}

export const POW_F32 = { "needs": ["infinity", "notANumber"], "2": pow(2), "1": pow(1) };
