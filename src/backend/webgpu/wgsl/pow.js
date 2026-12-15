// pow in WGSL, as Math.pow (math.js adds it as "powF32"; the GLSL one, webgl/glsl/pow.js, is
// calculated alike): 1 where y is 0, NaN where either is NaN; 0 or Infinity for x = 0 or
// ±Infinity and for y = ±Infinity, but NaN for |x| = 1 there (from bits: a division by 0 need
// not give one); a whole y up to 32 by squaring (of 1/|x| for a negative y where |x|^-y is not a
// normal number), which keeps the sign of a negative x (and is within a few units in the last
// place); otherwise NaN for a negative x, and 2^(y log2|x|).
//
// That last is not exp2(y * log2(|x|)): a GPU's log2 is close only to 2^-21 or so between 1/2 and
// 2 (WGSL's promise), and its exp2 of a whole number need not be a power of two (D3D12's gave
// 2^100 to 1e-5, and 2^128 as a finite number). Instead log2|x| = e + log2(m), e from the bits and
// m between sqrt(1/2) and sqrt(2), log2(m) by the series of gpu/math.js; and 2^t = 2^f 2^n with n
// the whole part of t, 2^n from the bits. A subnormal |x| is scaled by 2^32 first (a GPU may
// take it for 0, which then makes 0); a result below float32's normal numbers is 0.

import { horner, SERIES } from "../../gpu/math.js";

const isNaN = (bits) => `(${bits} & 0x7fffffffu) > 0x7f800000u`;
const fromBits = (word, bits) => `bitcast<f32>(${word} | (${bits} & 0u))`;

export const POW_F32 = [
    "fn powF32(x: f32, y: f32) -> f32 {",
    "    let bits = bitcast<u32>(x);",
    "    if (y == 0.0) {",
    "        return 1.0;",
    "    }",
    `    if (${isNaN("bits")} || ${isNaN("bitcast<u32>(y)")}) {`,
    `        return ${fromBits("0x7fc00000u", "bits")};`,
    "    }",
    "    let a = abs(x);",
    `    let infinity = ${fromBits("0x7f800000u", "bits")};`,
    "    if ((bitcast<u32>(y) & 0x7fffffffu) == 0x7f800000u) {",
    `        return select(select(0.0, infinity, (a > 1.0) == (y > 0.0)), ${fromBits("0x7fc00000u", "bits")}, a == 1.0);`,
    "    }",
    "    let whole = trunc(y) == y;",
    "    var p = 1.0;",
    "    if (a == 0.0) {",
    "        p = select(infinity, 0.0, y > 0.0);",
    "    } else if ((bits & 0x7fffffffu) == 0x7f800000u) {",
    "        p = select(0.0, infinity, y > 0.0);",
    "    } else if (whole && abs(y) <= 32.0) {",
    // a^|y| by squaring, for y < 0 its reciprocal; but where a^|y| is below the normal numbers
    // (a GPU may flush those to 0, whose reciprocal is Infinity), (1/a)^|y|.
    "        var start = a;",
    "        for (var attempt = 0u; attempt < 2u; attempt++) {",
    "            var n = u32(abs(y));",
    "            var base = start;",
    "            p = 1.0;",
    "            loop {",
    "                if ((n & 1u) == 1u) {",
    "                    p = p * base;",
    "                }",
    "                n = n >> 1u;",
    "                if (n == 0u) {",
    "                    break;",
    "                }",
    "                base = base * base;",
    "            }",
    "            if (attempt == 1u || y > 0.0) {",
    "                break;",
    "            }",
    "            if (p >= 1.17549435e-38) {",
    "                p = 1.0 / p;",
    "                break;",
    "            }",
    "            start = 1.0 / a;",
    "        }",
    "    } else if (x < 0.0 && !whole) {",
    `        return ${fromBits("0x7fc00000u", "bits")};`,
    "    } else {",
    "        let small = a < 1.17549435e-38;",
    "        let scaled = bitcast<u32>(select(a, a * 4294967296.0, small));",
    "        if (scaled == 0u) {",
    "            p = select(infinity, 0.0, y > 0.0);",
    "        } else {",
    "            var e = f32(i32(scaled >> 23u) - 127) - select(0.0, 32.0, small);",
    "            var m = bitcast<f32>((scaled & 0x007fffffu) | 0x3f800000u);",
    "            if (m > 1.41421356) {",
    "                m = m * 0.5;",
    "                e = e + 1.0;",
    "            }",
    "            let s = (m - 1.0) / (m + 1.0);",
    "            let w = s * s;",
    `            let t = clamp(y * e + y * (s * ${horner(SERIES.log2, "w")}), -256.0, 256.0);`,
    "            let n = floor(t);",
    "            let f = exp2(t - n);",
    "            if (n >= 128.0) {",
    "                p = infinity;",
    "            } else if (n < -126.0) {",
    "                p = 0.0;",
    "            } else {",
    "                p = f * bitcast<f32>(u32(i32(n) + 127) << 23u);",
    "            }",
    "        }",
    "    }",
    "    let odd = whole && abs(y) < 16777216.0 && y - 2.0 * floor(y * 0.5) != 0.0;",
    "    return select(p, -p, odd && (bits & 0x80000000u) != 0u);",
    "}"
].join("\n");
