// The math functions of the element-wise ops that WGSL lacks, or calculates too loosely, in f32:
// exp and log at their limits, division, erf, log1p, expm1, and the floored remainder of floats
// and of i32; pow is in pow.js, sin and cos in trig.js. A Shader adds one once where it uses it
// (Shader.math()). They
// keep NaN where the host does, tested on the bits, because WGSL may assume that there is none;
// NaN and infinities are made from bits that depend on the input, because a constant expression
// may hold neither.

import { ERF } from "../../../ops/reference/functions.js";
import { horner, literal, MOD_STEPS, SERIES } from "../../gpu/math.js";
import { POW_F32 } from "./pow.js";
import { TRIG_F32 } from "./trig.js";

const isNaN = (bits) => `(${bits} & 0x7fffffffu) > 0x7f800000u`;
const fromBits = (word, bits) => `bitcast<f32>(${word} | (${bits} & 0u))`;

export const MATH = {
    // exp, which keeps NaN and gives the limits at the infinities: WGSL's exp may give anything
    // there (Infinity for NaN on SwiftShader).
    "expF32": [
        "fn expF32(x: f32) -> f32 {",
        "    let bits = bitcast<u32>(x);",
        `    if (${isNaN("bits")} || bits == 0x7f800000u) {`,
        "        return x;",
        "    }",
        "    if (bits == 0xff800000u) {",
        "        return 0.0;",
        "    }",
        "    return exp(x);",
        "}"
    ].join("\n"),
    // log: NaN for NaN and below 0, -Infinity at ±0 and at the subnormal numbers (which a GPU may
    // take for 0), Infinity at Infinity; WGSL's log may give anything there (-88 at 0 on
    // SwiftShader).
    "logF32": [
        "fn logF32(x: f32) -> f32 {",
        "    let bits = bitcast<u32>(x);",
        `    if (${isNaN("bits")} || bits > 0x80000000u) {`,
        `        return ${fromBits("0x7fc00000u", "bits")};`,
        "    }",
        "    if ((bits & 0x7fffffffu) < 0x00800000u) {",
        `        return ${fromBits("0xff800000u", "bits")};`,
        "    }",
        "    if (bits == 0x7f800000u) {",
        "        return x;",
        "    }",
        "    return log(x);",
        "}"
    ].join("\n"),
    // a / b. A GPU may divide as a * (1 / b), whose 1 / b is subnormal, and so 0, for |b| from 2^126
    // on (D3D12's do): both are scaled by 1/4 there first, exactly where a / b is normal.
    "divF32": [
        "fn divF32(a: f32, b: f32) -> f32 {",
        "    if ((bitcast<u32>(b) & 0x7fffffffu) >= 0x7e800000u) {",
        "        return (a * 0.25) / (b * 0.25);",
        "    }",
        "    return a / b;",
        "}"
    ].join("\n"),
    // See pow.js.
    "powF32": POW_F32,
    // sin(x), or cos(x) where `cosine`: see trig.js.
    "trigF32": TRIG_F32,
    // erf as the reference's (ops/reference/functions.js), in f32, of |x| with the sign of x;
    // exp(-x^2) as exp(-z^2) exp((z - a)(z + a)), with z = |x| to 6 bits after the point, so that
    // z^2 is exact.
    "erfF32": [
        "fn erfF32(x: f32) -> f32 {",
        "    let bits = bitcast<u32>(x);",
        `    if (${isNaN("bits")}) {`,
        "        return x;",
        "    }",
        "    let a = bitcast<f32>(bits & 0x7fffffffu);",
        "    var y = 1.0;",
        "    if (a < 0.84375) {",
        "        let z = a * a;",
        `        y = a + a * (${horner(ERF.pp, "z")} / ${horner(ERF.qq, "z")});`,
        "    } else if (a < 1.25) {",
        "        let s = a - 1.0;",
        `        y = ${literal(ERF.erx)} + ${horner(ERF.pa, "s")} / ${horner(ERF.qa, "s")};`,
        "    } else if (a < 6.0) {",
        "        let s = 1.0 / (a * a);",
        `        var q = ${horner(ERF.ra, "s")} / ${horner(ERF.sa, "s")};`,
        `        if (a >= ${literal(ERF.split)}) {`,
        `            q = ${horner(ERF.rb, "s")} / ${horner(ERF.sb, "s")};`,
        "        }",
        "        let z = floor(a * 64.0) / 64.0;",
        "        y = 1.0 - exp(-z * z - 0.5625) * exp((z - a) * (z + a) + q) / a;",
        "    }",
        "    return bitcast<f32>((bits & 0x80000000u) | bitcast<u32>(y));",
        "}"
    ].join("\n"),
    // log(1 + x): near 0 by the series of SERIES (gpu/math.js), elsewhere as log(1 + x), whose
    // rounding of 1 + x is a small part of the result; -Infinity at -1, NaN below.
    "log1pF32": [
        "fn log1pF32(x: f32) -> f32 {",
        `    if (x > ${literal(SERIES.log1pRange[0])} && x < ${literal(SERIES.log1pRange[1])}) {`,
        "        let s = x / (2.0 + x);",
        "        let w = s * s;",
        `        return s * ${horner(SERIES.log1p, "w")};`,
        "    }",
        "    let u = 1.0 + x;",
        "    let bits = bitcast<u32>(u);",
        `    if (u <= 0.0 || ${isNaN("bits")}) {`,
        `        return ${fromBits("select(0x7fc00000u, 0xff800000u, u == 0.0)", "bits")};`,
        "    }",
        "    if (bits == 0x7f800000u) {",
        "        return u;",
        "    }",
        "    return log(u);",
        "}"
    ].join("\n"),
    // exp(x) - 1: near 0 by the series of SERIES, elsewhere as exp(x) - 1, at least 0.39 away
    // from 0.
    "expm1F32": [
        "fn expm1F32(x: f32) -> f32 {",
        `    if (abs(x) < ${literal(SERIES.expm1Below)}) {`,
        `        return x * ${horner(SERIES.expm1, "x")};`,
        "    }",
        `    if (${isNaN("bitcast<u32>(x)")}) {`,
        "        return x;",
        "    }",
        "    return exp(x) - 1.0;",
        "}"
    ].join("\n"),
    // The floored remainder of floats as the host's: the truncated one, exact as JavaScript's %
    // (see MOD_STEPS in gpu/math.js), moved to b's side where it is on the other. NaN where a is
    // NaN or infinite or b is NaN, 0 or subnormal (which a GPU may take for 0); by an infinity a
    // itself, or b where a is on the other side of 0.
    "modF32": [
        "fn modF32(a: f32, b: f32) -> f32 {",
        "    let x = bitcast<u32>(a) & 0x7fffffffu;",
        "    let y = bitcast<u32>(b) & 0x7fffffffu;",
        "    if (x >= 0x7f800000u || y > 0x7f800000u || y < 0x00800000u) {",
        `        return ${fromBits("0x7fc00000u", "x")};`,
        "    }",
        "    if (y == 0x7f800000u) {",
        "        return select(a, b, x != 0u && (a < 0.0) != (b < 0.0));",
        "    }",
        "    let d = bitcast<f32>(y);",
        "    var r = bitcast<f32>(x);",
        "    var s = d;",
        `    for (var k = 0u; k < ${MOD_STEPS}u && s <= r * 0.5; k++) {`,
        "        s = s + s;",
        "    }",
        `    for (var k = 0u; k < ${MOD_STEPS}u; k++) {`,
        "        if (r >= s) {",
        "            r = r - s;",
        "        }",
        "        if (s <= d) {",
        "            break;",
        "        }",
        "        s = s * 0.5;",
        "    }",
        "    let m = bitcast<f32>((bitcast<u32>(a) & 0x80000000u) | bitcast<u32>(r));",
        "    return select(m, m + b, r != 0.0 && (a < 0.0) != (b < 0.0));",
        "}"
    ].join("\n"),
    // The floored remainder of i32: the truncated one moved to b's side; 0 by 0 (as the host
    // stores NaN) and by -1 (which is also what the most negative i32 gives, not an overflow).
    "modI32": [
        "fn modI32(a: i32, b: i32) -> i32 {",
        "    let r = a % select(b, 1i, b == 0i || b == -1i);",
        "    return select(r, r + b, r != 0i && (r < 0i) != (b < 0i));",
        "}"
    ].join("\n")
};
