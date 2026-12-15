// The math of float64 on the "vulkan" backend, in the WGSL that its compiler takes (../wgsl/), for
// what GLSL.std.450 has only in 16 and 32 bits (exp, log, pow, tanh, sin, cos) and what WebGPU's
// helpers do in f32 (../../webgpu/wgsl/): exp, log, log1p, expm1, pow, tanh, sigmoid, erf, the
// floored remainder, max, min, relu, quantize's code and the wrap to u32. Each is
// { source, uses }: its WGSL, and the functions it calls. NaN, the infinities and -0 are kept as
// the host keeps them, tested on the bits; a subnormal number is made a normal one from its bits
// as a whole number, never by a product, which a GPU may flush to zero (this one's float64 does).
// The polynomials are Taylor series to beyond float64's precision on their ranges; erf is the
// host's (ops/reference/functions.js, fdlibm's). Within float32's precision of the host is what
// a GPU promises (docs/architecture/), and these are within a few units of float64's.

import { ERF } from "../../../ops/reference/functions.js";
import { factorial, horner64, INFINITY64, isNaN64, literal64, NAN64 } from "./f64.js";
import { TRIG64 } from "./trig64.js";

// ln 2 in two parts: its high part's low 12 bits cleared, so that its product with an exponent
// of up to 11 bits is exact.
const view = new DataView(new ArrayBuffer(8));
view.setFloat64(0, Math.LN2);
view.setBigUint64(0, view.getBigUint64(0) & ~0xfffn);
const LN2_HI = view.getFloat64(0);
const LN2_LO = Math.LN2 - LN2_HI;

// log(m) = 2 atanh(s), s = (m - 1) / (m + 1) at most 0.1716: 2 s (1 + w/3 + w^2/5 + ...).
const ATANH = Array.from({ "length": 12 }, (_, k) => 2 / (2 * k + 1));

const SIGN = "0x8000000000000000";

const fn = (lines, uses = []) => ({ "source": lines.join("\n"), uses });

export const MATH64 = {
    ...TRIG64,
    // A float32 as a float64, exactly: a subnormal one from its bits (a GPU may flush it to zero
    // in a conversion, as this one does).
    "f32ToF64": fn([
        "fn f32ToF64(x: f32) -> f64 {",
        "    let bits = bitcast<u32>(x);",
        "    if ((bits & 0x7f800000u) != 0u) { return f64(x); }",
        `    let m = f64(bits & 0x007fffffu) * ${literal64(2 ** -149)};`,
        "    return select(m, -m, (bits & 0x80000000u) != 0u);",
        "}"
    ]),
    // A float64 as a float32 that a narrow float is then rounded from: finite ones beyond float32's
    // range at its largest, so that a format that saturates does (float32 would make them
    // infinite); NaN and the infinities as they are.
    "f64ToF32Saturated": fn([
        "fn f64ToF32Saturated(x: f64) -> f32 {",
        "    if ((bitcast<u64>(x) & 0x7fffffffffffffff) >= 0x7ff0000000000000) { return f32(x); }",
        "    return f32(clamp(x, -3.4028234663852886e38, 3.4028234663852886e38));",
        "}"
    ]),
    "maxF64": fn([
        "fn maxF64(a: f64, b: f64) -> f64 {",
        "    let aBits = bitcast<u64>(a);",
        "    let bBits = bitcast<u64>(b);",
        `    if (${isNaN64("aBits")}) { return a; }`,
        `    if (${isNaN64("bBits")}) { return b; }`,
        "    if (a == b) { return bitcast<f64>(aBits & bBits); }",
        "    return select(a, b, b > a);",
        "}"
    ]),
    "minF64": fn([
        "fn minF64(a: f64, b: f64) -> f64 {",
        "    let aBits = bitcast<u64>(a);",
        "    let bBits = bitcast<u64>(b);",
        `    if (${isNaN64("aBits")}) { return a; }`,
        `    if (${isNaN64("bBits")}) { return b; }`,
        "    if (a == b) { return bitcast<f64>(aBits | bBits); }",
        "    return select(a, b, b < a);",
        "}"
    ]),
    // x < 0 ? 0 : x on the bits, NaN and -0 kept.
    "reluF64": fn([
        "fn reluF64(x: f64) -> f64 {",
        "    let bits = bitcast<u64>(x);",
        `    return bitcast<f64>(select(bits, 0, bits > ${SIGN} && bits <= 0xfff0000000000000));`,
        "}"
    ]),
    // ToUint32: rounded toward zero, modulo 2^32 exactly, NaN and infinities as 0.
    "wrapF64ToU32": fn([
        "fn wrapF64ToU32(x: f64) -> u32 {",
        "    if ((bitcast<u64>(x) & 0x7fffffffffffffff) >= 0x7ff0000000000000) { return 0u; }",
        "    let t = trunc(x);",
        "    return u32(t - floor(t * 2.3283064365386963e-10) * 4294967296.0);",
        "}"
    ]),
    "quantizeF64": fn([
        "fn quantizeF64(quotient: f64, smallest: f64, largest: f64) -> f64 {",
        `    if (${isNaN64("bitcast<u64>(quotient)")}) { return 0.0; }`,
        "    return clamp(round(quotient), smallest, largest);",
        "}"
    ]),
    // exp(x) = 2^n exp(r), n the nearest whole number to x / ln 2, |r| at most ln 2 / 2.
    "expF64": fn([
        "fn expF64(x: f64) -> f64 {",
        `    if (${isNaN64("bitcast<u64>(x)")}) { return x; }`,
        `    if (x > 710.0) { return ${INFINITY64}; }`,
        "    if (x < -746.0) { return 0.0; }",
        `    let n = round(x * ${literal64(Math.LOG2E)});`,
        `    let r = (x - n * ${literal64(LN2_HI)}) - n * ${literal64(LN2_LO)};`,
        `    let p = ${horner64(Array.from({ "length": 14 }, (_, k) => 1 / factorial(k)), "r")};`,
        "    let k = i32(n);",
        "    return ldexp(ldexp(p, k / 2), k - k / 2);",
        "}"
    ]),
    // log(x) = e ln 2 + log(m), m between sqrt(1/2) and sqrt(2).
    "logF64": fn([
        "fn logF64(x: f64) -> f64 {",
        "    let bits = bitcast<u64>(x);",
        `    if (${isNaN64("bits")} || bits > ${SIGN}) { return ${NAN64}; }`,
        "    if ((bits & 0x7fffffffffffffff) == 0) { return bitcast<f64>(0xfff0000000000000); }",
        "    if (bits == 0x7ff0000000000000) { return x; }",
        "    var m = bits;",
        "    var e: f64 = -1023.0;",
        "    if (bits < 0x0010000000000000) {",
        "        m = bitcast<u64>(f64(bits));",
        "        e = -2097.0;",
        "    }",
        "    e = e + f64(m >> 52);",
        "    var f = bitcast<f64>((m & 0x000fffffffffffff) | 0x3ff0000000000000);",
        "    if (f > 1.4142135623730951) {",
        "        f = f * 0.5;",
        "        e = e + 1.0;",
        "    }",
        "    let s = (f - 1.0) / (f + 1.0);",
        "    let w = s * s;",
        `    return e * ${literal64(LN2_HI)} + (e * ${literal64(LN2_LO)} + s * ${horner64(ATANH, "w")});`,
        "}"
    ]),
    "log1pF64": fn([
        "fn log1pF64(x: f64) -> f64 {",
        "    if (x > -0.29289 && x < 0.41421) {",
        "        let s = x / (2.0 + x);",
        "        let w = s * s;",
        `        return s * ${horner64(ATANH, "w")};`,
        "    }",
        "    return logF64(1.0 + x);",
        "}"
    ], ["logF64"]),
    "expm1F64": fn([
        "fn expm1F64(x: f64) -> f64 {",
        `    if (abs(x) < 0.5) { return x * ${horner64(Array.from({ "length": 18 }, (_, k) => 1 / factorial(k + 1)), "x")}; }`,
        `    if (${isNaN64("bitcast<u64>(x)")}) { return x; }`,
        "    return expF64(x) - 1.0;",
        "}"
    ], ["expF64"]),
    // tanh as fdlibm's: x below 2^-28, the sign of x from 22 on, -t / (t + 2) with t =
    // expm1(-2|x|) between.
    "tanhF64": fn([
        "fn tanhF64(x: f64) -> f64 {",
        "    let bits = bitcast<u64>(x);",
        "    let magnitude = bits & 0x7fffffffffffffff;",
        "    if (magnitude > 0x7ff0000000000000 || magnitude < 0x3e30000000000000) { return x; }",
        `    if (magnitude >= 0x4036000000000000) { return bitcast<f64>((bits & ${SIGN}) | 0x3ff0000000000000); }`,
        "    let t = expm1F64(-2.0 * bitcast<f64>(magnitude));",
        "    let z = -t / (t + 2.0);",
        `    return bitcast<f64>((bits & ${SIGN}) | bitcast<u64>(z));`,
        "}"
    ], ["expm1F64"]),
    "sigmoidF64": fn([
        "fn sigmoidF64(x: f64) -> f64 {",
        `    if (${isNaN64("bitcast<u64>(x)")}) { return x; }`,
        "    let small = expF64(-abs(x));",
        "    let sum = small + 1.0;",
        "    return select(small / sum, 1.0 / sum, x > 0.0);",
        "}"
    ], ["expF64"]),
    // pow as WebGPU's powF32 decides its cases; a whole y up to 64 by squaring (of 1/|x| for a
    // negative y), else exp(y log|x|).
    "powF64": fn([
        "fn powF64(x: f64, y: f64) -> f64 {",
        "    let bits = bitcast<u64>(x);",
        "    if (y == 0.0) { return 1.0; }",
        `    if (${isNaN64("bits")} || ${isNaN64("bitcast<u64>(y)")}) { return ${NAN64}; }`,
        "    let a = abs(x);",
        "    if ((bitcast<u64>(y) & 0x7fffffffffffffff) == 0x7ff0000000000000) {",
        `        return select(select(0.0, ${INFINITY64}, (a > 1.0) == (y > 0.0)), ${NAN64}, a == 1.0);`,
        "    }",
        "    let whole = trunc(y) == y;",
        "    var p: f64 = 1.0;",
        `    if (a == 0.0) { p = select(${INFINITY64}, 0.0, y > 0.0); }`,
        `    else if ((bits & 0x7fffffffffffffff) == 0x7ff0000000000000) { p = select(0.0, ${INFINITY64}, y > 0.0); }`,
        "    else if (whole && abs(y) <= 64.0) {",
        "        var n = u32(abs(y));",
        "        var base = select(a, 1.0 / a, y < 0.0);",
        "        loop {",
        "            if ((n & 1u) == 1u) { p = p * base; }",
        "            n = n >> 1u;",
        "            if (n == 0u) { break; }",
        "            base = base * base;",
        "        }",
        `    } else if (x < 0.0 && !whole) { return ${NAN64}; }`,
        "    else { p = expF64(y * logF64(a)); }",
        "    let odd = whole && abs(y) < 9007199254740992.0 && y - 2.0 * floor(y * 0.5) != 0.0;",
        `    return select(p, -p, odd && (bits & ${SIGN}) != 0);`,
        "}"
    ], ["expF64", "logF64"]),
    // The floored remainder, exactly, as WebGPU's modF32 (gpu/math.js), in at most 2100 steps a
    // loop: |a| is at most 2^2098 times |b|.
    "modF64": fn([
        "fn modF64(a: f64, b: f64) -> f64 {",
        "    let x = bitcast<u64>(a) & 0x7fffffffffffffff;",
        "    let y = bitcast<u64>(b) & 0x7fffffffffffffff;",
        `    if (x >= 0x7ff0000000000000 || y > 0x7ff0000000000000 || y < 0x0010000000000000) { return ${NAN64}; }`,
        "    if (y == 0x7ff0000000000000) { return select(a, b, x != 0 && (a < 0.0) != (b < 0.0)); }",
        "    let d = bitcast<f64>(y);",
        "    var r = bitcast<f64>(x);",
        "    var s = d;",
        "    for (var k = 0u; k < 2100u && s <= r * 0.5; k++) { s = s + s; }",
        "    for (var k = 0u; k < 2100u; k++) {",
        "        if (r >= s) { r = r - s; }",
        "        if (s <= d) { break; }",
        "        s = s * 0.5;",
        "    }",
        `    let m = bitcast<f64>((bitcast<u64>(a) & ${SIGN}) | bitcast<u64>(r));`,
        "    return select(m, m + b, r != 0.0 && (a < 0.0) != (b < 0.0));",
        "}"
    ]),
    // erf as the host's (fdlibm's), its exp by expF64.
    "erfF64": fn([
        "fn erfF64(x: f64) -> f64 {",
        "    let bits = bitcast<u64>(x);",
        `    if (${isNaN64("bits")}) { return x; }`,
        "    let a = abs(x);",
        "    if (a < 0.84375) {",
        `        if (a < 3.725290298461914e-9) { return x + ${literal64(ERF.efx)} * x; }`,
        "        let z = x * x;",
        `        return x + x * (${horner64(ERF.pp, "z")} / ${horner64(ERF.qq, "z")});`,
        "    }",
        "    if (a < 1.25) {",
        "        let s = a - 1.0;",
        `        let q = ${horner64(ERF.pa, "s")} / ${horner64(ERF.qa, "s")};`,
        `        return select(-${literal64(ERF.erx)} - q, ${literal64(ERF.erx)} + q, x >= 0.0);`,
        "    }",
        `    if (a >= 6.0) { return bitcast<f64>((bits & ${SIGN}) | 0x3ff0000000000000); }`,
        "    let s = 1.0 / (a * a);",
        `    var r = ${horner64(ERF.ra, "s")};`,
        `    var t = ${horner64(ERF.sa, "s")};`,
        `    if (a >= ${literal64(ERF.split)}) {`,
        `        r = ${horner64(ERF.rb, "s")};`,
        `        t = ${horner64(ERF.sb, "s")};`,
        "    }",
        "    let z = bitcast<f64>(bitcast<u64>(a) & 0xffffffff00000000);",
        "    let tail = expF64(-z * z - 0.5625) * expF64((z - a) * (z + a) + r / t);",
        "    return select(tail / a - 1.0, 1.0 - tail / a, x >= 0.0);",
        "}"
    ], ["expF64"])
};
