// sin and cos of float64 on the "vulkan" backend (math64.js adds them): |x| reduced to r in
// [-pi/4, pi/4] and its quadrant, then Taylor's series of sin r or cos r. Below 2^20 by Cephes'
// reduction, pi/4 in three parts whose products with the octant are exact; above, by Payne and
// Hanek's: |x| = m 2^e times 160 bits of 2/pi from the bit that matters (those before give
// multiples of 4), as a product of 32-bit limbs in 64-bit integers, exact, whose bits below the
// point are the fraction of a quadrant. pi and 2/pi come from Machin's formula in bigints, to as
// many bits as the largest float64 needs (2/pi's first 264 bits are those of ../../gpu/trig.js).

import { factorial, horner64, literal64, NAN64 } from "./f64.js";

/** pi to `bits` bits after the point: floor(pi 2^bits), by Machin's formula, in a bigint. */
export function piBits(bits) {
    const guard = 64n;
    const scale = 1n << (BigInt(bits) + guard);
    // atan(1/n), scaled.
    const atanInverse = (n) => {
        const square = BigInt(n * n);
        let term = scale / BigInt(n);
        let sum = term;
        for (let k = 1n; term !== 0n; k++) {
            term /= square;
            sum += (k % 2n === 0n ? 1n : -1n) * (term / (2n * k + 1n));
        }
        return sum;
    };
    return (16n * atanInverse(5) - 4n * atanInverse(239)) >> guard;
}

// The bits of 2/pi after the point that the largest float64 reaches (its exponent's 971, then
// 160 bits, then a word), with 64 zero bits before them for the smallest exponents reduced here:
// words of 32 bits, as WGSL source.
const WORDS = 38;
const twoOverPi = (1n << BigInt(WORDS * 32 - 64 + 1 + 1216)) / piBits(1216);
export const TWO_OVER_PI_WORDS = Array.from({ "length": WORDS }, (_, k) => Number((twoOverPi >> BigInt(32 * (WORDS - 1 - k))) & 0xffffffffn));

// pi/4 in three parts: 30 bits, 30 bits, then the rest to float64's precision.
const pi = piBits(200);
const part = (from, to) => Number((pi >> BigInt(200 - to)) & ((1n << BigInt(to - from)) - 1n)) * 2 ** -to * 0.25;
const DP = [part(-2, 28), part(28, 58), Number((pi >> 80n) & ((1n << 62n) - 1n)) * 2 ** -120 * 0.25];

// pi/2 in two parts, the second what float64's pi/2 leaves out.
const HALF_PI = Math.PI / 2;
// pi/2 2^201 is pi 2^200; float64's pi/2 is a whole number times 2^-52.
const HALF_PI_LOW = Number(pi - (BigInt(HALF_PI * 2 ** 52) << 149n)) * 2 ** -201;

// sin r = r + r z S(z), cos r = 1 + z C(z), z = r^2: Taylor's series to r^19 and r^20.
const SINE = Array.from({ "length": 9 }, (_, k) => (k % 2 === 0 ? -1 : 1) / factorial(2 * k + 3));
const COSINE = Array.from({ "length": 10 }, (_, k) => (k % 2 === 0 ? -1 : 1) / factorial(2 * k + 2));

const window = Array.from({ "length": 5 }, (_, j) => `    let w${j} = u64(select((TWO_OVER_PI64[q + ${j}u] << s) | (TWO_OVER_PI64[q + ${j + 1}u] >> (32u - s)), TWO_OVER_PI64[q + ${j}u], s == 0u));`);
const products = Array.from({ "length": 5 }, (_, j) => [
    `    let a${j} = low * w${j};`,
    `    let b${j} = high * w${j};`,
    `    p${4 - j} = p${4 - j} + (a${j} & 0xffffffff);`,
    `    p${5 - j} = p${5 - j} + (a${j} >> 32) + (b${j} & 0xffffffff);`,
    `    p${6 - j} = p${6 - j} + (b${j} >> 32);`
]).flat();

export const TRIG64 = {
    // The reduction of |x| from 2^20 on: (r, quadrant).
    "reducedF64": {
        "source": [
            `var<private> TWO_OVER_PI64: array<u32, ${WORDS}> = array<u32, ${WORDS}>(${TWO_OVER_PI_WORDS.map((word) => `0x${word.toString(16)}u`).join(", ")});`,
            "fn reducedF64(a: f64) -> vec2<f64> {",
            "    let bits = bitcast<u64>(a);",
            "    let m = (bits & 0x000fffffffffffff) | 0x0010000000000000;",
            "    let high = m >> 32;",
            "    let low = m & 0xffffffff;",
            // The window starts at bit e - 1 of 2/pi (e = exponent - 1075), which is bit e + 62 of
            // the table, whose 64 zero bits come first.
            "    let start = u32(bits >> 52) - 1013u;",
            "    let q = start >> 5u;",
            "    let s = start & 31u;",
            ...window,
            ...Array.from({ "length": 7 }, (_, t) => `    var p${t}: u64 = 0;`),
            ...products,
            ...Array.from({ "length": 5 }, (_, t) => [`    p${t + 1} = p${t + 1} + (p${t} >> 32);`, `    p${t} = p${t} & 0xffffffff;`]).flat(),
            // The point is at bit 158: the two bits above it are the quadrant.
            "    var quadrant = u32(p4 >> 30) & 3u;",
            "    var fraction = ((p4 & 0x3fffffff) << 34) | (p3 << 2) | (p2 >> 30);",
            "    var lower = ((p2 & 0x3fffffff) << 2) | (p1 >> 30);",
            "    var side: f64 = 1.0;",
            "    if ((fraction >> 63) == 1) {",
            "        quadrant = quadrant + 1u;",
            "        side = -1.0;",
            "        fraction = ~fraction;",
            "        lower = ~lower & 0xffffffff;",
            "    }",
            `    let f = f64(fraction) * ${literal64(2 ** -64)} + f64(lower) * ${literal64(2 ** -96)};`,
            `    return vec2<f64>(side * (f * ${literal64(HALF_PI)} + f * ${literal64(HALF_PI_LOW)}), f64(quadrant & 3u));`,
            "}"
        ].join("\n")
    },
    // sin(x), or cos(x) where `cosine`.
    "trigF64": {
        "source": [
            "fn trigF64(x: f64, cosine: bool) -> f64 {",
            "    let bits = bitcast<u64>(x);",
            `    if ((bits & 0x7fffffffffffffff) >= 0x7ff0000000000000) { return ${NAN64}; }`,
            "    let a = bitcast<f64>(bits & 0x7fffffffffffffff);",
            "    var r: f64;",
            "    var quadrant: u32;",
            "    if (a < 1048576.0) {",
            `        var j = u32(a * ${literal64(4 / Math.PI)});`,
            "        j = j + (j & 1u);",
            "        let fj = f64(j);",
            `        r = ((a - fj * ${literal64(DP[0])}) - fj * ${literal64(DP[1])}) - fj * ${literal64(DP[2])};`,
            "        quadrant = j >> 1u;",
            "    } else {",
            "        let reduction = reducedF64(a);",
            "        r = reduction.x;",
            "        quadrant = u32(reduction.y);",
            "    }",
            "    quadrant = quadrant + select(0u, 1u, cosine);",
            "    let z = r * r;",
            `    var t = select(r + r * z * ${horner64(SINE, "z")}, 1.0 + z * ${horner64(COSINE, "z")}, (quadrant & 1u) == 1u);`,
            "    if ((quadrant & 2u) != 0u) { t = -t; }",
            "    return select(t, -t, !cosine && (bits >> 63) == 1);",
            "}"
        ].join("\n"),
        "uses": ["reducedF64"]
    }
};
