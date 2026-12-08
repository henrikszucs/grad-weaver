// The reduction of a large argument of sin and cos for the shaders of both GPU backends (Payne and
// Hanek's): |x| = m 2^e, with m a whole number below 2^24, times 2/pi, of which only the bits that
// reach below 4 matter, taken in 12-bit chunks. Every value on the way is a whole number below
// 2^24 times an exact power of two, held in a float, so that each product, sum and carry is
// exact: no rewriting of float arithmetic by a compiler can change it, and GLSL ES 1.00, without
// integers, runs it as WGSL and GLSL ES 3.00 do. The code is unrolled, with scalars rather than
// arrays, which GLSL ES 1.00 cannot index by a computed number. trigF32 (webgpu/wgsl/math.js,
// webgl/glsl/trig.js) uses it from |x| = TRIG_LARGE on, where Cephes' reduction (TRIG in math.js)
// loses digits.

import { literal } from "./math.js";

// Where the reduction of TRIG stops being exact enough.
export const TRIG_LARGE = 8192;

// 2/pi to 264 bits, in hexadecimal: the chunks of 12 bits are three digits each.
const TWO_OVER_PI = "A2F9836E4E441529FC2757D1F534DDC0DB6295993C439041FE5163ABDEBBC561B7";

// Chunks of 2/pi past the first that reaches below 4: enough that a fraction near 0 or 1 (2^-30
// or so at worst for a float32) keeps 24 bits.
const CHUNKS = 7;

// The last chunk a float32 needs: i0 + CHUNKS for its largest exponent, 104.
const LAST_CHUNK = Math.floor((104 + 23.5) / 12) + CHUNKS;

// The i-th chunk of 2/pi (from 1), 0 before the first.
const chunk = (i) => (i < 1 ? 0 : parseInt(TWO_OVER_PI.slice(3 * (i - 1), 3 * i), 16));

// The chunk at a float index `i` (text), among [low, high), as a tree of comparisons: chunks of
// constants that no shading language can index by a computed number in all its versions.
function chunkAt(dialect, i, low, high) {
    if (high - low === 1) {
        return literal(chunk(low));
    }
    const middle = (low + high) >> 1;
    return dialect.select(`${i} < ${literal(middle)}`, chunkAt(dialect, i, low, middle), chunkAt(dialect, i, middle, high));
}

/**
 * The lines of reducedF32(a), for a finite a >= TRIG_LARGE: the angle r in [-pi/4, pi/4] and the
 * quadrant q in 0 to 3 with a = r + q pi/2 (mod 2 pi), as a vector (r, q). `dialect`:
 * { head, constant(name, expression), variable(name, expression), select(condition, then, else),
 *   pow2(e) (an exact power of two of a whole float, as text), vector(r, q) (text),
 *   split: lines that set the floats m and e, with a = m 2^e and 2^23 <= m < 2^24 }.
 */
export function reductionLines(dialect) {
    const { constant, variable } = dialect;
    const limbs = CHUNKS + 5;
    const lines = [dialect.head, ...dialect.split];
    lines.push(
        constant("mh", "floor(m * 0.000244140625)"),
        constant("ml", "m - mh * 4096.0"),
        // The chunk i0 with u = e - 12 i0 in [-23, -12]: from i0 - 2 on, terms reach below 4.
        // (A half more than a whole number, times 1/12, is never near a whole number.)
        constant("i0", `floor((e + 23.5) * ${literal(1 / 12)})`),
        constant("u", "e - 12.0 * i0")
    );
    for (let k = 0; k < limbs; k++) {
        lines.push(variable(`l${k}`, "0.0"));
    }
    // m c_i 2^(12 j) for j = i0 + CHUNKS - i, in limbs of 12 bits: mh c_i and ml c_i are below 2^24.
    for (let j = 0; j <= CHUNKS + 2; j++) {
        lines.push(
            constant(`c${j}`, chunkAt(dialect, `(i0 + ${literal(CHUNKS - j)})`, -1, LAST_CHUNK + 1)),
            constant(`ph${j}`, `mh * c${j}`),
            constant(`pl${j}`, `ml * c${j}`),
            constant(`phh${j}`, `floor(ph${j} * 0.000244140625)`),
            constant(`plh${j}`, `floor(pl${j} * 0.000244140625)`),
            `    l${j} = l${j} + (pl${j} - plh${j} * 4096.0);`,
            `    l${j + 1} = l${j + 1} + plh${j} + (ph${j} - phh${j} * 4096.0);`,
            `    l${j + 2} = l${j + 2} + phh${j};`
        );
    }
    for (let k = 0; k < limbs - 1; k++) {
        lines.push(constant(`carry${k}`, `floor(l${k} * 0.000244140625)`), `    l${k} = l${k} - carry${k} * 4096.0;`, `    l${k + 1} = l${k + 1} + carry${k};`);
    }
    // The point is (12 CHUNKS - u) bits up: limbs shifted down by s = -u - 12 bits put it at limb
    // CHUNKS + 1, whose two lowest bits are the quadrant.
    lines.push(constant("down", dialect.pow2("u + 12.0")), constant("whole", dialect.pow2("-u - 12.0")), constant("up", dialect.pow2("u + 24.0")));
    for (let k = 0; k <= CHUNKS + 1; k++) {
        lines.push(variable(`f${k}`, `floor(l${k} * down) + (l${k + 1} - floor(l${k + 1} * down) * whole) * up`));
    }
    lines.push(variable("q", `f${CHUNKS + 1} - 4.0 * floor(f${CHUNKS + 1} * 0.25)`), variable("side", "1.0"));
    // A fraction of a half or more is taken from the next quadrant: 1 - f, exactly, limb by limb.
    lines.push(`    if (f${CHUNKS} >= 2048.0) {`, "        q = q + 1.0;", "        side = -1.0;");
    for (let k = 0; k <= CHUNKS; k++) {
        lines.push(`        f${k} = 4095.0 - f${k};`);
    }
    lines.push("        f0 = f0 + 1.0;");
    for (let k = 0; k < CHUNKS; k++) {
        lines.push(`        if (f${k} >= 4096.0) {`, `            f${k} = f${k} - 4096.0;`, `            f${k + 1} = f${k + 1} + 1.0;`, "        }");
    }
    lines.push("    }");
    // The fraction, smallest limb first, times pi/2 in two parts.
    lines.push(variable("fraction", "0.0"));
    for (let k = 0; k <= CHUNKS; k++) {
        lines.push(`    fraction = fraction + f${k} * ${literal(2 ** (12 * (k - CHUNKS - 1)))};`);
    }
    const halfPi = Math.fround(Math.PI / 2);
    lines.push(
        constant("r", `side * (fraction * ${literal(halfPi)} + fraction * ${literal(Math.PI / 2 - halfPi)})`),
        `    return ${dialect.vector("r", "q - 4.0 * floor(q * 0.25)")};`,
        "}"
    );
    return lines;
}
