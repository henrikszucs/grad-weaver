// What the shaders of both GPU backends share for the math functions that WGSL and GLSL lack, or
// calculate too loosely (webgpu/wgsl/math.js, webgl/glsl/math.js): float32 literals, polynomials
// as text, the constants of sin and cos, and the series of log1p and expm1 near 0. erf's constants
// are the reference's (ops/reference/functions.js), which the shaders use in float32.

// A number as a float32 literal that WGSL and GLSL both read: with a point or an exponent.
export function literal(value) {
    const text = String(Math.fround(value));
    return /[.e]/.test(text) ? text : `${text}.0`;
}

// A polynomial in `z` (an identifier), its coefficients lowest first, by Horner's rule:
// c0 + z * (c1 + z * (...)).
export function horner(coefficients, z) {
    return coefficients.slice(0, -1).reduceRight((inner, coefficient) => `(${literal(coefficient)} + ${z} * ${inner})`, literal(coefficients.at(-1)));
}

/**
 * sin and cos as Cephes' sinf and cosf (S. L. Moshier) calculate them: |x| reduced by the nearest
 * even multiple j of pi/4 below it, in three parts whose products with j are exact while j is
 * below 2^16 (for |x| up to 8192 or so, where float32 holds x to within 2^-11 anyway), to r in
 * [-pi/4, pi/4]; then sin r or cos r by a polynomial, by the quadrant j / 2. GPUs' own sin and
 * cos are within 2^-11 of the result only between -pi and pi.
 */
export const TRIG = Object.freeze({
    // 4 / pi
    "octants": 1.27323954473516,
    // pi / 4 as the sum of the three
    "parts": [0.78515625, 2.4187564849853515625e-4, 3.77489497744594108e-8],
    // sin r = r + r z s(z) and cos r = 1 - z / 2 + z^2 c(z), with z = r^2
    "sine": [-1.6666654611e-1, 8.3321608736e-3, -1.9515295891e-4],
    "cosine": [4.166664568298827e-2, -1.388731625493765e-3, 2.443315711809948e-5]
});

/**
 * log1p and expm1 near 0, where a GPU's log, accurate only to about 2^-21 there (WGSL's promise),
 * would lose the digits that they keep. log(1 + x) = 2 atanh(s), with s = x / (2 + x), as
 * s (2 + w (2/3 + w (2/5 + ...))) with w = s^2: for x in `log1pRange` (1 + x between sqrt(1/2)
 * and sqrt(2)), |s| is below 0.172 and the terms left out below 2^-28 of the sum. exp(x) - 1 for
 * |x| below `expm1Below`, as x (1 + x (1/2 + x (1/6 + ...))): the terms left out are below 2^-30.
 * log2 of m between sqrt(1/2) and sqrt(2) the same way, with s = (m - 1) / (m + 1) (pow's).
 */
export const SERIES = Object.freeze({
    "log1pRange": [-0.29289, 0.41421],
    "log1p": [2, 2 / 3, 2 / 5, 2 / 7, 2 / 9],
    "log2": [2, 2 / 3, 2 / 5, 2 / 7, 2 / 9].map((coefficient) => coefficient / Math.LN2),
    "expm1Below": 0.5,
    "expm1": [1, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 720, 1 / 5040, 1 / 40320, 1 / 362880]
});

/**
 * The truncated remainder of floats, exactly (as JavaScript's %), with nothing but exact steps,
 * so that a compiler's rewriting of float arithmetic cannot change it: of |a| by d = |b|, s = d
 * doubled while it is at most half of r = |a|, then halved back to d, r less s wherever s fits.
 * Each subtraction is exact (Sterbenz: s <= r < 2s), and so is each doubling and halving. Each
 * loop takes at most MOD_STEPS turns: a float32 of normal d and finite r is at most 2^254 d.
 */
export const MOD_STEPS = 256;

// The reduced argument of TRIG, as text: |x| (`a`) less `j` (a float) times pi/4 in three parts.
export const reduced = (a, j) => `(((${a} - ${j} * ${literal(TRIG.parts[0])}) - ${j} * ${literal(TRIG.parts[1])}) - ${j} * ${literal(TRIG.parts[2])})`;

// sin r and cos r of a reduced argument `r` with z = r^2, as text.
export const sineOf = (r, z) => `(${horner(TRIG.sine, z)} * ${z} * ${r} + ${r})`;
export const cosineOf = (z) => `(${horner(TRIG.cosine, z)} * ${z} * ${z} - 0.5 * ${z} + 1.0)`;
