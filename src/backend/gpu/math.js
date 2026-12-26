// What the shaders of both GPU backends share for the math functions that WGSL and GLSL lack, or
// calculate too loosely (webgpu/wgsl/math.js, webgl/glsl/math.js): float32 literals, polynomials
// as text, the constants of sin and cos, the series of log1p and expm1 near 0, and the polynomials
// of WGSL's erf (WebGL's takes the reference's constants, ops/reference/functions.js, in float32).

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
 * erf in float32 without branches (webgpu/wgsl/math.js): below 1, x + x P(x^2); from 1, 1 -
 * exp(Q(|x| - `center`)) with x's sign, |x| from 4 on taken as 4, where erf rounds to 1. Each
 * polynomial's coefficients lowest first (P's first less 1), fitted to the reference's erf
 * (ops/reference/functions.js) toward the least largest error (weighted least squares by Lawson's
 * iterations) and rounded to float32. By fused multiply-adds in float32 (and exp correctly
 * rounded) it is within 1.71 ulp of it over float32's values, 1.0e-7 at most; fdlibm's formulas,
 * which the shaders took before (as WebGL's still do), within 0.84, but by rational functions in
 * three ranges, whose branches a GPU runs one after another where its invocations' values differ.
 * As the work that finishes a product (vulkan/kernels/finished-products.js), GELU took 2.06 ms
 * on the RTX 3090 where the product alone took 0.32 (ConvNeXt-Tiny's first stage, bfloat16).
 */
export const ERF_F32 = Object.freeze({
    "small": [0.12837912142276764, -0.3761235475540161, 0.11280413717031479, -0.02671774849295616, 0.0049248309805989265, -0.0005660307360813022],
    "large": [-7.806815147399902, -5.352680683135986, -0.9438923597335815, -0.010854246094822884, 0.002167089842259884, -0.00042821114766411483, 0.00006476842099800706, -0.000020285349819459952, 2.5178411533488543e-7],
    "center": 2.5
});

// A polynomial in `z` (WGSL), its coefficients lowest first, by fused multiply-adds.
export function hornerFma(coefficients, z) {
    return coefficients.slice(0, -1).reduceRight((inner, coefficient) => `fma(${inner}, ${z}, ${literal(coefficient)})`, literal(coefficients.at(-1)));
}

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
