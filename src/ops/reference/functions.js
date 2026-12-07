// Functions that JavaScript's Math lacks, which the reference kernels of ops/definitions/math.js
// calculate, and which the "js" emitter's generated code calls (or writes out) the same way, so
// that the two agree bit for bit: erf, the nearest integer with halfway cases to the even one, and
// the floored remainder. The coefficients of erf are exported for the GPU shaders, which calculate
// it with the same formulas in float32.

// erf as fdlibm (and so most C libraries) calculates it, in doubles (FreeBSD msun's s_erf.c): an
// odd rational function below 0.84375, erf(1) plus a rational function of |x| - 1 below 1.25,
// 1 - exp(-x^2 - 0.5625 + R/S) / |x| up to 6 (with R/S a rational function of 1/x^2, of two kinds
// below and above 1/0.35), and 1 or -1 beyond. Each polynomial's coefficients, lowest first.
export const ERF = Object.freeze({
    "erx": 8.45062911510467529297e-01,
    "efx": 1.28379167095512586316e-01,
    "efx8": 1.02703333676410069053e+00,
    "pp": [1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02, -5.77027029648944159157e-03, -2.37630166566501626084e-05],
    "qq": [1, 3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03, 1.32494738004321644526e-04, -3.96022827877536812320e-06],
    "pa": [-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01, 3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02, -2.16637559486879084300e-03],
    "qa": [1, 1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02, 1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02],
    "ra": [-9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01, -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02, -8.12874355063065934246e+01, -9.81432934416914548592e+00],
    "sa": [1, 1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02, 6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02, 6.57024977031928170135e+00, -6.04244152148580987438e-02],
    "rb": [-9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01, -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03, -4.83519191608651397019e+02],
    "sb": [1, 3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03, 3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02, -2.24409524465858183362e+01],
    // Where the two kinds of R/S meet: 1/0.35 as fdlibm compares it, on the high word of the
    // double (0x4006DB6E).
    "split": 2 * (1 + 0x6db6e / 2 ** 20)
});

// A polynomial's value at z, by Horner's rule, from its highest coefficient down: as fdlibm
// nests it, pp0 + z * (pp1 + z * (...)).
function horner(coefficients, z) {
    let value = coefficients[coefficients.length - 1];
    for (let k = coefficients.length - 2; k >= 0; k--) {
        value = coefficients[k] + z * value;
    }
    return value;
}

export function erf(x) {
    const a = Math.abs(x);
    if (!(a < Infinity)) {
        return a === Infinity ? Math.sign(x) : x;
    }
    if (a < 0.84375) {
        if (a < 2 ** -28) {
            // Below 2^-1015, x / 8 would lose bits: scaled up first.
            return a < 2 ** -1015 ? 0.125 * (8 * x + ERF.efx8 * x) : x + ERF.efx * x;
        }
        const z = x * x;
        return x + x * (horner(ERF.pp, z) / horner(ERF.qq, z));
    }
    if (a < 1.25) {
        const s = a - 1;
        const quotient = horner(ERF.pa, s) / horner(ERF.qa, s);
        return x >= 0 ? ERF.erx + quotient : -ERF.erx - quotient;
    }
    if (a >= 6) {
        return x > 0 ? 1 : -1;
    }
    const s = 1 / (a * a);
    const [r, t] = a < ERF.split ? [horner(ERF.ra, s), horner(ERF.sa, s)] : [horner(ERF.rb, s), horner(ERF.sb, s)];
    // a with the low 32 bits of the double cleared (fdlibm's SET_LOW_WORD), so that z * z is
    // exact: a in [1.25, 6) has its leading bit at 2^0, 2^1 or 2^2.
    const scale = a < 2 ? 2 ** 20 : (a < 4 ? 2 ** 19 : 2 ** 18);
    const z = Math.floor(a * scale) / scale;
    const tail = Math.exp(-z * z - 0.5625) * Math.exp((z - a) * (z + a) + r / t);
    return x >= 0 ? 1 - tail / a : tail / a - 1;
}

// The nearest integer, halfway cases to the even one, as PyTorch, NumPy and WGSL round; -0 for a
// negative x that rounds to 0. Math.round takes halfway cases up, so one of them that it took to
// an odd integer is taken back down. r - x is exact.
export function roundEven(x) {
    const r = Math.round(x);
    return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// The floored remainder, which has the sign of b, as PyTorch's remainder calculates it: the
// truncated one (JavaScript's %, which is exact), moved into b's side where it is on the other.
// A remainder of 0 keeps the sign of a; by 0 it is NaN (0 in an integer dtype).
export function remainder(a, b) {
    const m = a % b;
    return m !== 0 && (b < 0) !== (m < 0) ? m + b : m;
}
