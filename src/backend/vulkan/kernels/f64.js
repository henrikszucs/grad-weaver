// What the float helpers of the "vulkan" backend's kernels share (math64.js, trig64.js, shader.js,
// elementwise.js): float64 literals with every digit, polynomials by Horner's rule, NaN and
// infinity from their bits, and the tests of NaN and of finite floats on the bits, as the WGSL that
// the backend's compiler takes (../wgsl/).

// A float64 literal: a number with a point or an exponent, every digit kept.
export const literal64 = (value) => {
    const text = String(value);
    return /[.e]/.test(text) ? text : `${text}.0`;
};

// A polynomial in `z`, its coefficients lowest first, by Horner's rule.
export const horner64 = (coefficients, z) => coefficients.slice(0, -1).reduceRight((inner, coefficient) => `(${literal64(coefficient)} + ${z} * ${inner})`, literal64(coefficients.at(-1)));

export const factorial = (n) => (n <= 1 ? 1 : n * factorial(n - 1));

export const NAN64 = "bitcast<f64>(0x7ff8000000000000)";
export const INFINITY64 = "bitcast<f64>(0x7ff0000000000000)";

// True where the bits of a float64 (a u64) are NaN's.
export const isNaN64 = (bits) => `((${bits} & 0x7fffffffffffffff) > 0x7ff0000000000000)`;

// True where a float of a compute type (f32 or f64) is NaN, or is neither NaN nor infinite.
export const isNaNOf = (x, type) => (type === "f64" ? isNaN64(`bitcast<u64>(${x})`) : `((bitcast<u32>(${x}) & 0x7fffffffu) > 0x7f800000u)`);
// 1u where a value of a compute type is not zero (a NaN too), else 0u: `zero` is the type's.
export const truthOf = (x, type, zero) => {
    if (type === "f64") {
        return `select(0u, 1u, (bitcast<u64>(${x}) & 0x7fffffffffffffff) != 0)`;
    }
    return type === "f32" ? `select(0u, 1u, (bitcast<u32>(${x}) & 0x7fffffffu) != 0u)` : `select(0u, 1u, ${x} != ${zero})`;
};
export const isFiniteOf = (x, type) => (type === "f64" ? `((bitcast<u64>(${x}) & 0x7fffffffffffffff) < 0x7ff0000000000000)` : `((bitcast<u32>(${x}) & 0x7fffffffu) < 0x7f800000u)`);
