// GLSL for values of every dtype, through a Glsl (dialect.js), as Shader does in WGSL
// (webgpu/wgsl/shader.js): rounding a result to its dtype, widening a value to another type
// exactly, converting between dtypes as the host does (castValues() in core/dtype/values.js),
// the larger and smaller of two values, and the zero and smallest value of a dtype. On "webgl2"
// a dtype is calculated in float, int or uint (dtypes.js); on "webgl" every value is a float,
// and integers are whole floats, wrapped and saturated in float arithmetic.

import { getDType } from "../../../core/dtype/index.js";
import { floatRounding, tableRounding } from "./rounding.js";

// The zero of each GLSL type.
export const ZERO = { "float": "0.0", "int": "0", "uint": "0u" };

// A bool from a condition, in the type bools are calculated in (0 or 1).
export function boolOf(glsl, condition) {
    return glsl.version === 2 ? `(${condition} ? 1u : 0u)` : `(${condition} ? 1.0 : 0.0)`;
}

// The condition that a bool value is true.
export function isTrue(glsl, value) {
    return `${value} != ${glsl.version === 2 ? "0u" : "0.0"}`;
}

// The zero of a dtype's compute type.
function zeroOf(glsl, dtype) {
    return ZERO[glsl.computeOf(dtype)];
}

// The smallest value of a dtype, where reduceMax starts for an axis of size 0, as on the host.
export function smallestOf(glsl, dtype) {
    const { kind, bits, signed } = getDType(dtype);
    if (kind === "float") {
        return `${glsl.use("negativeInfinity")}()`;
    }
    if (kind === "int" && signed) {
        if (glsl.version === 1) {
            return `(${-(2 ** (bits - 1))}.0)`;
        }
        return bits === 32 ? "int(0x80000000u)" : `(${-(2 ** (bits - 1))})`;
    }
    return zeroOf(glsl, dtype);
}

// The larger of two values of a dtype's compute type; for floats, as Math.max finds it.
export function maxOf(glsl, a, b, dtype) {
    return glsl.layout(dtype).kind === "float" ? `${glsl.use("maxF32")}(${a}, ${b})` : `max(${a}, ${b})`;
}

// relu of a value of a compute type ("float", "int", "uint"); for floats with NaN and -0 kept, as
// on the host, on WebGL 2 decided on the bits (reluF32 of functions.js): drivers make max(x, 0.0)
// of `x < 0.0 ? 0.0 : x` (Mesa's and WebKit's do), and of a mask of the bits by that comparison
// (ANGLE's on D3D11), which loses both. WebGL 1 promises neither.
export function reluOf(glsl, x, type) {
    switch (type) {
        case "float":
            return glsl.version === 2 ? `${glsl.use("reluF32")}(${x})` : `(${x} < 0.0 ? 0.0 : ${x})`;
        case "int":
            return `max(${x}, 0)`;
        default:
            return x;
    }
}

// The smaller of two values of a dtype's compute type; for floats, as Math.min finds it.
export function minOf(glsl, a, b, dtype) {
    return glsl.layout(dtype).kind === "float" ? `${glsl.use("minF32")}(${a}, ${b})` : `min(${a}, ${b})`;
}

// glsl -> dtype name -> the name of its rounding function in that shader.
const roundings = new WeakMap();

// The function that rounds to a narrow float or a codebook, added to the shader once.
function roundingFunction(glsl, dtype, rounding) {
    if (!roundings.has(glsl)) {
        roundings.set(glsl, new Map());
    }
    const names = roundings.get(glsl);
    const key = getDType(dtype).name;
    if (!names.has(key)) {
        const name = `round${names.size}`;
        names.set(key, name);
        // What floatRounding() and tableRounding() call, added before them.
        if (rounding.kind === "float") {
            glsl.use("scaled");
            if (glsl.version === 1) {
                glsl.use("roundEvenF");
                glsl.use("infinity");
            }
        }
        if (glsl.version === 1) {
            glsl.use("isNaNF");
        }
        glsl.helper(name, () => (rounding.kind === "float" ? floatRounding(name, rounding, glsl.version) : tableRounding(name, rounding, glsl.version)));
    }
    return names.get(key);
}

// GLSL ES 1.00: a whole float wrapped to `bits` bits, as a typed array of them stores it. Exact
// for every whole float: x / 2^bits is, its floor is, and the difference is below 2^bits.
function wrapping(glsl, bits, signed) {
    const name = `wrap${signed ? "I" : "U"}${bits}`;
    const count = `${2 ** bits}.0`;
    return glsl.helper(name, () => (signed
        ? `float ${name}(float x) {\n    float r = x - ${count} * floor(x / ${count});\n    return r >= ${2 ** (bits - 1)}.0 ? r - ${count} : r;\n}`
        : `float ${name}(float x) {\n    return x - ${count} * floor(x / ${count});\n}`));
}

/**
 * Rounds a value calculated for a dtype to the values the dtype can hold. Native dtypes need
 * nothing; narrow integers wrap or saturate; narrow floats and codebooks round.
 */
export function round(glsl, expression, dtype) {
    const { rounding } = glsl.layout(dtype);
    if (rounding === null) {
        return expression;
    }
    switch (rounding.kind) {
        case "wrap": {
            const { bits, signed } = rounding;
            if (glsl.version === 1) {
                return `${wrapping(glsl, bits, signed)}(${expression})`;
            }
            // Without shifting a negative int right, which some drivers shift as a uint.
            const half = 2 ** (bits - 1);
            return signed ? `(int((uint(${expression}) + ${half}u) & ${2 ** bits - 1}u) - ${half})` : `((${expression}) & ${2 ** bits - 1}u)`;
        }
        case "clamp":
            return glsl.version === 2
                ? `clamp(${expression}, ${rounding.min}, ${rounding.max})`
                : `clamp(${expression}, ${rounding.min}.0, ${rounding.max}.0)`;
        default:
            return `${roundingFunction(glsl, dtype, rounding)}(${expression})`;
    }
}

/**
 * A value of dtype `from` (in the type it is calculated in) as another GLSL type, exactly where
 * that type holds it. `expression` must be an identifier or a read: it may be used twice. Floats
 * convert to integers as a typed array stores them: rounded toward zero and wrapped, NaN and
 * infinities as 0. On "webgl" every type is float: nothing changes.
 */
export function widen(glsl, expression, from, to) {
    const source = glsl.computeOf(from);
    if (source === to) {
        return expression;
    }
    switch (to) {
        case "float":
            // GLSL may round an integer beyond 2^24 either way; the host rounds to nearest. The
            // two 16-bit halves convert exactly, and their sum is rounded once.
            if (glsl.layout(from).kind === "bool") {
                return `float(${expression})`;
            }
            return source === "uint"
                ? `(float(${expression} >> 16u) * 65536.0 + float(${expression} & 65535u))`
                : `${glsl.use("intToFloat")}(${expression})`;
        case "int":
            return source === "uint" ? `int(${expression})` : `int(${glsl.use("wrapToU32")}(${expression}))`;
        default:
            return source === "int" ? `uint(${expression})` : `${glsl.use("wrapToU32")}(${expression})`;
    }
}

/**
 * Converts a value of one dtype to another, as castValues() in core/dtype/values.js does: to bool,
 * anything but zero is true; to a native integer, truncated and wrapped; to a packed dtype,
 * rounded to its nearest value and saturated.
 */
export function convert(glsl, expression, from, to) {
    const source = glsl.layout(from);
    const target = glsl.layout(to);
    if (target.kind === "bool") {
        if (source.kind === "bool") {
            return expression;
        }
        // NaN counts as true: on "webgl2" it is tested on the bits, since GLSL may assume that
        // there is no NaN.
        if (glsl.version === 2 && source.compute === "float") {
            return boolOf(glsl, `(floatBitsToUint(${expression}) & 0x7fffffffu) != 0u`);
        }
        return boolOf(glsl, `${expression} != ${ZERO[source.compute]}`);
    }
    if (target.rounding?.kind === "clamp") {
        const { min, max } = target.rounding;
        if (glsl.version === 1) {
            return source.kind === "float" ? `${glsl.use("clampToWhole")}(${expression}, ${min}.0, ${max}.0)` : `clamp(${expression}, ${min}.0, ${max}.0)`;
        }
        if (source.compute === "float") {
            return `${glsl.use("clampToInt")}(${expression}, ${min}, ${max})`;
        }
        return `clamp(${source.compute === "uint" ? `int(min(${expression}, 2147483647u))` : expression}, ${min}, ${max})`;
    }
    if (glsl.version === 1 && target.kind !== "float" && source.kind === "float") {
        // To a wrapping integer: rounded toward zero, then wrapped.
        return round(glsl, `${glsl.use("truncToWhole")}(${expression})`, to);
    }
    return round(glsl, widen(glsl, expression, from, target.compute), to);
}
