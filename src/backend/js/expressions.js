// The code of each element-wise op for the "js" emitter (emit.js): the expression of its result
// from the expressions of its operands, and how storing a number in a typed array of each dtype
// rounds it. A new element-wise op needs an entry in EXPRESSION to be fused on the CPU. Each gives
// bit for bit what the op's reference kernel gives; what Math lacks it calls from FUNCTIONS (as
// F.name), the reference kernels' own functions.

import { integerRange } from "../../core/dtype/index.js";
import { erf } from "../../ops/reference/functions.js";
import { wrapsAt32Bits } from "../../ops/reference/util.js";

// What storing a number in a typed array of each dtype does to it, as an expression.
export const STORE = {
    "float64": (e) => e,
    "float32": (e) => `Math.fround(${e})`,
    "int32": (e) => `(${e} | 0)`,
    "int16": (e) => `(${e} << 16 >> 16)`,
    "int8": (e) => `(${e} << 24 >> 24)`,
    "uint32": (e) => `(${e} >>> 0)`,
    "uint16": (e) => `(${e} & 65535)`,
    "uint8": (e) => `(${e} & 255)`,
    // Only produced by comparisons, logical ops, selections between booleans, and casts.
    "bool": (e) => e
};
if (typeof Math.f16round === "function") {
    STORE.float16 = (e) => `Math.f16round(${e})`;
}

// The expression of each op, from the expressions of its operands (always plain identifiers)
// and the dtype of its result. An op that needs statements first adds them to `lines`, with
// local names that start with `name`, the name of its result.
export const EXPRESSION = {
    "add": ([a, b]) => `${a} + ${b}`,
    "sub": ([a, b]) => `${a} - ${b}`,
    "mul": ([a, b], dtype) => (wrapsAt32Bits(dtype) ? `Math.imul(${a}, ${b})` : `${a} * ${b}`),
    "div": ([a, b]) => `${a} / ${b}`,
    "greater": ([a, b]) => `(${a} > ${b} ? 1 : 0)`,
    "maximum": ([a, b]) => `Math.max(${a}, ${b})`,
    "minimum": ([a, b]) => `Math.min(${a}, ${b})`,
    "neg": ([a]) => `-${a}`,
    "abs": ([a]) => `Math.abs(${a})`,
    "relu": ([a]) => `(${a} < 0 ? 0 : ${a})`,
    "sqrt": ([a]) => `Math.sqrt(${a})`,
    "exp": ([a]) => `Math.exp(${a})`,
    "log": ([a]) => `Math.log(${a})`,
    "tanh": ([a]) => `Math.tanh(${a})`,
    "pow": ([a, b]) => `Math.pow(${a}, ${b})`,
    "sin": ([a]) => `Math.sin(${a})`,
    "cos": ([a]) => `Math.cos(${a})`,
    "floor": ([a]) => `Math.floor(${a})`,
    "ceil": ([a]) => `Math.ceil(${a})`,
    // As roundEven() and remainder() (ops/reference/functions.js) calculate them.
    "round": ([a], dtype, name, lines) => {
        lines.push(`    const ${name}r = Math.round(${a});`);
        return `(${name}r - ${a} === 0.5 && ${name}r % 2 !== 0 ? ${name}r - 1 : ${name}r)`;
    },
    "mod": ([a, b], dtype, name, lines) => {
        lines.push(`    const ${name}m = ${a} % ${b};`);
        return `(${name}m !== 0 && (${b} < 0) !== (${name}m < 0) ? ${name}m + ${b} : ${name}m)`;
    },
    "sign": ([a]) => `Math.sign(${a})`,
    "erf": ([a]) => `F.erf(${a})`,
    "log1p": ([a]) => `Math.log1p(${a})`,
    "expm1": ([a]) => `Math.expm1(${a})`,
    "equal": ([a, b]) => `(${a} === ${b} ? 1 : 0)`,
    "logicalAnd": ([a, b]) => `(${a} !== 0 && ${b} !== 0 ? 1 : 0)`,
    "logicalOr": ([a, b]) => `(${a} !== 0 || ${b} !== 0 ? 1 : 0)`,
    "logicalNot": ([a]) => `(${a} === 0 ? 1 : 0)`,
    "isNaN": ([a]) => `(${a} !== ${a} ? 1 : 0)`,
    "isFinite": ([a]) => `(Number.isFinite(${a}) ? 1 : 0)`,
    "select": ([condition, a, b]) => `(${condition} ? ${a} : ${b})`,
    "cast": ([a]) => a,
    // The decomposition of sigmoid (ops/definitions/composite/softmax.js), rounded where it
    // stores values.
    "sigmoid": ([a], dtype, name, lines) => {
        const store = STORE[dtype];
        lines.push(`    const ${name}s = ${store(`Math.exp(-Math.abs(${a}))`)};`, `    const ${name}t = ${store(`${name}s + 1`)};`);
        return `(${a} > 0 ? ${store(`1 / ${name}t`)} : ${store(`${name}s / ${name}t`)})`;
    },
    // The decomposition of normalizeWith (ops/definitions/composite/normalize.js), rounded where
    // it stores values: (x - mean) / sqrt(spread) * scale + offset.
    "normalizeWith": ([x, scale, offset, mean, spread], dtype, name, lines) => {
        const store = STORE[dtype];
        lines.push(`    const ${name}q = ${store(`(${store(`${x} - ${mean}`)}) / ${store(`Math.sqrt(${spread})`)}`)};`);
        return `(${store(`${name}q * ${scale}`)}) + ${offset}`;
    }
};

// Composite ops whose code above holds only where every operand has the result's dtype (the
// dtypes inside their decomposition differ otherwise).
export const SAME_DTYPE = new Set(["sigmoid"]);

// The functions that generated code calls as F.name.
export const FUNCTIONS = Object.freeze({ erf });

// quantize for float32 operands, as the reference kernel calculates it: the quotient rounded to
// float32, then to the nearest integer (halfway cases to the even one), saturated; NaN gives 0.
EXPRESSION.quantize = ([x, scale], dtype, name, lines) => {
    const { smallest, largest } = integerRange(dtype);
    lines.push(`    const ${name}q = Math.fround(${x} / ${scale});`, `    const ${name}r = Math.round(${name}q);`);
    return `(${name}q !== ${name}q ? 0 : Math.min(${largest}, Math.max(${smallest}, ${name}r - ${name}q === 0.5 && ${name}r % 2 !== 0 ? ${name}r - 1 : ${name}r)))`;
};
