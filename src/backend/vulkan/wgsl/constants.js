// Constant values of the WGSL compiler, folded in JavaScript where every operand is known: the
// abstract literals (integers as bigints, exactly; floats as doubles) and concrete constants,
// which wrap and round as the GPU's arithmetic does (integers modulo their width, floats to their
// width with Math.fround and Math.f16round, which round a double once, as IEEE 754 does). A
// constant is { type, constant }: a scalar's value is a number, a bigint (64-bit and abstract
// integers) or a boolean; a vector's an array of its components' values.

import { WgslError } from "./lexer.js";
import { ABSTRACT_FLOAT, ABSTRACT_INT, BOOL, scalarOf, vector } from "./types.js";

// A number rounded to a float type's width.
export function roundFloat(width, value) {
    if (width === 32) {
        return Math.fround(value);
    }
    return width === 16 ? Math.f16round(value) : value;
}

// An integer (number or bigint) wrapped to an integer type: a number up to 32 bits, a bigint of
// 64 bits.
export function wrapInteger(type, value) {
    const big = BigInt(value);
    const wrapped = type.signed ? BigInt.asIntN(type.width, big) : BigInt.asUintN(type.width, big);
    return type.width === 64 ? wrapped : Number(wrapped);
}

/**
 * A scalar constant converted to another scalar type as a conversion of WGSL does (`explicit`:
 * u32(x)): floats to integers rounded toward zero and saturated, NaN as 0; integers to integers
 * wrapped; to bool, anything but zero. Implicitly (an abstract value meeting a concrete one), an
 * integer out of the type's range is an error, as in WGSL.
 */
export function convertScalar(value, from, to, explicit) {
    if (to.scalar === "bool") {
        return from.scalar === "bool" ? value : (typeof value === "bigint" ? value !== 0n : value !== 0);
    }
    if (from.scalar === "bool") {
        return convertScalar(value ? 1n : 0n, ABSTRACT_INT, to, true);
    }
    if (to.scalar === "float" || to.scalar === "abstract-float") {
        return roundFloat(to.width, Number(value));
    }
    if (to.scalar === "abstract-int") {
        if (typeof value !== "bigint") {
            throw new WgslError(`${value} is not an abstract integer.`);
        }
        return value;
    }
    let whole;
    if (typeof value === "bigint") {
        whole = value;
    } else if (Number.isNaN(value)) {
        whole = 0n;
    } else {
        const limit = to.signed ? 2 ** (to.width - 1) : 2 ** to.width;
        const low = to.signed ? -limit : 0;
        whole = BigInt(Math.trunc(Math.min(Math.max(value, low), limit - 1)));
        if (!explicit) {
            throw new WgslError(`The float ${value} cannot become ${to.name} without a conversion.`);
        }
    }
    if (!explicit && from.scalar === "abstract-int") {
        const fits = to.signed ? BigInt.asIntN(to.width, whole) === whole : BigInt.asUintN(to.width, whole) === whole;
        if (!fits) {
            throw new WgslError(`The literal ${whole} is out of the range of ${to.name}.`);
        }
    }
    return wrapInteger(to, whole);
}

// A constant of a scalar or vector type as another, component by component.
export function convertConstant({ type, constant }, to, explicit = false) {
    if (type === to) {
        return { type, constant };
    }
    if (type.kind === "vector" || to.kind === "vector") {
        const components = type.kind === "vector" ? constant : Array(to.count).fill(constant);
        const element = scalarOf(to);
        return { "type": to, "constant": components.map((value) => convertScalar(value, scalarOf(type), element, explicit)) };
    }
    return { "type": to, "constant": convertScalar(constant, type, to, explicit) };
}

// An integer division or remainder of bigints, as WGSL defines them where the divisor is 0 (the
// dividend, and 0) or the quotient overflows (the dividend, and 0).
function integerDivision(op, a, b, type) {
    const overflows = type.scalar === "int" && type.signed && b === -1n && a === -(2n ** BigInt(type.width - 1));
    if (b === 0n || overflows) {
        return op === "/" ? a : 0n;
    }
    return op === "/" ? a / b : a % b;
}

// One operation on scalar constants of one type (`type`, the operands'); null where it does not
// fold. Integers are calculated as bigints and wrapped; floats as doubles and rounded.
function foldScalar(op, a, b, type) {
    if (["==", "!="].includes(op)) {
        return { "type": BOOL, "constant": (a === b) === (op === "==") };
    }
    if (["<", "<=", ">", ">="].includes(op)) {
        const result = { "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b }[op];
        return { "type": BOOL, "constant": result };
    }
    if (type.scalar === "bool") {
        const result = { "&&": a && b, "||": a || b, "&": a && b, "|": a || b, "^": a !== b }[op];
        return result === undefined ? null : { type, "constant": result };
    }
    if (type.scalar === "float" || type.scalar === "abstract-float") {
        const result = { "+": a + b, "-": a - b, "*": a * b, "/": a / b, "%": a % b }[op];
        return result === undefined ? null : { type, "constant": roundFloat(type.width, result) };
    }
    const x = BigInt(a);
    let y = BigInt(b);
    let result;
    switch (op) {
        case "+": result = x + y; break;
        case "-": result = x - y; break;
        case "*": result = x * y; break;
        case "/":
        case "%":
            result = integerDivision(op, x, y, type);
            break;
        case "&": result = x & y; break;
        case "|": result = x | y; break;
        case "^": result = x ^ y; break;
        case "<<":
        case ">>":
            y = type.scalar === "abstract-int" ? y : y & BigInt(type.width - 1);
            result = op === "<<" ? x << y : x >> y;
            break;
        default:
            return null;
    }
    return { type, "constant": type.scalar === "abstract-int" ? result : wrapInteger(type, result) };
}

/** A binary operation on two constants of one type, folded: a constant, or null. */
export function foldBinary(op, left, right) {
    const { type } = left;
    if (type.kind === "vector") {
        const parts = left.constant.map((value, index) => foldScalar(op, value, right.constant[index], type.element));
        if (parts.some((part) => part === null)) {
            return null;
        }
        return { "type": vector(type.count, parts[0].type), "constant": parts.map((part) => part.constant) };
    }
    return type.kind === "scalar" ? foldScalar(op, left.constant, right.constant, type) : null;
}

/** A unary operation on a constant, folded: a constant, or null. */
export function foldUnary(op, { type, constant }) {
    const one = (value, element) => {
        switch (op) {
            case "-":
                if (element.scalar === "bool") {
                    return undefined;
                }
                return element.scalar === "float" || element.scalar === "abstract-float" ? -value : (element.scalar === "abstract-int" ? -value : wrapInteger(element, -BigInt(value)));
            case "!":
                return element.scalar === "bool" ? !value : undefined;
            case "~":
                return element.scalar === "int" ? wrapInteger(element, ~BigInt(value)) : (element.scalar === "abstract-int" ? ~value : undefined);
            default:
                return undefined;
        }
    };
    const element = scalarOf(type);
    const result = type.kind === "vector" ? constant.map((value) => one(value, element)) : one(constant, element);
    return [result].flat().includes(undefined) ? null : { type, "constant": result };
}

// The abstract type of a literal's value.
export const abstractOf = (value) => (typeof value === "bigint" ? ABSTRACT_INT : ABSTRACT_FLOAT);
