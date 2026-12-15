// The operators of the WGSL compiler: unary and binary, folded where every operand is a constant
// (constants.js), else written as SPIR-V instructions with WGSL's meaning where SPIR-V leaves it
// open: an integer divided by 0 is the dividend and its remainder 0, as are those of the
// quotient that overflows (the most negative by -1); a shift counts modulo the width; a float
// comparison is false for NaN but !=, which is true. Vectors meet scalars component by component
// in arithmetic, the scalar repeated.

import { Decoration, Op } from "../spirv/enums.js";
import { coerce, constantId, materialize, meet, typeOf, valueOf } from "./builder.js";
import { abstractOf, convertConstant, convertScalar, foldBinary, foldUnary } from "./constants.js";
import { WgslError } from "./lexer.js";
import { BOOL, concrete, isBool, isFloat, isSigned, scalarOf, U32, vector, withScalar } from "./types.js";

const ARITHMETIC = ["+", "-", "*", "/", "%"];
const COMPARISONS = ["==", "!=", "<", "<=", ">", ">="];

const FLOAT_OPS = {
    "+": Op.FAdd, "-": Op.FSub, "*": Op.FMul, "/": Op.FDiv, "%": Op.FRem, "==": Op.FOrdEqual, "!=": Op.FUnordNotEqual,
    "<": Op.FOrdLessThan, "<=": Op.FOrdLessThanEqual, ">": Op.FOrdGreaterThan, ">=": Op.FOrdGreaterThanEqual
};
const INT_OPS = { "+": Op.IAdd, "-": Op.ISub, "*": Op.IMul, "==": Op.IEqual, "!=": Op.INotEqual, "&": Op.BitwiseAnd, "|": Op.BitwiseOr, "^": Op.BitwiseXor, "<<": Op.ShiftLeftLogical };
const SIGNED_OPS = { "/": Op.SDiv, "%": Op.SRem, "<": Op.SLessThan, "<=": Op.SLessThanEqual, ">": Op.SGreaterThan, ">=": Op.SGreaterThanEqual, ">>": Op.ShiftRightArithmetic };
const UNSIGNED_OPS = { "/": Op.UDiv, "%": Op.UMod, "<": Op.ULessThan, "<=": Op.ULessThanEqual, ">": Op.UGreaterThan, ">=": Op.UGreaterThanEqual, ">>": Op.ShiftRightLogical };
const BOOL_OPS = { "==": Op.LogicalEqual, "!=": Op.LogicalNotEqual, "&": Op.LogicalAnd, "&&": Op.LogicalAnd, "|": Op.LogicalOr, "||": Op.LogicalOr, "^": Op.LogicalNotEqual };

/** The id of a constant of a concrete scalar or vector type, the scalar `value` in every component. */
export function splat(context, type, value) {
    const element = scalarOf(type);
    const one = convertScalar(value, abstractOf(value), element, true);
    return constantId(context, type.kind === "vector" ? { type, "constant": Array(type.count).fill(one) } : { "type": element, "constant": one });
}

// The id of a value as `type`: coerced, and a scalar repeated where `type` is a vector.
function operand(context, value, type) {
    if (value.type.kind === "scalar" && type.kind === "vector") {
        const id = operand(context, value, type.element);
        return context.f.result(Op.CompositeConstruct, typeOf(context, type), ...Array(type.count).fill(id));
    }
    return materialize(context, coerce(context, value, type));
}

/** A binary operation on two values (not && and ||, which evaluate.js keeps short). */
export function binary(context, op, leftValue, rightValue) {
    const left = valueOf(context, leftValue);
    let right = valueOf(context, rightValue);
    if (op === "<<" || op === ">>") {
        return shift(context, op, left, right);
    }
    let type = meet(left.type, right.type);
    if (left.constant !== undefined && right.constant !== undefined && left.type.kind === right.type.kind) {
        const folded = foldBinary(op, convertConstant(left, type), convertConstant(right, type));
        if (folded !== null) {
            return folded;
        }
    }
    type = concrete(type);
    const resultType = COMPARISONS.includes(op) ? withScalar(type, BOOL) : type;
    const element = scalarOf(type);
    let opcode;
    if (isBool(type)) {
        opcode = BOOL_OPS[op];
    } else if (isFloat(type)) {
        opcode = FLOAT_OPS[op];
    } else {
        opcode = INT_OPS[op] ?? (element.signed ? SIGNED_OPS : UNSIGNED_OPS)[op];
    }
    if (opcode === undefined || (!ARITHMETIC.includes(op) && left.type.kind !== right.type.kind)) {
        throw new WgslError(`No operator ${op} for ${left.type.name} and ${right.type.name}.`);
    }
    const a = operand(context, left, type);
    if ((op === "/" || op === "%") && !isFloat(type)) {
        right = { type, "id": safeDivisor(context, a, right, type) };
    }
    const b = operand(context, right, type);
    if (op === "%" && element.signed && !isFloat(type)) {
        // a - (a / b) b: NVIDIA's driver (621.01) calculates OpSRem and OpSMod as unsigned.
        const t = typeOf(context, type);
        return { "type": resultType, "id": context.f.result(Op.ISub, t, a, context.f.result(Op.IMul, t, context.f.result(Op.SDiv, t, a, b), b)) };
    }
    const id = context.f.result(opcode, typeOf(context, resultType), a, b);
    if (isFloat(type) && (op === "+" || op === "-" || op === "*")) {
        context.module.m.decorate(id, Decoration.NoContraction);
    }
    return { "type": resultType, id };
}

// The divisor of an integer division, 1 where WGSL's result is the dividend (by 0, and the most
// negative by -1), so that the division gives it: an id.
function safeDivisor(context, dividend, divisor, type) {
    const element = scalarOf(type);
    const known = divisor.constant !== undefined ? convertConstant(divisor, type).constant : undefined;
    const minusOne = element.signed ? (element.width === 64 ? -1n : -1) : undefined;
    if (known !== undefined && type.kind === "scalar" && known !== 0 && known !== 0n && known !== minusOne) {
        return operand(context, divisor, type);
    }
    const { f } = context;
    const bools = typeOf(context, withScalar(type, BOOL));
    const d = operand(context, divisor, type);
    let bad = f.result(Op.IEqual, bools, d, splat(context, type, 0n));
    if (element.signed) {
        const most = -(2n ** BigInt(element.width - 1));
        const overflows = f.result(Op.LogicalAnd, bools, f.result(Op.IEqual, bools, dividend, splat(context, type, most)), f.result(Op.IEqual, bools, d, splat(context, type, -1n)));
        bad = f.result(Op.LogicalOr, bools, bad, overflows);
    }
    return f.result(Op.Select, typeOf(context, type), bad, splat(context, type, 1n), d);
}

// A shift: of the left operand's type, by a u32 count taken modulo its width.
function shift(context, op, left, right) {
    if (left.constant !== undefined && right.constant !== undefined) {
        const folded = foldBinary(op, left, convertConstant(right, left.type, true));
        if (folded !== null) {
            return folded;
        }
    }
    const type = concrete(left.type);
    if (isFloat(type) || isBool(type)) {
        throw new WgslError(`No shift of ${type.name}.`);
    }
    const width = scalarOf(type).width;
    const countType = withScalar(type, U32);
    let count;
    if (right.constant !== undefined) {
        count = splat(context, countType, BigInt(convertConstant(right, U32, true).constant) % BigInt(width));
    } else {
        count = context.f.result(Op.BitwiseAnd, typeOf(context, countType), operand(context, right, countType), splat(context, countType, BigInt(width - 1)));
    }
    const opcode = op === "<<" ? Op.ShiftLeftLogical : (isSigned(type) ? Op.ShiftRightArithmetic : Op.ShiftRightLogical);
    return { type, "id": context.f.result(opcode, typeOf(context, type), operand(context, left, type), count) };
}

/** A unary operation: -, !, ~; & and * pass a reference through (arrayLength(&buffer)). */
export function unary(context, op, value) {
    if (op === "&" || op === "*") {
        if (!value.reference) {
            throw new WgslError(`${op} needs a reference.`);
        }
        return value;
    }
    const read = valueOf(context, value);
    if (read.constant !== undefined) {
        const folded = foldUnary(op, read);
        if (folded !== null) {
            return folded;
        }
    }
    const type = concrete(read.type);
    const id = materialize(context, read);
    let opcode;
    if (op === "!") {
        opcode = isBool(type) ? Op.LogicalNot : undefined;
    } else if (op === "~") {
        opcode = isBool(type) || isFloat(type) ? undefined : Op.Not;
    } else {
        opcode = isFloat(type) ? Op.FNegate : (isBool(type) ? undefined : Op.SNegate);
    }
    if (opcode === undefined) {
        throw new WgslError(`No operator ${op} for ${type.name}.`);
    }
    return { type, "id": context.f.result(opcode, typeOf(context, type), id) };
}

// vecN<bool> for a vector of N.
export const boolsLike = (type) => (type.kind === "vector" ? vector(type.count, BOOL) : BOOL);
