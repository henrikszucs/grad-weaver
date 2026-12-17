// Arithmetic in the PTX writer (writer.js), component by component: integer and float arithmetic,
// bitwise operations and shifts, comparisons, logical operations on predicates, select. Floats
// are rounded as IEEE 754 says (.rn, which ptxas never fuses into an fma, as the compiler's
// NoContraction asks) and keep subnormal numbers (no .ftz); but a division of f32s, which is
// div.full (within 2 ulps over the whole range, subnormal numbers kept): what SPIR-V promises of
// it is 2.5 ulps, and NVIDIA's Vulkan driver divides by a reciprocal, subnormal numbers flushed,
// where div.rn's corrections and call took ten instructions and more. An integer narrower than 32 bits is
// held extended in a 32-bit register, and extended again after an operation (normalize()). A
// division or remainder of an integer of 32 bits or fewer by a constant is written as NVIDIA's
// compiler writes it before PTX, which ptxas does not (it made a % 256 a division, with its float
// reciprocal and corrections): by a power of two a shift and a mask; unsigned by another constant
// a multiply-high (byConstant()).

import { Op } from "../../vulkan/spirv/enums.js";
import { bitType, opType, scalarOf } from "./types.js";

const FLOAT = { [Op.FAdd]: "add.rn", [Op.FSub]: "sub.rn", [Op.FMul]: "mul.rn", [Op.FDiv]: "div.rn" };
// Integer operations: their instruction, and the signedness they take where it matters.
const INTEGER = {
    [Op.IAdd]: ["add", "u"], [Op.ISub]: ["sub", "u"], [Op.IMul]: ["mul.lo", "u"], [Op.UDiv]: ["div", "u"], [Op.SDiv]: ["div", "s"],
    [Op.UMod]: ["rem", "u"], [Op.SRem]: ["rem", "s"], [Op.ShiftLeftLogical]: ["shl", "b"], [Op.ShiftRightLogical]: ["shr", "u"],
    [Op.ShiftRightArithmetic]: ["shr", "s"], [Op.BitwiseAnd]: ["and", "b"], [Op.BitwiseOr]: ["or", "b"], [Op.BitwiseXor]: ["xor", "b"]
};
// Comparisons: setp's comparison, and the signedness of an integer one ("b" where none matters).
const COMPARE = {
    [Op.IEqual]: ["eq", "b"], [Op.INotEqual]: ["ne", "b"], [Op.UGreaterThan]: ["gt", "u"], [Op.SGreaterThan]: ["gt", "s"],
    [Op.UGreaterThanEqual]: ["ge", "u"], [Op.SGreaterThanEqual]: ["ge", "s"], [Op.ULessThan]: ["lt", "u"], [Op.SLessThan]: ["lt", "s"],
    [Op.ULessThanEqual]: ["le", "u"], [Op.SLessThanEqual]: ["le", "s"], [Op.FOrdEqual]: ["eq"], [Op.FUnordEqual]: ["equ"],
    [Op.FOrdNotEqual]: ["ne"], [Op.FUnordNotEqual]: ["neu"], [Op.FOrdLessThan]: ["lt"], [Op.FUnordLessThan]: ["ltu"],
    [Op.FOrdGreaterThan]: ["gt"], [Op.FUnordGreaterThan]: ["gtu"], [Op.FOrdLessThanEqual]: ["le"], [Op.FUnordLessThanEqual]: ["leu"],
    [Op.FOrdGreaterThanEqual]: ["ge"], [Op.FUnordGreaterThanEqual]: ["geu"]
};
const LOGICAL = { [Op.LogicalAnd]: "and", [Op.LogicalOr]: "or", [Op.LogicalNotEqual]: "xor" };
const BOOL = { "kind": "bool" };

// The type of an integer instruction of `kind` ("u", "s", "b") on a scalar.
const integerType = (scalar, kind) => (kind === "b" ? bitType(scalar) : opType(scalar, kind === "s"));

/**
 * The lines of an unsigned or signed division or remainder (`name` "div" or "rem") of `a`, an
 * integer of 32 bits or fewer, by the constant `d` (2 or more; signed: a power of two) into `reg`,
 * or null where it has none here. Unsigned by a constant that is no power of two: Granlund and
 * Montgomery's (1994, figure 4.1), exact for every 32-bit value: with l = ceil(log2 d) and
 * m = floor(2^32 (2^l - d) / d) + 1, t = mulhi(m, a), the quotient is (t + ((a - t) >> 1)) >> (l - 1).
 * Signed, toward zero: a plus (a's sign bit, shifted down to the bits below the power) shifted.
 */
function byConstant(w, name, signed, a, d, reg) {
    const u32 = { "kind": "int", "width": 32, "signed": false };
    const power = Math.log2(d);
    const temp = () => w.reg(u32);
    const emit = (...lines) => lines.forEach((line) => w.emit(line));
    if (Number.isInteger(power)) {
        if (!signed) {
            w.emit(name === "div" ? `shr.u32 ${reg}, ${a}, ${power};` : `and.b32 ${reg}, ${a}, ${d - 1};`);
            return;
        }
        const [sign, bias, quotient] = [temp(), temp(), name === "div" ? reg : temp()];
        emit(`shr.s32 ${sign}, ${a}, 31;`, `shr.u32 ${sign}, ${sign}, ${32 - power};`, `add.u32 ${bias}, ${a}, ${sign};`, `shr.s32 ${quotient}, ${bias}, ${power};`);
        if (name === "rem") {
            emit(`shl.b32 ${quotient}, ${quotient}, ${power};`, `sub.u32 ${reg}, ${a}, ${quotient};`);
        }
        return;
    }
    const l = Math.ceil(Math.log2(d));
    const m = Number((2n ** 32n * (2n ** BigInt(l) - BigInt(d))) / BigInt(d) + 1n);
    const [t, half, quotient] = [temp(), temp(), name === "div" ? reg : temp()];
    emit(`mul.hi.u32 ${t}, ${a}, ${m};`, `sub.u32 ${half}, ${a}, ${t};`, `shr.u32 ${half}, ${half}, 1;`, `add.u32 ${half}, ${half}, ${t};`, `shr.u32 ${quotient}, ${half}, ${l - 1};`);
    if (name === "rem") {
        emit(`mul.lo.u32 ${quotient}, ${quotient}, ${d};`, `sub.u32 ${reg}, ${a}, ${quotient};`);
    }
}

/** Extends a narrow integer's register again as its type says, after an operation. */
export function normalize(w, scalar, reg) {
    if (scalar.kind !== "int" || scalar.width >= 32) {
        return;
    }
    if (scalar.signed) {
        w.emit(`shl.b32 ${reg}, ${reg}, ${32 - scalar.width};`);
        w.emit(`shr.s32 ${reg}, ${reg}, ${32 - scalar.width};`);
    } else {
        w.emit(`and.b32 ${reg}, ${reg}, ${2 ** scalar.width - 1};`);
    }
}

// The registers of an operand as `count` components (a scalar repeated where a vector is wanted).
const spread = (value, count) => (value.regs.length === 1 && count > 1 ? Array(count).fill(value.regs[0]) : value.regs);

/** Writes an arithmetic instruction; false for any other. */
export function arithmetic(w, scope, { opcode, type, result, operands }) {
    const resultType = w.module.types.get(type);
    const count = resultType?.kind === "vector" ? resultType.count : 1;
    const operand = (k) => spread(w.value(scope, operands[k]), count);
    // The second operand: a scalar constant as its literal (Writer.immediate()).
    const second = () => {
        const literal = w.immediate(operands[1]);
        return literal === null ? operand(1) : Array(count).fill(literal);
    };
    const define = (each) => {
        const regs = Array.from({ "length": count }, (_, k) => each(k, w.reg(scalarOf(resultType))));
        scope.values.set(result, { "type": resultType, regs });
    };
    if (Object.hasOwn(FLOAT, opcode)) {
        const [a, b] = [operand(0), second()];
        const type = opType(scalarOf(resultType));
        const name = opcode === Op.FDiv && type === "f32" ? "div.full" : FLOAT[opcode];
        define((k, reg) => (w.emit(`${name}.${type} ${reg}, ${a[k]}, ${b[k]};`), reg));
    } else if (Object.hasOwn(INTEGER, opcode)) {
        const [name, kind] = INTEGER[opcode];
        const scalar = scalarOf(resultType);
        const a = operand(0);
        let b = second();
        // A shift counts in 32 bits, whatever the count's type.
        if ((name === "shl" || name === "shr") && w.immediate(operands[1]) === null && scalarOf(w.value(scope, operands[1]).type).width === 64) {
            b = b.map((reg) => {
                const count = w.reg({ "kind": "int", "width": 32, "signed": false });
                w.emit(`cvt.u32.u64 ${count}, ${reg};`);
                return count;
            });
        }
        // A signed division by 1, which ptxas does not fold (a convolution's stride of 1, checked
        // with %: conv2dTranspose took 0.36 ms on "cuda", 0.25 without). Only that: folding the
        // rest by 1 too changed what ptxas made of a convolution, 0.29 ms became 0.34.
        const one = kind === "s" && w.immediate(operands[1]) === "1" ? { "div": a, "rem": Array(count).fill("0") }[name] : undefined;
        if (one !== undefined) {
            define((k, reg) => (w.emit(`mov.${bitType(scalar)} ${reg}, ${one[k]};`), reg));
            return true;
        }
        // By a constant: shifts, masks and multiplies (byConstant()); unsigned by any, signed by a
        // power of two.
        const constant = Number(w.immediate(operands[1]));
        const folded = (name === "div" || name === "rem") && scalar.width <= 32 && Number.isInteger(constant) && constant >= 2
            && (kind === "u" || Number.isInteger(Math.log2(constant)));
        if (folded) {
            define((k, reg) => (byConstant(w, name, kind === "s", a[k], constant, reg), normalize(w, scalar, reg), reg));
            return true;
        }
        define((k, reg) => (w.emit(`${name}.${integerType(scalar, kind)} ${reg}, ${a[k]}, ${b[k]};`), normalize(w, scalar, reg), reg));
    } else if (Object.hasOwn(COMPARE, opcode)) {
        const [comparison, kind] = COMPARE[opcode];
        const source = w.value(scope, operands[0]);
        const scalar = scalarOf(source.type);
        const [a, b] = [operand(0), second()];
        const of = scalar.kind === "float" ? opType(scalar) : integerType(scalar, kind);
        define((k, reg) => (w.emit(`setp.${comparison}.${of} ${reg}, ${a[k]}, ${b[k]};`), reg));
    } else if (Object.hasOwn(LOGICAL, opcode) || opcode === Op.LogicalEqual) {
        const [a, b] = [operand(0), operand(1)];
        define((k, reg) => {
            w.emit(`${LOGICAL[opcode] ?? "xor"}.pred ${reg}, ${a[k]}, ${b[k]};`);
            if (opcode === Op.LogicalEqual) {
                w.emit(`not.pred ${reg}, ${reg};`);
            }
            return reg;
        });
    } else if (opcode === Op.LogicalNot || opcode === Op.Not) {
        const a = operand(0);
        define((k, reg) => (w.emit(`not.${opcode === Op.Not ? bitType(scalarOf(resultType)) : "pred"} ${reg}, ${a[k]};`), normalize(w, scalarOf(resultType), reg), reg));
    } else if (opcode === Op.FNegate || opcode === Op.SNegate) {
        const a = operand(0);
        const scalar = scalarOf(resultType);
        define((k, reg) => (w.emit(`neg.${opcode === Op.FNegate ? opType(scalar) : opType(scalar, true)} ${reg}, ${a[k]};`), normalize(w, scalar, reg), reg));
    } else if (opcode === Op.IsNan || opcode === Op.IsInf) {
        const source = w.value(scope, operands[0]);
        const of = opType(scalarOf(source.type));
        const a = operand(0);
        define((k, reg) => {
            if (opcode === Op.IsNan) {
                w.emit(`setp.nan.${of} ${reg}, ${a[k]}, ${a[k]};`);
            } else {
                w.emit(`testp.infinite.${of} ${reg}, ${a[k]};`);
            }
            return reg;
        });
    } else if (opcode === Op.Select) {
        const condition = w.value(scope, operands[0]);
        const c = spread(condition, count);
        const [a, b] = [operand(1), operand(2)];
        const scalar = scalarOf(resultType);
        define((k, reg) => {
            if (scalar.kind === "bool") {
                w.emit(`@${c[k]} mov.pred ${reg}, ${a[k]};`);
                w.emit(`@!${c[k]} mov.pred ${reg}, ${b[k]};`);
            } else {
                w.emit(`selp.${bitType(scalar)} ${reg}, ${a[k]}, ${b[k]}, ${c[k]};`);
            }
            return reg;
        });
    } else if (opcode === Op.Any || opcode === Op.All) {
        const regs = w.value(scope, operands[0]).regs;
        const reg = w.reg(BOOL);
        w.emit(`mov.pred ${reg}, ${regs[0]};`);
        regs.slice(1).forEach((each) => w.emit(`${opcode === Op.Any ? "or" : "and"}.pred ${reg}, ${reg}, ${each};`));
        scope.values.set(result, { "type": resultType, "regs": [reg] });
    } else {
        return false;
    }
    return true;
}
