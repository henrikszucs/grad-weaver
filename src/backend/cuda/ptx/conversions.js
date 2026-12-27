// Conversions in the PTX writer (writer.js): floats to integers (rounded toward zero, which PTX
// saturates, NaN to 0, as the compiler has already clamped them), integers to floats (rounded to
// nearest), floats to floats, integers to wider or narrower integers, and bitcasts. A narrow
// integer is held extended in 32 bits: converted, it is extended again at its own width as the
// conversion says (UConvert of an i8 -1 is 255), then at the result's. A 32-bit integer widened to
// 64 bits keeps its 32 bits beside (narrow), which an address multiplies wide (memory.js).

import { Op } from "../../vulkan/spirv/enums.js";
import { normalize } from "./arithmetic.js";
import { opType, scalarOf } from "./types.js";

const U32 = { "kind": "int", "width": 32, "signed": false };

// A narrow integer's register extended at its own width, signed or not, into a new 32-bit one.
function extended(w, scalar, reg, signed) {
    if (scalar.width >= 32) {
        return reg;
    }
    const out = w.reg(U32);
    w.emit(`mov.b32 ${out}, ${reg};`);
    normalize(w, { ...scalar, signed }, out);
    return out;
}

// Converts one scalar register from `from` to `to`.
function convert(w, opcode, from, to, reg) {
    const out = w.reg(to);
    if (opcode === Op.ConvertFToU || opcode === Op.ConvertFToS) {
        const wide = { ...to, "width": Math.max(to.width, 32) };
        w.emit(`cvt.rzi.${opType(wide)}.${opType(from)} ${out}, ${reg};`);
        normalize(w, to, out);
    } else if (opcode === Op.ConvertUToF || opcode === Op.ConvertSToF) {
        const signed = opcode === Op.ConvertSToF;
        const source = extended(w, from, reg, signed);
        w.emit(`cvt.rn.${opType(to)}.${opType({ ...from, "width": Math.max(from.width, 32) }, signed)} ${out}, ${source};`);
    } else if (opcode === Op.FConvert) {
        // Wider holds every value: no rounding to say.
        w.emit(`cvt${to.width < from.width ? ".rn" : ""}.${opType(to)}.${opType(from)} ${out}, ${reg};`);
    } else {
        const signed = opcode === Op.SConvert;
        const source = extended(w, from, reg, signed);
        if (to.width === 64 && from.width < 64) {
            w.emit(`cvt.${signed ? "s64.s32" : "u64.u32"} ${out}, ${source};`);
        } else if (to.width < 64 && from.width === 64) {
            w.emit(`cvt.u32.u64 ${out}, ${source};`);
            normalize(w, to, out);
        } else {
            w.emit(`mov.b${to.width === 64 ? 64 : 32} ${out}, ${source};`);
            normalize(w, to, out);
        }
    }
    return out;
}

// The bits a register of a scalar holds: a narrow integer is held in 32.
const heldBits = (scalar) => (scalar.kind === "float" || scalar.width === 64 ? scalar.width : 32);

// A bitcast's registers, from a value's to `type`'s, of the same size in all: component by
// component, or a wide value into two halves (low first) or back.
function bitcast(w, value, type) {
    const from = scalarOf(value.type);
    const to = scalarOf(type);
    const regs = w.regsOf(type);
    if (from.width === to.width) {
        value.regs.forEach((reg, k) => {
            if (heldBits(from) === heldBits(to)) {
                w.emit(`mov.b${heldBits(to)} ${regs[k]}, ${reg};`);
            } else {
                // float16 (16 bits) and a 16-bit integer (held in 32).
                w.emit(heldBits(to) === 32 ? `cvt.u32.u16 ${regs[k]}, ${reg};` : `cvt.u16.u32 ${regs[k]}, ${reg};`);
            }
            normalize(w, to, regs[k]);
        });
    } else if (from.width === 2 * to.width && heldBits(to) === to.width) {
        value.regs.forEach((reg, k) => w.emit(`mov.b${from.width} {${regs[2 * k]}, ${regs[2 * k + 1]}}, ${reg};`));
    } else if (2 * from.width === to.width && heldBits(from) === from.width) {
        regs.forEach((reg, k) => w.emit(`mov.b${to.width} ${reg}, {${value.regs[2 * k]}, ${value.regs[2 * k + 1]}};`));
    } else {
        throw new Error(`SPIR-V to PTX: no bitcast of ${value.regs.length} ${from.kind}${from.width} to ${regs.length} ${to.kind}${to.width}.`);
    }
    return regs;
}

/** Writes a conversion; false for any other instruction. */
export function conversion(w, scope, { opcode, type, result, operands }) {
    const CONVERSIONS = [Op.ConvertFToU, Op.ConvertFToS, Op.ConvertUToF, Op.ConvertSToF, Op.FConvert, Op.UConvert, Op.SConvert];
    const resultType = w.module.types.get(type);
    if (CONVERSIONS.includes(opcode)) {
        const value = w.value(scope, operands[0]);
        const [from, to] = [scalarOf(value.type), scalarOf(resultType)];
        const converted = { "type": resultType, "regs": value.regs.map((reg) => convert(w, opcode, from, to, reg)) };
        if ((opcode === Op.UConvert || opcode === Op.SConvert) && from.width === 32 && to.width === 64 && value.regs.length === 1) {
            // The 32 bits, signed or not, and of a signed sum of a constant its parts (arithmetic.js).
            converted.narrow = { "regs": value.regs, "signed": opcode === Op.SConvert, "sum": opcode === Op.SConvert ? value.sum : undefined };
        }
        scope.values.set(result, converted);
        return true;
    }
    if (opcode === Op.Bitcast) {
        scope.values.set(result, { "type": resultType, "regs": bitcast(w, w.value(scope, operands[0]), resultType) });
        return true;
    }
    return false;
}
