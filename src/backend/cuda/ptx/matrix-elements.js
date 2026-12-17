// Work on each element of a cooperative matrix in the PTX writer (index.js), after
// SPV_NV_cooperative_matrix2 (the WGSL compiler's subgroupMatrixElementwise and
// subgroupMatrixConvert: ../../vulkan/wgsl/matrices.js), on the fragments of the tensor cores
// (matrices.js), where each lane knows the row and the column of each register it holds:
// - OpCooperativeMatrixPerElementOpNV: the function, inlined once for each of a matrix of sums' 8
//   registers, given the register's row and column (from the lane's g and t), its value, and the
//   register at the same place of each extra matrix (other extra operands as they are);
// - OpFConvert of a matrix of sums into a left matrix of 16-bit floats: its pairs of registers
//   (g, 2t) and (g, 2t + 1), and the same 8 rows and columns on, are a left fragment's registers,
//   each two values rounded to nearest by cvt.rn.bf16x2 (or f16x2). No value moves between lanes.

import { Op } from "../../vulkan/spirv/enums.js";
import { inline } from "./control.js";
import { laneOf, placeOf, USE } from "./matrices.js";

const U32 = { "kind": "int", "width": 32, "signed": false };
const F32 = { "kind": "float", "width": 32 };

// The register of a lane's row or column a [g, t, constant] term of placeOf() gives.
function placeReg(w, [byG, byT, constant]) {
    const { g, t } = laneOf(w);
    const reg = w.reg(U32);
    w.emit(byG === 1 ? `add.u32 ${reg}, ${g}, ${constant};` : `mad.lo.u32 ${reg}, ${t}, ${byT}, ${constant};`);
    return reg;
}

/** Writes per-element work on a matrix, or a matrix's conversion to a left one; false for any other. */
export function matrixElementInstruction(w, scope, { opcode, type, result, operands }) {
    const resultType = type === undefined ? null : w.module.types.get(type);
    if (resultType?.kind !== "matrix" || (opcode !== Op.CooperativeMatrixPerElementOpNV && opcode !== Op.FConvert)) {
        return false;
    }
    const matrix = w.value(scope, operands[0]);
    if (matrix.type.use !== USE.result) {
        throw new Error("SPIR-V to PTX: work on each element is of a cooperative matrix of sums.");
    }
    if (opcode === Op.FConvert) {
        if (resultType.use !== USE.left || resultType.component.width !== 16) {
            throw new Error("SPIR-V to PTX: a matrix of sums is converted to a left matrix of 16-bit floats alone.");
        }
        const kind = resultType.component.encoding === 0 ? "bf16x2" : "f16x2";
        const regs = w.regsOf(resultType);
        regs.forEach((reg, q) => w.emit(`cvt.rn.${kind}.f32 ${reg}, ${matrix.regs[2 * q + 1]}, ${matrix.regs[2 * q]};`));
        scope.values.set(result, { "type": resultType, regs });
        return true;
    }
    const callee = w.module.functions.find((fn) => fn.id === operands[1]);
    const extras = operands.slice(2).map((id) => w.value(scope, id));
    const regs = matrix.regs.map((reg, q) => {
        const place = placeOf(USE.result, q, 0);
        const at = (extra) => (extra.type?.kind === "matrix" ? { "type": F32, "regs": [extra.regs[q]] } : extra);
        const args = [{ "type": U32, "regs": [placeReg(w, place.row)] }, { "type": U32, "regs": [placeReg(w, place.column)] }, { "type": F32, "regs": [reg] }, ...extras.map(at)];
        return inline(w, callee, args).regs[0];
    });
    scope.values.set(result, { "type": resultType, regs });
    return true;
}
