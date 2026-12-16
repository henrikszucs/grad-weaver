// The subgroup's instructions in the PTX writer (index.js), a warp being the subgroup: a shuffle of
// a value of 32 bits with the lane whose index differs by a mask (SPIR-V's
// OpGroupNonUniformShuffleXor, the compiler's subgroupShuffleXor), as shfl.sync.bfly. The barrier
// of a subgroup is memory.js's (bar.warp.sync).

import { Op } from "../../vulkan/spirv/enums.js";

/** Writes an instruction of the subgroup; false for any other. */
export function subgroupInstruction(w, scope, { opcode, type, result, operands }) {
    if (opcode !== Op.GroupNonUniformShuffleXor) {
        return false;
    }
    const resultType = w.module.types.get(type);
    const [value, mask] = [w.value(scope, operands[1]).regs[0], w.immediate(operands[2]) ?? w.value(scope, operands[2]).regs[0]];
    const [reg] = w.regsOf(resultType);
    w.emit(`shfl.sync.bfly.b32 ${reg}, ${value}, ${mask}, 31, -1;`);
    scope.values.set(result, { "type": resultType, "regs": [reg] });
    return true;
}
