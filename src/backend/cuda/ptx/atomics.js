// Atomics and fences in the PTX writer (index.js): SPIR-V's OpAtomicLoad, OpAtomicStore and
// OpAtomicIAdd of 32-bit integers, relaxed as the compiler writes them (WGSL's atomicLoad,
// atomicStore and atomicAdd: ../../vulkan/wgsl/atomics.js), at the scope of their memory (the GPU's
// for global memory, the block's for shared); and OpMemoryBarrier, a fence at its scope (the
// compiler's deviceFence() the GPU's). From compute capability 7.0 on as PTX's memory model has
// them (ld.relaxed.gpu, fence.acq_rel.gpu); before it as its volatile loads and stores and
// membar.gl. A relaxed load of the GPU's scope reads past the multiprocessor's L1 cache, so the
// last workgroup of a split sum reads what the others wrote, not a line cached before.

import { Op, Scope } from "../../vulkan/spirv/enums.js";
import { opType } from "./types.js";

// PTX's scope of a SPIR-V scope.
const SCOPES = { [Scope.Device]: "gpu", [Scope.Workgroup]: "cta" };

// The scope (a constant) and the semantics (none: relaxed) of an atomic: its PTX scope.
function scopeOf(w, [scopeId, semanticsId]) {
    const scope = SCOPES[Number(w.module.constants.get(scopeId).value)];
    if (scope === undefined || Number(w.module.constants.get(semanticsId).value) !== 0) {
        throw new Error("SPIR-V to PTX: an atomic of the device's or the workgroup's scope, relaxed, is written; no other.");
    }
    return scope;
}

// [address+offset] of a pointer in global or shared memory, and its space.
function addressOf(pointer) {
    if (pointer.pointer !== "memory" || (pointer.space !== "global" && pointer.space !== "shared")) {
        throw new Error("SPIR-V to PTX: an atomic of global or shared memory is written; no other.");
    }
    return [`[${pointer.address}${pointer.offset === 0 ? "" : `+${pointer.offset}`}]`, pointer.space];
}

// The qualifiers of a relaxed load or store at a scope: by the memory model, or volatile before it.
const relaxed = (w, scope) => (w.capability[0] >= 7 ? `relaxed.${scope}` : "volatile");

/** Writes an atomic or a fence; false for any other instruction. */
export function atomicInstruction(w, scope, { opcode, type, result, operands }) {
    switch (opcode) {
        case Op.AtomicLoad: {
            const pointer = w.value(scope, operands[0]);
            const [at, space] = addressOf(pointer);
            const value = { "type": pointer.type, "regs": w.regsOf(pointer.type) };
            w.emit(`ld.${relaxed(w, scopeOf(w, operands.slice(1)))}.${space}.${opType(pointer.type)} ${value.regs[0]}, ${at};`);
            scope.values.set(result, value);
            return true;
        }
        case Op.AtomicStore: {
            const pointer = w.value(scope, operands[0]);
            const [at, space] = addressOf(pointer);
            w.emit(`st.${relaxed(w, scopeOf(w, operands.slice(1, 3)))}.${space}.${opType(pointer.type)} ${at}, ${w.value(scope, operands[3]).regs[0]};`);
            return true;
        }
        case Op.AtomicIAdd: {
            const pointer = w.value(scope, operands[0]);
            const [at, space] = addressOf(pointer);
            const resultType = w.module.types.get(type);
            const [reg] = w.regsOf(resultType);
            // Without .relaxed, an atom is relaxed at the GPU's scope; of shared memory, the block's.
            const atScope = scopeOf(w, operands.slice(1, 3));
            const sem = w.capability[0] >= 7 ? `.relaxed.${atScope}` : "";
            w.emit(`atom${sem}.${space}.add.${opType(resultType)} ${reg}, ${at}, ${w.immediate(operands[3]) ?? w.value(scope, operands[3]).regs[0]};`);
            scope.values.set(result, { "type": resultType, "regs": [reg] });
            return true;
        }
        case Op.MemoryBarrier:
            if (Number(w.module.constants.get(operands[0]).value) === Scope.Device) {
                w.emit(w.capability[0] >= 7 ? "fence.acq_rel.gpu;" : "membar.gl;");
            } else {
                w.emit("membar.cta;");
            }
            return true;
        default:
            return false;
    }
}
