// Memory in the PTX writer (writer.js): variables, access chains, loads and stores. A variable whose
// every access has constant indices is held in registers (a register a scalar); another is an
// array in local memory (per invocation). Storage buffers are global memory, reached by the
// addresses the push constants hold; the push constants are the kernel's parameter; workgroup
// variables are shared memory (globals.js). Layouts are the module's where it decorates them
// (buffers, push constants), else the writer's own (types.js layoutOf()).

import { Decoration, Op, Scope, StorageClass } from "../../vulkan/spirv/enums.js";
import { strideOf } from "./reader.js";
import { bitType, layoutOf, memoryType, opType } from "./types.js";
import { scalarsOf } from "./writer.js";

export const SPACES = { [StorageClass.Workgroup]: "shared", [StorageClass.Function]: "local", [StorageClass.Private]: "local", [StorageClass.PushConstant]: "param", [StorageClass.PhysicalStorageBuffer]: "global" };
const EXPLICIT = new Set(["param", "global"]);
// The spaces whose addresses fit 32 bits.
export const NARROW = new Set(["shared", "local"]);
const U32 = { "kind": "int", "width": 32, "signed": false };
const U64 = { "kind": "int", "width": 64, "signed": false };
const sizeOf = (scalar) => (scalar.kind === "bool" ? 4 : scalar.width / 8);
// The alignment an address keeps once `offset` bytes are added to one of `align`.
const alignAfter = (align, offset) => (offset === 0 ? align : Math.min(align, offset & -offset));

// A step of an access chain into `type`: { type, offset } for a constant index, or { type, stride }.
function stepInto(w, type, index, explicit) {
    if (type.kind === "struct") {
        const offsets = w.module.members.get(type.id);
        let offset = offsets?.[index]?.get(Decoration.Offset)?.[0];
        if (offset === undefined || !explicit) {
            offset = type.members.slice(0, index).reduce((sum, member) => Math.ceil(sum / layoutOf(member).align) * layoutOf(member).align + layoutOf(member).size, 0);
        }
        return { "type": type.members[index], offset };
    }
    if (type.kind === "vector") {
        return { "type": type.element, "stride": sizeOf(type.element) };
    }
    return { "type": type.element, "stride": (explicit ? strideOf(w.module, type.id) : undefined) ?? layoutOf(type).stride };
}

/** The byte offset of each scalar of a type in a space (its scalars in scalarsOf()'s order). */
function offsetsOf(w, type, explicit) {
    if (type.kind === "vector" || type.kind === "array") {
        const { "type": element, stride } = stepInto(w, type, 0, explicit);
        const inner = offsetsOf(w, element, explicit);
        return Array.from({ "length": type.kind === "vector" ? type.count : type.length }, (_, k) => inner.map((offset) => k * stride + offset)).flat();
    }
    if (type.kind === "struct") {
        return type.members.flatMap((member, k) => offsetsOf(w, member, explicit).map((offset) => stepInto(w, type, k, explicit).offset + offset));
    }
    return [0];
}

// A pointer stepped by an index (a value): a constant adds to its offset, another to its address.
function advance(w, scope, pointer, step, indexId) {
    if (pointer.pointer === "registers") {
        const k = Number(w.module.constants.get(indexId).value);
        const count = scalarsOf(step.type).length;
        const before = step.offset !== undefined ? scalarsOf({ ...pointer.type, "members": pointer.type.members.slice(0, k) }).length : k * count;
        return { "pointer": "registers", "type": step.type, "regs": pointer.regs.slice(before, before + count) };
    }
    if (step.offset !== undefined || w.module.constants.has(indexId)) {
        const added = step.offset ?? Number(w.module.constants.get(indexId).value) * step.stride;
        return { ...pointer, "type": step.type, "offset": pointer.offset + added, "align": alignAfter(pointer.align, pointer.offset + added) };
    }
    const index = w.value(scope, indexId);
    const scalar = index.type;
    const align = Math.min(pointer.align, alignAfter(pointer.align, step.stride));
    if (NARROW.has(pointer.space)) {
        // Shared and local memory by 32-bit addresses, as nvcc writes them.
        let position = index.regs[0];
        if (scalar.width === 64) {
            position = w.reg(U32);
            w.emit(`cvt.u32.u64 ${position}, ${index.regs[0]};`);
        }
        const address = w.reg(U32);
        w.emit(`mad.lo.u32 ${address}, ${position}, ${step.stride}, ${pointer.address};`);
        return { ...pointer, "type": step.type, address, align };
    }
    const product = w.reg(U64);
    const { narrow } = index;
    if (narrow?.sum !== undefined) {
        // A signed 32-bit value plus a constant, widened: the value's address, and the constant's
        // bytes in the offset, which the loads and stores of the address share. Exact wherever the
        // sum fits 32 bits; where it does not, the index it wrapped to is negative, outside the array.
        w.emit(`mul.wide.s32 ${product}, ${narrow.sum.regs[0]}, ${step.stride};`);
        const address = w.reg(U64);
        w.emit(`add.u64 ${address}, ${pointer.address}, ${product};`);
        const offset = pointer.offset + narrow.sum.constant * step.stride;
        return { ...pointer, "type": step.type, address, offset, "align": Math.min(align, alignAfter(align, offset)) };
    }
    if (narrow !== undefined) {
        // A 32-bit index widened: the wide product of its 32 bits, which ptxas makes one IMAD.WIDE
        // of, where the product of the widened index added its high half to every address.
        w.emit(`mul.wide.${narrow.signed ? "s32" : "u32"} ${product}, ${narrow.regs[0]}, ${step.stride};`);
    } else {
        w.emit(scalar.width === 64 ? `mul.lo.u64 ${product}, ${index.regs[0]}, ${step.stride};` : `mul.wide.${opType(scalar)} ${product}, ${index.regs[0]}, ${step.stride};`);
    }
    const address = w.reg(U64);
    w.emit(`add.u64 ${address}, ${pointer.address}, ${product};`);
    return { ...pointer, "type": step.type, address, align };
}

// [address+offset], as an operand of a load or store.
const at = (pointer, offset) => `[${pointer.address}${offset === 0 ? "" : `+${offset}`}]`;

// The scalars of a pointer's type moved by vector instructions, where they are 2 or 4 alike side
// by side and the address is aligned to what one instruction moves: { type, size, width }, the
// scalars' memory type and bytes, and how many one instruction moves: at most 16 bytes, so a
// vector of four 8-byte scalars takes two (32 bytes at once need sm_100 or later). Else null.
function vectorOf(pointer, offsets, align) {
    const scalars = scalarsOf(pointer.type);
    const size = sizeOf(scalars[0]);
    const alike = (scalars.length === 2 || scalars.length === 4) && scalars.every((scalar) => scalar === scalars[0] && scalar.kind !== "bool" && sizeOf(scalar) >= 4);
    const width = Math.min(scalars.length, 16 / size);
    const bytes = size * width;
    return alike && offsets.every((offset, k) => offset === k * size) && align >= bytes && (pointer.offset % bytes) === 0 ? { "type": memoryType(scalars[0]), size, width } : null;
}

// The groups of a vector's registers that one instruction moves each, with their offsets.
const groupsOf = (regs, { size, width }) => Array.from({ "length": regs.length / width }, (_, k) => ({ "regs": regs.slice(k * width, (k + 1) * width), "offset": k * width * size }));

/** A load through a pointer: the value { type, regs }. `align`: what the load says of its address. */
export function load(w, pointer, align = 0) {
    if (pointer.pointer !== "memory") {
        const regs = w.regsOf(pointer.type);
        scalarsOf(pointer.type).forEach((scalar, k) => w.emit(`mov.${bitType(scalar)} ${regs[k]}, ${pointer.regs[k]};`));
        return { "type": pointer.type, regs };
    }
    const offsets = offsetsOf(w, pointer.type, EXPLICIT.has(pointer.space));
    const regs = w.regsOf(pointer.type);
    const vector = vectorOf(pointer, offsets, Math.max(pointer.align, align));
    if (vector !== null) {
        for (const group of groupsOf(regs, vector)) {
            w.emit(`ld.${pointer.space}.v${vector.width}.${vector.type} {${group.regs.join(", ")}}, ${at(pointer, pointer.offset + group.offset)};`);
        }
        return { "type": pointer.type, regs };
    }
    scalarsOf(pointer.type).forEach((scalar, k) => {
        if (scalar.kind === "bool") {
            const word = w.reg({ "kind": "int", "width": 32, "signed": false });
            w.emit(`ld.${pointer.space}.u32 ${word}, ${at(pointer, pointer.offset + offsets[k])};`);
            w.emit(`setp.ne.u32 ${regs[k]}, ${word}, 0;`);
        } else {
            w.emit(`ld.${pointer.space}.${memoryType(scalar)} ${regs[k]}, ${at(pointer, pointer.offset + offsets[k])};`);
        }
    });
    return { "type": pointer.type, regs };
}

/** A store of a value's registers through a pointer. */
export function store(w, pointer, regs, align = 0) {
    if (pointer.pointer !== "memory") {
        scalarsOf(pointer.type).forEach((scalar, k) => w.emit(`mov.${bitType(scalar)} ${pointer.regs[k]}, ${regs[k]};`));
        return;
    }
    const offsets = offsetsOf(w, pointer.type, EXPLICIT.has(pointer.space));
    const vector = vectorOf(pointer, offsets, Math.max(pointer.align, align));
    if (vector !== null) {
        for (const group of groupsOf(regs, vector)) {
            w.emit(`st.${pointer.space}.v${vector.width}.${vector.type} ${at(pointer, pointer.offset + group.offset)}, {${group.regs.join(", ")}};`);
        }
        return;
    }
    scalarsOf(pointer.type).forEach((scalar, k) => {
        if (scalar.kind === "bool") {
            const word = w.reg({ "kind": "int", "width": 32, "signed": false });
            w.emit(`selp.u32 ${word}, 1, 0, ${regs[k]};`);
            w.emit(`st.${pointer.space}.u32 ${at(pointer, pointer.offset + offsets[k])}, ${word};`);
        } else {
            w.emit(`st.${pointer.space}.${memoryType(scalar)} ${at(pointer, pointer.offset + offsets[k])}, ${regs[k]};`);
        }
    });
}

// The alignment a load or store says of its address (MemoryAccess Aligned), or 0.
const alignedOf = (operands, at) => ((operands[at] ?? 0) & 0x2 ? operands[at + 1] : 0);

/** Writes an instruction of memory; false for any other. */
export function memoryInstruction(w, scope, { opcode, type, result, operands }) {
    switch (opcode) {
        case Op.Load:
            scope.values.set(result, load(w, w.value(scope, operands[0]), alignedOf(operands, 1)));
            return true;
        case Op.Store:
            store(w, w.value(scope, operands[0]), w.value(scope, operands[1]).regs, alignedOf(operands, 2));
            return true;
        case Op.AccessChain:
        case Op.PtrAccessChain: {
            let pointer = w.value(scope, operands[0]);
            let indices = operands.slice(1);
            if (opcode === Op.PtrAccessChain) {
                // The base steps by its pointer type's stride first.
                pointer = advance(w, scope, pointer, { "type": pointer.type, "stride": strideOf(w.module, pointer.typeId) }, indices[0]);
                indices = indices.slice(1);
            }
            for (const index of indices) {
                const explicit = EXPLICIT.has(pointer.space);
                const constant = w.module.constants.get(index);
                pointer = advance(w, scope, pointer, stepInto(w, pointer.type, constant === undefined ? 0 : Number(constant.value), explicit), index);
            }
            scope.values.set(result, { ...pointer, "typeId": type });
            return true;
        }
        case Op.ConvertUToPtr: {
            const pointerType = w.module.types.get(type);
            const scalars = scalarsOf(pointerType.pointee);
            scope.values.set(result, { "pointer": "memory", "space": "global", "address": w.value(scope, operands[0]).regs[0], "offset": 0, "type": pointerType.pointee, "align": sizeOf(scalars[0]), "typeId": type });
            return true;
        }
        case Op.ControlBarrier:
            // The workgroup's barrier, or a subgroup's (the compiler's subgroupBarrier), a warp's.
            w.emit(Number(w.module.constants.get(operands[0]).value) === Scope.Subgroup ? "bar.warp.sync -1;" : "bar.sync 0;");
            return true;
        default:
            return false;
    }
}
