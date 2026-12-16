// A reader of the SPIR-V that the "vulkan" backend's compiler writes (../../vulkan/wgsl/), for the
// writer of PTX (index.js): the module's types, constants, global variables, decorations, entry
// point and workgroup size, and its functions as blocks of instructions. Only what that compiler
// writes is read: a word stream of the SPIR-V specification, each instruction its word count and
// opcode, then its operands; an instruction has a result type and a result, a result alone, or
// neither, as its opcode says.

import { Decoration, ExecutionMode, MAGIC, Op } from "../../vulkan/spirv/enums.js";

const NO_RESULT = new Set([
    Op.Nop, Op.Name, Op.Extension, Op.MemoryModel, Op.EntryPoint, Op.ExecutionMode, Op.Capability, Op.Decorate,
    Op.MemberDecorate, Op.Store, Op.FunctionEnd, Op.ControlBarrier, Op.MemoryBarrier, Op.AtomicStore, Op.LoopMerge,
    Op.SelectionMerge, Op.Branch, Op.BranchConditional, Op.Switch, Op.Return, Op.ReturnValue, Op.Unreachable,
    Op.CooperativeMatrixStoreKHR
]);
const RESULT_ONLY = new Set([
    Op.ExtInstImport, Op.TypeVoid, Op.TypeBool, Op.TypeInt, Op.TypeFloat, Op.TypeVector, Op.TypeArray,
    Op.TypeRuntimeArray, Op.TypeStruct, Op.TypePointer, Op.TypeFunction, Op.Label, Op.TypeCooperativeMatrixKHR
]);

// An instruction: { opcode, type (its result type's id, or undefined), result (its id), operands }.
function instructionAt(words, at, opcode, count) {
    const all = Array.from(words.subarray(at + 1, at + count));
    if (NO_RESULT.has(opcode)) {
        return { opcode, "operands": all };
    }
    if (RESULT_ONLY.has(opcode)) {
        return { opcode, "result": all[0], "operands": all.slice(1) };
    }
    return { opcode, "type": all[0], "result": all[1], "operands": all.slice(2) };
}

// A type from its declaring instruction: { kind, ... }, the fields of each kind below.
function typeOf(instruction, types, constants) {
    const [a, b] = instruction.operands;
    switch (instruction.opcode) {
        case Op.TypeVoid: return { "kind": "void" };
        case Op.TypeBool: return { "kind": "bool" };
        case Op.TypeInt: return { "kind": "int", "width": a, "signed": b === 1 };
        // bfloat16 is a float of 16 bits encoded BFloat16KHR (0).
        case Op.TypeFloat: return b === undefined ? { "kind": "float", "width": a } : { "kind": "float", "width": a, "encoding": b };
        case Op.TypeVector: return { "kind": "vector", "element": types.get(a), "count": b };
        case Op.TypeArray: return { "kind": "array", "element": types.get(a), "length": Number(constants.get(b).value) };
        case Op.TypeRuntimeArray: return { "kind": "array", "element": types.get(a), "length": null };
        case Op.TypeStruct: return { "kind": "struct", "members": instruction.operands.map((id) => types.get(id)) };
        case Op.TypePointer: return { "kind": "pointer", "storageClass": a, "pointee": types.get(b) ?? b };
        case Op.TypeFunction: return { "kind": "function", "returns": types.get(a), "params": instruction.operands.slice(1).map((id) => types.get(id)) };
        case Op.TypeCooperativeMatrixKHR: {
            const [, rows, columns, use] = instruction.operands.slice(1).map((id) => Number(constants.get(id).value));
            return { "kind": "matrix", "component": types.get(a), rows, columns, use };
        }
        default: throw new Error(`SPIR-V to PTX: no type of opcode ${instruction.opcode}.`);
    }
}

// The value of an OpConstant of `type`: a number, a bigint (64-bit integers) or a boolean.
function constantValue(type, words) {
    if (type.kind === "float") {
        if (type.width === 64) {
            return new Float64Array(new BigUint64Array([BigInt(words[0]) | (BigInt(words[1]) << 32n)]).buffer)[0];
        }
        return type.width === 32 ? new Float32Array(new Uint32Array([words[0]]).buffer)[0] : { "bits16": words[0] & 0xffff };
    }
    if (type.width === 64) {
        const bits = BigInt(words[0]) | (BigInt(words[1]) << 32n);
        return type.signed ? BigInt.asIntN(64, bits) : bits;
    }
    if (type.signed) {
        return (words[0] << (32 - type.width)) >> (32 - type.width);
    }
    return type.width === 32 ? words[0] >>> 0 : words[0] & (2 ** type.width - 1);
}

/**
 * Reads a module: { types, constants, variables, decorations, entry, workgroupSize, functions }:
 * - types:       id -> type; constants: id -> { type, value } (value: a number, bigint or boolean;
 *                of a composite, its constituents' ids; null for OpConstantNull)
 * - variables:   id -> { type (a pointer type), storageClass, initializer } of the module
 * - decorations: id -> Map(decoration -> operands); members: struct id -> [Map] of each member
 * - entry:       the entry point's function id; workgroupSize: [x, y, z]
 * - functions:   [{ id, type, params: [{ id, type }], blocks: [{ label, instructions }] }]
 */
export function readModule(words) {
    if (words[0] !== MAGIC) {
        throw new Error("SPIR-V to PTX: not a SPIR-V module.");
    }
    const module = { "types": new Map(), "constants": new Map(), "variables": new Map(), "decorations": new Map(), "members": new Map(), "entry": null, "workgroupSize": [1, 1, 1], "functions": [] };
    const decorate = (map, id, decoration, operands) => {
        if (!map.has(id)) {
            map.set(id, new Map());
        }
        map.get(id).set(decoration, operands);
    };
    let fn = null;
    for (let at = 5; at < words.length;) {
        const opcode = words[at] & 0xffff;
        const count = words[at] >>> 16;
        const instruction = instructionAt(words, at, opcode, count);
        at += count;
        if ((opcode >= Op.TypeVoid && opcode <= Op.TypeFunction) || opcode === Op.TypeCooperativeMatrixKHR) {
            // Each type knows its id: decorations (a stride) are of the id.
            module.types.set(instruction.result, { ...typeOf(instruction, module.types, module.constants), "id": instruction.result });
        } else if (opcode === Op.Constant) {
            const type = module.types.get(instruction.type);
            module.constants.set(instruction.result, { type, "value": constantValue(type, instruction.operands) });
        } else if (opcode === Op.ConstantTrue || opcode === Op.ConstantFalse) {
            module.constants.set(instruction.result, { "type": module.types.get(instruction.type), "value": opcode === Op.ConstantTrue });
        } else if (opcode === Op.ConstantComposite) {
            module.constants.set(instruction.result, { "type": module.types.get(instruction.type), "value": instruction.operands });
        } else if (opcode === Op.ConstantNull) {
            module.constants.set(instruction.result, { "type": module.types.get(instruction.type), "value": null });
        } else if (opcode === Op.Decorate) {
            decorate(module.decorations, instruction.operands[0], instruction.operands[1], instruction.operands.slice(2));
        } else if (opcode === Op.MemberDecorate) {
            const [struct, member, decoration, ...rest] = instruction.operands;
            const members = module.members.get(struct) ?? [];
            members[member] ??= new Map();
            members[member].set(decoration, rest);
            module.members.set(struct, members);
        } else if (opcode === Op.EntryPoint) {
            module.entry = instruction.operands[1];
        } else if (opcode === Op.ExecutionMode && instruction.operands[1] === ExecutionMode.LocalSize) {
            module.workgroupSize = instruction.operands.slice(2, 5);
        } else if (opcode === Op.Variable && fn === null) {
            module.variables.set(instruction.result, { "type": module.types.get(instruction.type), "storageClass": instruction.operands[0], "initializer": instruction.operands[1] });
        } else if (opcode === Op.Function) {
            fn = { "id": instruction.result, "type": module.types.get(instruction.operands[1]), "params": [], "blocks": [] };
            module.functions.push(fn);
        } else if (opcode === Op.FunctionParameter) {
            fn.params.push({ "id": instruction.result, "type": module.types.get(instruction.type) });
        } else if (opcode === Op.Label) {
            fn.blocks.push({ "label": instruction.result, "instructions": [] });
        } else if (opcode === Op.FunctionEnd) {
            fn = null;
        } else if (fn !== null) {
            fn.blocks.at(-1).instructions.push(instruction);
        }
    }
    return module;
}

/** The ArrayStride of a pointer type or array type's id in a module, or undefined. */
export const strideOf = (module, id) => module.decorations.get(id)?.get(Decoration.ArrayStride)?.[0];
