// Variables in the PTX writer (writer.js): a function's (declareVariable()), and the module's
// (declareGlobals()): the invocation's built-ins, read in the preamble; the push constants, the
// kernel's parameter; workgroup variables, arrays in shared memory; private variables as a
// function's, held for the whole kernel. A variable is held in registers where every use of it
// is a load, a store, or an access chain of constant indices (inRegisters()), else in local memory.

import { BuiltIn, Decoration, Op, StorageClass } from "../../vulkan/spirv/enums.js";
import { store } from "./memory.js";
import { bitType, layoutOf } from "./types.js";
import { scalarsOf } from "./writer.js";

const U32 = { "kind": "int", "width": 32, "signed": false };
const AXES = ["x", "y", "z"];

// The operands of an instruction that are ids of values, which a pointer may be: not its literals
// (an OpExtInst's instruction, an OpCompositeExtract's indices), whose numbers may be a variable's
// id (GLSL.std.450's Fma is 50: a variable of id 50 was held in local memory), nor labels.
function valuesOf({ opcode, operands }) {
    switch (opcode) {
        case Op.ExtInst:
            return operands.slice(2);
        case Op.CompositeExtract:
        case Op.Switch:
        case Op.BranchConditional:
            return operands.slice(0, 1);
        case Op.CompositeInsert:
        case Op.VectorShuffle:
            return operands.slice(0, 2);
        case Op.Phi:
            return operands.filter((_, k) => k % 2 === 0);
        case Op.Branch:
        case Op.SelectionMerge:
        case Op.LoopMerge:
            return [];
        default:
            return operands;
    }
}

// What a function does with pointers, worked out once a function: `chains`, the access chains of
// each base as [result, true if its indices are constants], and `used`, the ids it uses otherwise
// than as a load's pointer, the pointer a store writes through or an access chain's base. Each
// variable's own pass over the function took a kernel finished by MobileNet's hardswish (64 of it
// inlined, a variable or two each) a quarter of its writing.
const pointerUses = new WeakMap();

function pointerUsesOf(module, fn) {
    if (!pointerUses.has(fn)) {
        const chains = new Map();
        const used = new Set();
        for (const instruction of fn.blocks.flatMap((block) => block.instructions)) {
            const { opcode, operands, result } = instruction;
            if (opcode === Op.AccessChain) {
                if (!chains.has(operands[0])) {
                    chains.set(operands[0], []);
                }
                chains.get(operands[0]).push([result, operands.slice(1).every((id) => module.constants.has(id))]);
            } else if (opcode === Op.Store) {
                used.add(operands[1]);
            } else if (opcode !== Op.Load) {
                valuesOf(instruction).forEach((id) => used.add(id));
            }
        }
        pointerUses.set(fn, { chains, used });
    }
    return pointerUses.get(fn);
}

// True if every use of the variable `root` in `functions` is a load, a store into it, or an access
// chain of constant indices whose uses are the same: then its scalars are registers. (A chain's
// base comes before it: SPIR-V orders a function's blocks so that each follows those that
// dominate it.)
function inRegisters(module, functions, root) {
    const uses = functions.map((fn) => pointerUsesOf(module, fn));
    const derived = [root];
    for (let k = 0; k < derived.length; k++) {
        for (const { chains } of uses) {
            for (const [result, constant] of chains.get(derived[k]) ?? []) {
                if (!constant) {
                    return false;
                }
                derived.push(result);
            }
        }
    }
    return !derived.some((id) => uses.some(({ used }) => used.has(id)));
}

// Runs `write` with the writer's lines being its preamble's, which runs first.
function inPreamble(w, write) {
    const lines = w.lines;
    w.lines = w.preamble;
    try {
        write();
    } finally {
        w.lines = lines;
    }
}

// A variable of `type`, set from the constant `initializer` (or not set): in registers, or an
// array of `space` ("local", "shared") whose address is set in the preamble.
function variable(w, { type, typeId, initializer, registers, space }) {
    if (registers) {
        const regs = w.regsOf(type);
        if (initializer !== undefined) {
            const from = w.constant(initializer).regs;
            scalarsOf(type).forEach((scalar, k) => w.emit(`mov.${bitType(scalar)} ${regs[k]}, ${from[k]};`));
        }
        return { "pointer": "registers", type, regs };
    }
    const { size, align } = layoutOf(type);
    const symbol = w.symbol(space);
    const aligned = Math.max(align, 16);
    w.arrays.push(`    .${space} .align ${aligned} .b8 ${symbol}[${Math.max(size, 1)}];`);
    // A 32-bit address, as shared and local memory take (memory.js).
    const address = w.reg(U32);
    w.preamble.push(`    mov.u32 ${address}, ${symbol};`);
    const pointer = { "pointer": "memory", space, address, "offset": 0, type, "align": aligned, typeId };
    if (initializer !== undefined) {
        store(w, pointer, w.constant(initializer).regs);
    }
    return pointer;
}

/** Declares a variable of a function (an OpVariable of its first block) in its scope. */
export function declareVariable(w, scope, { type, result, operands }) {
    const pointee = w.module.types.get(type).pointee;
    scope.values.set(result, variable(w, { "type": pointee, "typeId": type, "initializer": operands[1], "registers": inRegisters(w.module, [scope.fn], result), "space": "local" }));
}

// The registers of a built-in input of the invocation, set in the preamble.
function builtIn(w, which) {
    const special = (name, axis) => {
        const reg = w.reg(U32);
        w.emit(`mov.u32 ${reg}, %${name}.${axis};`);
        return reg;
    };
    switch (which) {
        case BuiltIn.GlobalInvocationId:
            return AXES.map((axis) => {
                const reg = w.reg(U32);
                w.emit(`mad.lo.u32 ${reg}, ${special("ctaid", axis)}, ${special("ntid", axis)}, ${special("tid", axis)};`);
                return reg;
            });
        case BuiltIn.LocalInvocationId:
            return AXES.map((axis) => special("tid", axis));
        case BuiltIn.WorkgroupId:
            return AXES.map((axis) => special("ctaid", axis));
        case BuiltIn.NumWorkgroups:
            return AXES.map((axis) => special("nctaid", axis));
        case BuiltIn.LocalInvocationIndex: {
            const [x, y, z] = AXES.map((axis) => special("tid", axis));
            const [width, height] = ["x", "y"].map((axis) => special("ntid", axis));
            const plane = w.reg(U32);
            const index = w.reg(U32);
            w.emit(`mad.lo.u32 ${plane}, ${z}, ${height}, ${y};`);
            w.emit(`mad.lo.u32 ${index}, ${plane}, ${width}, ${x};`);
            return [index];
        }
        default:
            throw new Error(`SPIR-V to PTX: no built-in ${which}.`);
    }
}

/** Declares the module's variables (writer.js globals). */
export function declareGlobals(w) {
    for (const [id, { type, storageClass, initializer }] of w.module.variables) {
        const pointee = type.pointee;
        let value;
        if (storageClass === StorageClass.Input) {
            inPreamble(w, () => {
                value = { "pointer": "builtin", "type": pointee, "regs": builtIn(w, w.module.decorations.get(id).get(Decoration.BuiltIn)[0]) };
            });
        } else if (storageClass === StorageClass.PushConstant) {
            value = { "pointer": "memory", "space": "param", "address": "constants", "offset": 0, "type": pointee, "align": 8, "typeId": type.id };
        } else if (storageClass === StorageClass.Workgroup) {
            value = variable(w, { "type": pointee, "typeId": type.id, "registers": false, "space": "shared" });
        } else if (storageClass === StorageClass.Private) {
            inPreamble(w, () => {
                value = variable(w, { "type": pointee, "typeId": type.id, initializer, "registers": inRegisters(w.module, w.module.functions, id), "space": "local" });
            });
        } else {
            throw new Error(`SPIR-V to PTX: no variables of storage class ${storageClass}.`);
        }
        w.globals.set(id, value);
    }
}
