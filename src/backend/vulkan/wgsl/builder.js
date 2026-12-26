// What the WGSL compiler builds a function with: FunctionBuilder, its words block by block, and
// the values that expressions give, turned into ids. A value is a constant ({ type, constant }:
// constants.js), a result ({ type, id }), or a reference to memory ({ type, reference: true,
// pointer, storageClass, align }), read with load() and written with store(). Memory reached by
// a physical address is read and written with its alignment, as SPIR-V asks.

import { MemoryAccess, MemorySemantics, Op, StorageClass } from "../spirv/enums.js";
import { instruction } from "../spirv/module.js";
import { convertConstant } from "./constants.js";
import { WgslError } from "./lexer.js";
import { concrete, isAbstract, scalarOf, typeId, withScalar } from "./types.js";

/**
 * The words of one function: its variables (which SPIR-V wants first in the first block), the
 * preamble of that block (values every block may use: the addresses of buffers, built-ins),
 * then the body, block after block. `terminated` is true once the current block has ended.
 */
export class FunctionBuilder {
    #m;
    #variables = [];
    #preamble = [];
    #body = [];
    label = null;
    terminated = true;

    constructor(m) {
        this.#m = m;
        this.block(m.id());
    }

    // Writes an instruction into the current block.
    emit(opcode, ...operands) {
        if (this.terminated) {
            // Code after a return or break, which runs never: a block of its own.
            this.block(this.#m.id());
        }
        this.#body.push(...instruction(opcode, operands));
    }

    // Writes an instruction of a result of `type`: its id.
    result(opcode, type, ...operands) {
        const id = this.#m.id();
        this.emit(opcode, type, id, ...operands);
        return id;
    }

    // Starts a block; the one before must have ended.
    block(label) {
        if (!this.terminated) {
            this.branch(label);
        }
        this.#body.push(...instruction(Op.Label, [label]));
        this.label = label;
        this.terminated = false;
    }

    // Ends the current block with a branch, a return or the like.
    terminate(opcode, ...operands) {
        this.emit(opcode, ...operands);
        this.terminated = true;
    }

    // Branches to a block, unless the current one has already ended.
    branch(target) {
        if (!this.terminated) {
            this.terminate(Op.Branch, target);
        }
    }

    // A variable of the function, with a constant initializer or none: its id.
    variable(pointerType, initializer) {
        const id = this.#m.id();
        this.#variables.push(...instruction(Op.Variable, [pointerType, id, StorageClass.Function, ...(initializer === undefined ? [] : [initializer])]));
        return id;
    }

    // An instruction of the preamble, whose result every block may use: its id.
    early(opcode, type, ...operands) {
        const id = this.#m.id();
        this.#preamble.push(...instruction(opcode, [type, id, ...operands]));
        return id;
    }

    /** The function's words: `head` (OpFunction and its parameters), the blocks, OpFunctionEnd. */
    words(head) {
        const first = this.#m.id();
        return [...head, ...instruction(Op.Label, [first]), ...this.#variables, ...this.#preamble, ...instruction(Op.Branch, [this.#body[1]]), ...this.#body, ...instruction(Op.FunctionEnd, [])];
    }
}

// The SPIR-V type of a value's type in a context.
export const typeOf = (context, type) => typeId(context.module.m, type, context.module.used);

/** The id of a constant (scalar or vector) of a concrete type. */
export function constantId(context, { type, constant }) {
    const { m } = context.module;
    if (type.kind === "vector") {
        const element = scalarOf(type);
        return m.compositeConstant(typeOf(context, type), constant.map((value) => constantId(context, { "type": element, "constant": value })));
    }
    if (type.kind === "array") {
        return m.compositeConstant(typeOf(context, type), constant.map((value) => constantId(context, { "type": type.element, "constant": value })));
    }
    return m.constant(typeOf(context, type), constant);
}

/**
 * The memory operands of a load or store through a pointer ({ storageClass, align }): Aligned, with
 * the alignment, through a storage buffer's address; and in a module of Vulkan's memory model (one of
 * subgroup matrices: index.js), NonPrivatePointer for the memory that invocations share, storage
 * buffers and workgroup variables, which its barriers make available and visible.
 */
export function memoryOperands(context, { storageClass, align }) {
    const physical = storageClass === StorageClass.PhysicalStorageBuffer;
    const shared = context.module.target.vulkanMemory === true && (physical || storageClass === StorageClass.Workgroup);
    const mask = (physical ? MemoryAccess.Aligned : 0) | (shared ? MemoryAccess.NonPrivatePointer : 0);
    return mask === 0 ? [] : [mask, ...(physical ? [align] : [])];
}

/** The semantics of a barrier of `memory` (its storage's bits), as the module's memory model has them. */
export function barrierSemantics(context, memory) {
    const made = context.module.target.vulkanMemory === true ? MemorySemantics.MakeAvailable | MemorySemantics.MakeVisible : 0;
    return MemorySemantics.AcquireRelease | memory | made;
}

/** Reads a reference: a value of its type. */
export function load(context, reference) {
    return { "type": reference.type, "id": context.f.result(Op.Load, typeOf(context, reference.type), reference.pointer, ...memoryOperands(context, reference)) };
}

/** Writes a value (of the reference's type, or an abstract one) to a reference. */
export function store(context, reference, value) {
    const id = materialize(context, coerce(context, value, reference.type));
    context.f.emit(Op.Store, reference.pointer, id, ...memoryOperands(context, reference));
}

/** A value as itself: a reference read, a constant of an abstract type given its concrete one. */
export function valueOf(context, value) {
    if (value.reference) {
        return load(context, value);
    }
    return value;
}

/** The id of a value, its type made concrete where it is abstract. */
export function materialize(context, value) {
    const read = valueOf(context, value);
    if (read.id !== undefined) {
        return read.id;
    }
    const type = concrete(read.type);
    return constantId(context, read.type === type ? read : convertConstant(read, type));
}

/**
 * A value as `type` where WGSL converts it by itself: an abstract one to a concrete type (of the
 * same shape). Throws where the types differ otherwise.
 */
export function coerce(context, value, type) {
    const read = valueOf(context, value);
    if (read.type === type) {
        return read;
    }
    const abstract = isAbstract(scalarOf(read.type)) && withScalar(read.type, scalarOf(type)) === type;
    if (!abstract || read.constant === undefined) {
        throw new WgslError(`A value of ${read.type.name} is used where ${type.name} is needed.`);
    }
    return convertConstant(read, type);
}

/**
 * The type two operands meet at: the concrete one where one is abstract (an abstract integer
 * meets an abstract float as a float), their shared type otherwise.
 */
export function meet(a, b) {
    if (a === b) {
        return a;
    }
    const [x, y] = [scalarOf(a), scalarOf(b)];
    const shape = a.kind === "vector" ? a : b;
    if (isAbstract(x) && isAbstract(y)) {
        return withScalar(shape, x.scalar === "abstract-float" ? x : y);
    }
    if (isAbstract(x) && !(x.scalar === "abstract-float" && y.scalar !== "float")) {
        return withScalar(shape, y);
    }
    if (isAbstract(y) && !(y.scalar === "abstract-float" && x.scalar !== "float")) {
        return withScalar(shape, x);
    }
    if (x === y) {
        return shape;
    }
    throw new WgslError(`Values of ${a.name} and ${b.name} do not meet.`);
}
