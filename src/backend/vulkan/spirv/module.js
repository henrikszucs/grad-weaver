// A builder of SPIR-V modules: the binary form that a Vulkan driver compiles, a list of 32-bit
// words (the SPIR-V specification, version 1.6), written directly, without a compiler. Types and
// constants are declared once each; instructions are written in SSA form into the function being
// built, each result an id; words() puts the sections in the order the specification sets:
// capabilities, extensions, imports, the memory model, entry points, execution modes, names,
// decorations, types with constants and global variables, then the functions.

import { AddressingModel, Decoration, MAGIC, MemoryModel, Op, VERSION_1_6 } from "./enums.js";

// A literal string's words: its UTF-8 bytes, a NUL, padded to a whole word.
export function stringWords(text) {
    const bytes = new TextEncoder().encode(text);
    const padded = new Uint8Array(Math.floor(bytes.length / 4 + 1) * 4);
    padded.set(bytes);
    return Array.from(new Uint32Array(padded.buffer));
}

/** The words of one instruction: its word count and opcode, then its operands. */
export const instruction = (opcode, operands) => [((operands.length + 1) << 16) | opcode, ...operands];

export class SpirvModule {
    #bound = 1;
    #capabilities = new Set();
    #extensions = new Set();
    #imports = [];
    #entryPoints = [];
    #modes = [];
    #names = [];
    #decorations = [];
    #globals = [];
    #code = [];
    // Types and constants by what they are, and what each type id is ({ kind, width, signed }).
    #declared = new Map();
    #typeOf = new Map();

    /** A new id. */
    id() {
        return this.#bound++;
    }

    capability(...capabilities) {
        capabilities.forEach((capability) => this.#capabilities.add(capability));
    }

    extension(name) {
        this.#extensions.add(name);
    }

    // The id of an imported set of extended instructions ("GLSL.std.450"), imported once.
    importSet(name) {
        return this.#once(`import ${name}`, (id) => this.#imports.push(...instruction(Op.ExtInstImport, [id, ...stringWords(name)])));
    }

    entryPoint(model, fn, name, interfaces) {
        this.#entryPoints.push(...instruction(Op.EntryPoint, [model, fn, ...stringWords(name), ...interfaces]));
    }

    executionMode(fn, mode, ...literals) {
        this.#modes.push(...instruction(Op.ExecutionMode, [fn, mode, ...literals]));
    }

    name(target, text) {
        this.#names.push(...instruction(Op.Name, [target, ...stringWords(text)]));
    }

    decorate(target, decoration, ...literals) {
        this.#decorations.push(...instruction(Op.Decorate, [target, decoration, ...literals]));
    }

    memberDecorate(struct, member, decoration, ...literals) {
        this.#decorations.push(...instruction(Op.MemberDecorate, [struct, member, decoration, ...literals]));
    }

    // --- Types ------------------------------------------------------------------------------

    voidType() {
        return this.#type("void", Op.TypeVoid, [], { "kind": "void" });
    }

    boolType() {
        return this.#type("bool", Op.TypeBool, [], { "kind": "bool" });
    }

    intType(width, signed) {
        return this.#type(`int ${width} ${signed}`, Op.TypeInt, [width, signed ? 1 : 0], { "kind": "int", width, signed });
    }

    // A float of `width` bits; with `encoding` (FPEncoding), another layout of them: bfloat16.
    floatType(width, encoding = null) {
        const operands = encoding === null ? [width] : [width, encoding];
        return this.#type(`float ${width}${encoding === null ? "" : ` ${encoding}`}`, Op.TypeFloat, operands, { "kind": "float", width, encoding });
    }

    // A cooperative matrix of a subgroup: `rows` x `columns` of `component` (a type id), `use`
    // (CooperativeMatrixUse) A, B or the accumulator; its scope and sizes are constants.
    cooperativeMatrixType(component, rows, columns, use) {
        const u32 = this.intType(32, false);
        const operands = [component, this.constant(u32, 3), this.constant(u32, rows), this.constant(u32, columns), this.constant(u32, use)];
        return this.#type(`matrix ${component} ${rows} ${columns} ${use}`, Op.TypeCooperativeMatrixKHR, operands, { "kind": "matrix", component, rows, columns, use });
    }

    vectorType(component, count) {
        return this.#type(`vector ${component} ${count}`, Op.TypeVector, [component, count], { "kind": "vector", component, count });
    }

    // A pointer type. A physical storage buffer's pointer to elements of `stride` bytes is
    // decorated with its ArrayStride, which PtrAccessChain steps by.
    pointerType(storageClass, type, stride) {
        return this.#type(`pointer ${storageClass} ${type} ${stride ?? ""}`, Op.TypePointer, [storageClass, type], { "kind": "pointer", storageClass, type }, (id) => {
            if (stride !== undefined) {
                this.decorate(id, Decoration.ArrayStride, stride);
            }
        });
    }

    // An array of `length` elements (its length a constant of the module), decorated with its
    // ArrayStride where `stride` is given (an explicit layout: not for private or function memory).
    arrayType(element, length, stride) {
        const count = this.constant(this.intType(32, false), length);
        return this.#type(`array ${element} ${length} ${stride ?? ""}`, Op.TypeArray, [element, count], { "kind": "array", element, length }, (id) => {
            if (stride !== undefined) {
                this.decorate(id, Decoration.ArrayStride, stride);
            }
        });
    }

    functionType(returns, ...parameters) {
        return this.#type(`function ${returns} ${parameters.join(" ")}`, Op.TypeFunction, [returns, ...parameters], { "kind": "function" });
    }

    // A struct type, a new one each time (its decorations are its own): `offsets` of its members
    // in bytes, as a Block (push constants) where `block`.
    structType(members, { offsets, block = false } = {}) {
        const id = this.id();
        this.#globals.push(...instruction(Op.TypeStruct, [id, ...members]));
        this.#typeOf.set(id, { "kind": "struct", members });
        if (block) {
            this.decorate(id, Decoration.Block);
        }
        offsets?.forEach((offset, member) => this.memberDecorate(id, member, Decoration.Offset, offset));
        return id;
    }

    /** What a type id is: { kind, width, signed, ... }. */
    typeOf(type) {
        return this.#typeOf.get(type);
    }

    // --- Constants and global variables ---------------------------------------------------------

    /** The id of a constant of a scalar type (a number, or a bigint for 64-bit integers). */
    constant(type, value) {
        const { kind, width } = this.#typeOf.get(type);
        if (kind === "bool") {
            return this.#once(`constant ${type} ${Boolean(value)}`, (id) => this.#globals.push(...instruction(value ? Op.ConstantTrue : Op.ConstantFalse, [type, id])));
        }
        const words = constantWords(kind, width, value);
        return this.#once(`constant ${type} ${words.join(" ")}`, (id) => this.#globals.push(...instruction(Op.Constant, [type, id, ...words])));
    }

    /** The zero of any type (OpConstantNull). */
    nullConstant(type) {
        return this.#once(`null ${type}`, (id) => this.#globals.push(...instruction(Op.ConstantNull, [type, id])));
    }

    /** A constant of a vector or array type from constants of its parts. */
    compositeConstant(type, parts) {
        return this.#once(`composite ${type} ${parts.join(" ")}`, (id) => this.#globals.push(...instruction(Op.ConstantComposite, [type, id, ...parts])));
    }

    /** A global variable of a pointer type, in its storage class; with `initializer`, a constant. */
    variable(pointerType, storageClass, initializer) {
        const id = this.id();
        this.#globals.push(...instruction(Op.Variable, [pointerType, id, storageClass, ...(initializer === undefined ? [] : [initializer])]));
        return id;
    }

    // --- Functions --------------------------------------------------------------------------

    // Writes an instruction into the function being built.
    emit(opcode, ...operands) {
        this.#code.push(...instruction(opcode, operands));
    }

    // Writes an instruction of a result of `type` into the function being built: its id.
    result(opcode, type, ...operands) {
        const id = this.id();
        this.emit(opcode, type, id, ...operands);
        return id;
    }

    // Starts a block of the function being built: its label's id (`id`, or a new one).
    label(id = this.id()) {
        this.emit(Op.Label, id);
        return id;
    }

    // Appends a whole function, its words built elsewhere (the WGSL compiler's, wgsl/functions.js).
    appendFunction(words) {
        this.#code.push(...words);
    }

    /** The module, as the words a shader module is made of, in a memory model (GLSL450, or Vulkan). */
    words(memoryModel = MemoryModel.GLSL450) {
        const header = [MAGIC, VERSION_1_6, 0, this.#bound, 0];
        const capabilities = [...this.#capabilities].flatMap((capability) => instruction(Op.Capability, [capability]));
        const extensions = [...this.#extensions].flatMap((name) => instruction(Op.Extension, stringWords(name)));
        const model = instruction(Op.MemoryModel, [AddressingModel.PhysicalStorageBuffer64, memoryModel]);
        return Uint32Array.from([...header, ...capabilities, ...extensions, ...this.#imports, ...model, ...this.#entryPoints,
            ...this.#modes, ...this.#names, ...this.#decorations, ...this.#globals, ...this.#code]);
    }

    #type(key, opcode, operands, description, decorate) {
        return this.#once(key, (id) => {
            this.#globals.push(...instruction(opcode, [id, ...operands]));
            this.#typeOf.set(id, description);
            decorate?.(id);
        });
    }

    #once(key, declare) {
        if (!this.#declared.has(key)) {
            const id = this.id();
            declare(id);
            this.#declared.set(key, id);
        }
        return this.#declared.get(key);
    }
}

// The words of a constant: one for 32 bits and less (a 16-bit one in the low half, sign-extended
// where it is a signed integer), two for 64 bits, the low word first.
function constantWords(kind, width, value) {
    const view = new DataView(new ArrayBuffer(8));
    if (kind === "float") {
        if (width === 64) {
            view.setFloat64(0, value, true);
        } else if (width === 32) {
            view.setFloat32(0, value, true);
        } else {
            view.setFloat16(0, value, true);
        }
    } else if (width === 64) {
        view.setBigUint64(0, BigInt.asUintN(64, BigInt(value)), true);
    } else {
        view.setInt32(0, width === 32 ? Number(value) | 0 : Number(value), true);
    }
    return width === 64 ? [view.getUint32(0, true), view.getUint32(4, true)] : [view.getUint32(0, true)];
}

