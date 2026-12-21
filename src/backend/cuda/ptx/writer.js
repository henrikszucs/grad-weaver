// The state of one PTX kernel being written from a SPIR-V module (index.js): its registers, by
// class, and their declarations; its lines, and a preamble that runs first (the constants, made
// once into registers, and the built-ins); its labels; and the values of the module's ids. Every
// function the entry point calls is inlined into it (control.js), so one kernel holds everything.
//
// A value is { type, regs }: its scalars' registers, flattened in order (a vector's components, an
// array's elements, a struct's members). A pointer is { pointer: "memory", space, address,
// offset, type, align, typeId } (an address register or symbol, plus a constant offset, in a
// state space of PTX), { pointer: "registers", type, regs } (a variable held in registers), or
// { pointer: "builtin", regs } (an input of the invocation, read in the preamble).

import { matrixScalars } from "./matrices.js";
import { bitType, componentsOf, literal, registerClass, scalarOf } from "./types.js";

/**
 * The scalars a type holds, in order: a vector's components, an array's elements, a struct's
 * members, a lane's registers of a cooperative matrix (matrices.js).
 */
export function scalarsOf(type) {
    if (type.kind === "matrix") {
        return matrixScalars(type);
    }
    if (type.kind === "vector") {
        return Array(type.count).fill(type.element);
    }
    if (type.kind === "array") {
        return Array.from({ "length": type.length }, () => scalarsOf(type.element)).flat();
    }
    if (type.kind === "struct") {
        return type.members.flatMap(scalarsOf);
    }
    return [type];
}

export class Writer {
    module;
    // The GPU's compute capability, [major, minor]: what of PTX's memory model it has (atomics.js).
    capability;
    lines = [];
    preamble = [];
    // Declarations of the kernel's arrays in shared and local memory.
    arrays = [];
    // Declarations of the module's own (speculate.js), before the kernel.
    declarations = [];
    // The register of the address speculated loads fall back to (speculate.js), once there is one.
    fallback;
    // Values and pointers of the module's own ids: its variables.
    globals = new Map();
    #counters = new Map();
    #classes = new Map();
    #constants = new Map();
    #labels = 0;
    #symbols = 0;

    constructor(module, capability) {
        this.module = module;
        this.capability = capability;
    }

    /** A new register of a scalar's class. */
    reg(scalar) {
        const { declaration, prefix } = registerClass(scalar);
        const n = this.#counters.get(prefix) ?? 0;
        this.#counters.set(prefix, n + 1);
        this.#classes.set(prefix, declaration);
        return `${prefix}${n}`;
    }

    /** New registers for every scalar of a type. */
    regsOf(type) {
        return scalarsOf(type).map((scalar) => this.reg(scalar));
    }

    emit(line) {
        this.lines.push(`    ${line}`);
    }

    label(name) {
        this.lines.push(`${name}:`);
    }

    newLabel() {
        return `$L${this.#labels++}`;
    }

    // A new name for an array of the kernel in shared or local memory.
    symbol(kind) {
        return `${kind}${this.#symbols++}`;
    }

    /** The value of an id in a scope (control.js): its own, the module's, or a constant's. */
    value(scope, id) {
        const found = scope.values.get(id) ?? this.globals.get(id);
        if (found !== undefined) {
            return found;
        }
        if (this.module.constants.has(id)) {
            return this.constant(id);
        }
        throw new Error(`SPIR-V to PTX: id ${id} has no value here.`);
    }

    /**
     * A scalar constant's literal for an instruction's operand, or null for another id (a bool's,
     * a float16's or a composite's): so that ptxas sees a divisor, a shift, a bound as the constant
     * it is (a division by a register takes the long way, ResNet-50's convolutions twice the time).
     */
    immediate(id) {
        const found = this.module.constants.get(id);
        if (found === undefined || Array.isArray(found.value) || found.value === null) {
            return null;
        }
        const { type, value } = found;
        if (type.kind === "int") {
            return type.signed && type.width <= 32 ? String(value) : literal(type, value);
        }
        return type.kind === "float" && type.width !== 16 ? literal(type, value) : null;
    }

    // A constant's value, its registers set once in the preamble.
    constant(id) {
        if (!this.#constants.has(id)) {
            const { type, value } = this.module.constants.get(id);
            let regs;
            if (value === null) {
                regs = scalarsOf(type).map((scalar) => this.#set(scalar, scalar.kind === "bool" ? false : (scalar.kind === "float" && scalar.width === 16 ? { "bits16": 0 } : 0)));
            } else if (Array.isArray(value)) {
                regs = value.flatMap((part) => this.constant(part).regs);
            } else {
                regs = [this.#set(type, value)];
            }
            this.#constants.set(id, { type, regs });
        }
        return this.#constants.get(id);
    }

    #set(scalar, value) {
        const reg = this.reg(scalar);
        this.preamble.push(scalar.kind === "bool" ? `    setp.ne.u32 ${reg}, ${value ? 1 : 0}, 0;` : `    mov.${bitType(scalar)} ${reg}, ${literal(scalar, value)};`);
        return reg;
    }

    /** Registers of a value as a type's components; a scalar value spread over a vector's. */
    componentsAs(value, type) {
        return value.regs.length === 1 && componentsOf(type) > 1 ? Array(componentsOf(type)).fill(value.regs[0]) : value.regs;
    }

    /**
     * The kernel's text: `.entry name` with its parameter of `paramBytes` bytes of push constants,
     * launched in blocks of `block` threads ([x, y, z]), which ptxas is told (.reqntid): not
     * knowing them, it kept GPT-2's products of a transposed B to 127 registers, each fragment
     * loaded into the same ones in turn, and they took 10% longer than with them. `occupancy`,
     * where a kernel asks for it, is how many blocks a multiprocessor should fit (.minnctapersm),
     * which bounds the registers ptxas gives each thread.
     */
    text(name, paramBytes, block, occupancy = null) {
        const declarations = [...this.#classes].map(([prefix, declaration]) => `    .reg ${declaration} ${prefix}<${this.#counters.get(prefix)}>;`);
        return [
            `.visible .entry ${name}(.param .align 8 .b8 constants[${Math.max(paramBytes, 8)}]) .reqntid ${block.join(", ")}${occupancy === null ? "" : ` .minnctapersm ${occupancy}`}`,
            "{",
            ...declarations,
            ...this.arrays,
            ...this.preamble,
            ...this.lines,
            "    ret;",
            "}"
        ].join("\n");
    }
}

export { scalarOf };
