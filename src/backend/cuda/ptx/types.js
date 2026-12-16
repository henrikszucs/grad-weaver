// How the PTX writer (index.js) holds SPIR-V's types (reader.js) in PTX: the register class of each
// scalar (a vector is a register a component), the type an instruction takes, the type a load or
// store moves, literals of constants, and the layout of what the writer lays out in memory itself
// (arrays in workgroup and private memory). Integers of up to 32 bits are held in 32-bit registers,
// the narrow ones sign- or zero-extended as their type says; float16 in 16-bit registers (the
// compiler calculates it in f32); bool in predicates.

export const scalarOf = (type) => (type.kind === "vector" ? type.element : type);
export const componentsOf = (type) => (type.kind === "vector" ? type.count : 1);

/** A scalar's register class: { declaration, prefix } (".f32", "%f"). */
export function registerClass(scalar) {
    if (scalar.kind === "bool") {
        return { "declaration": ".pred", "prefix": "%p" };
    }
    if (scalar.kind === "float") {
        return { 16: { "declaration": ".b16", "prefix": "%h" }, 32: { "declaration": ".f32", "prefix": "%f" }, 64: { "declaration": ".f64", "prefix": "%fd" } }[scalar.width];
    }
    return scalar.width === 64 ? { "declaration": ".b64", "prefix": "%rd" } : { "declaration": ".b32", "prefix": "%r" };
}

/** The type of an arithmetic instruction on a scalar: "f32", "s32", "u64", ... */
export function opType(scalar, signed = scalar.signed) {
    if (scalar.kind === "float") {
        return `f${scalar.width}`;
    }
    return `${signed ? "s" : "u"}${scalar.width === 64 ? 64 : 32}`;
}

/** The untyped type of a scalar's register: "b16", "b32", "b64" ("pred" for bool). */
export function bitType(scalar) {
    if (scalar.kind === "bool") {
        return "pred";
    }
    return `b${scalar.kind === "float" ? scalar.width : (scalar.width === 64 ? 64 : 32)}`;
}

/** The type a load or store of a scalar moves: "f32", "b16" (float16), "s8", "u16", "b64", ... */
export function memoryType(scalar) {
    if (scalar.kind === "float") {
        return scalar.width === 16 ? "b16" : `f${scalar.width}`;
    }
    if (scalar.kind === "bool") {
        throw new Error("SPIR-V to PTX: a bool is not held in memory.");
    }
    return `${scalar.signed ? "s" : "u"}${scalar.width}`;
}

/** A constant scalar's literal in PTX: 0f3F800000 (f32), 0d... (f64), 0x3C00 (f16), integers in decimal. */
export function literal(scalar, value) {
    if (scalar.kind === "float") {
        if (scalar.width === 16) {
            return `0x${value.bits16.toString(16).padStart(4, "0")}`;
        }
        const bits = scalar.width === 32 ? new Uint32Array(new Float32Array([value]).buffer)[0].toString(16).padStart(8, "0") : new BigUint64Array(new Float64Array([value]).buffer)[0].toString(16).padStart(16, "0");
        return `0${scalar.width === 32 ? "f" : "d"}${bits.toUpperCase()}`;
    }
    // In the register's bits: a narrow integer extended as its type says, as it is held.
    return scalar.width === 64 ? BigInt.asUintN(64, BigInt(value)).toString() : String(Number(value) >>> 0);
}

/** The size and alignment in bytes of a type the writer lays out in memory: { size, align, stride }. */
export function layoutOf(type) {
    if (type.kind === "bool") {
        return { "size": 4, "align": 4 };
    }
    if (type.kind === "int" || type.kind === "float") {
        return { "size": type.width / 8, "align": type.width / 8 };
    }
    if (type.kind === "vector") {
        const element = layoutOf(type.element);
        const align = element.size * (type.count === 3 ? 4 : type.count);
        return { "size": element.size * type.count, align };
    }
    if (type.kind === "array") {
        const element = layoutOf(type.element);
        const stride = Math.ceil(element.size / element.align) * element.align;
        return { "size": stride * type.length, "align": element.align, stride };
    }
    throw new Error(`SPIR-V to PTX: no layout of a ${type.kind} in memory.`);
}
