// The types of the WGSL compiler: WGSL's (bool, i32, u32, f32, f16, vectors, arrays, atomics), the
// widths it adds for the "vulkan" backend (f64, i64, u64, i8, u8, i16, u16, and bf16, of matrices
// alone), Dawn's subgroup matrices (subgroup_matrix_left, _right, _result: matrices.js), and the
// abstract types of literals, which take the type of what they meet. Types are interned objects, so that
// they compare with ===: { kind: "scalar" | "vector" | "array" | "atomic", name, ... }. Also
// their SPIR-V ids in a module, their sizes in a buffer, and the types written in a source.

import { CooperativeMatrixUse, FPEncoding, StorageClass } from "../spirv/enums.js";
import { WgslError } from "./lexer.js";

// Scalars: { scalar: "bool" | "int" | "float" | "abstract-int" | "abstract-float", width, signed }.
const SCALARS = {
    "bool": ["bool", 32, false], "abstract-int": ["abstract-int", 64, true], "abstract-float": ["abstract-float", 64, true],
    "i8": ["int", 8, true], "u8": ["int", 8, false], "i16": ["int", 16, true], "u16": ["int", 16, false],
    "i32": ["int", 32, true], "u32": ["int", 32, false], "i64": ["int", 64, true], "u64": ["int", 64, false],
    "f16": ["float", 16, true], "f32": ["float", 32, true], "f64": ["float", 64, true], "bf16": ["float", 16, true]
};

const interned = new Map();
const intern = (name, make) => {
    if (!interned.has(name)) {
        interned.set(name, Object.freeze({ name, ...make() }));
    }
    return interned.get(name);
};

/** A scalar type by its name ("f32", "abstract-int", ...). */
export function scalar(name) {
    if (!Object.hasOwn(SCALARS, name)) {
        throw new WgslError(`Unknown scalar type ${name}.`);
    }
    const [kind, width, signed] = SCALARS[name];
    return intern(name, () => ({ "kind": "scalar", "scalar": kind, width, signed }));
}

export const vector = (count, element) => intern(`vec${count}<${element.name}>`, () => ({ "kind": "vector", count, element }));
// An array of `count` elements, or of a count known at run time (null: a storage buffer's).
export const array = (element, count) => intern(`array<${element.name}${count === null ? "" : `, ${count}`}>`, () => ({ "kind": "array", element, count }));
export const atomic = (element) => intern(`atomic<${element.name}>`, () => ({ "kind": "atomic", element }));

// A subgroup matrix (Dawn's chromium_experimental_subgroup_matrix): `use` "left" (an A of
// `rows` x `columns`), "right" (a B) or "result" (the accumulator), of `component` scalars.
// WGSL names one by its columns, then its rows: subgroup_matrix_left<f16, K, M> is M x K.
export const matrix = (use, component, columns, rows) => intern(`subgroup_matrix_${use}<${component.name}, ${columns}, ${rows}>`, () => ({ "kind": "matrix", use, component, columns, rows }));
const USES = { "left": CooperativeMatrixUse.MatrixAKHR, "right": CooperativeMatrixUse.MatrixBKHR, "result": CooperativeMatrixUse.MatrixAccumulatorKHR };

export const BOOL = scalar("bool");
export const I32 = scalar("i32");
export const U32 = scalar("u32");
export const F32 = scalar("f32");
export const ABSTRACT_INT = scalar("abstract-int");
export const ABSTRACT_FLOAT = scalar("abstract-float");

export const isAbstract = (type) => type.kind === "scalar" && type.scalar.startsWith("abstract");
// The scalar of a scalar or a vector.
export const scalarOf = (type) => (type.kind === "vector" ? type.element : type);
export const isFloat = (type) => ["float", "abstract-float"].includes(scalarOf(type).scalar);
export const isInteger = (type) => ["int", "abstract-int"].includes(scalarOf(type).scalar);
export const isBool = (type) => scalarOf(type).scalar === "bool";
export const isSigned = (type) => scalarOf(type).signed;
// The same shape as `type` (a scalar or a vector) with another scalar.
export const withScalar = (type, element) => (type.kind === "vector" ? vector(type.count, element) : element);

// The type an abstract one becomes where nothing else decides: i32 and f32, as in WGSL.
export function concrete(type) {
    if (type.kind === "vector") {
        return vector(type.count, concrete(type.element));
    }
    if (type === ABSTRACT_INT) {
        return I32;
    }
    return type === ABSTRACT_FLOAT ? F32 : type;
}

/** Bytes a value of a type takes in a buffer, and its alignment there. */
export function sizeOf(type) {
    if (type.kind === "scalar") {
        return type.width / 8;
    }
    if (type.kind === "atomic") {
        return sizeOf(type.element);
    }
    if (type.kind === "vector") {
        return sizeOf(type.element) * type.count;
    }
    return strideOf(type.element) * type.count;
}

// The bytes from one element of an array to the next: its size, rounded up to its alignment.
export const strideOf = (type) => Math.ceil(sizeOf(type) / alignmentOf(type)) * alignmentOf(type);

export function alignmentOf(type) {
    if (type.kind === "vector") {
        return sizeOf(type.element) * (type.count === 3 ? 4 : type.count);
    }
    return type.kind === "array" ? alignmentOf(type.element) : sizeOf(type);
}

/**
 * The SPIR-V id of a type in module `m`. Arrays get their ArrayStride where `explicit` (memory
 * with a layout); `used` collects the scalars met, for the module's capabilities.
 */
export function typeId(m, type, used, explicit = false) {
    switch (type.kind) {
        case "scalar": {
            if (type.scalar.startsWith("abstract")) {
                throw new WgslError(`A value of ${type.name} has no type in SPIR-V.`);
            }
            used.add(type.name);
            if (type.scalar === "bool") {
                return m.boolType();
            }
            if (type.scalar === "float") {
                return m.floatType(type.width, type.name === "bf16" ? FPEncoding.BFloat16KHR : null);
            }
            return m.intType(type.width, type.signed);
        }
        case "matrix":
            used.add(type.component.name === "bf16" ? "bf16-matrix" : "matrix");
            return m.cooperativeMatrixType(typeId(m, type.component, used), type.rows, type.columns, USES[type.use]);
        case "vector":
            return m.vectorType(typeId(m, type.element, used), type.count);
        case "atomic":
            return typeId(m, type.element, used);
        case "array":
            if (type.count === null) {
                throw new WgslError("An array of a length known at run time is only a storage buffer.");
            }
            return m.arrayType(typeId(m, type.element, used, explicit), type.count, explicit ? strideOf(type.element) : undefined);
        default:
            throw new WgslError(`No SPIR-V type for ${type.name}.`);
    }
}

// The pointer type to a type in a storage class.
export function pointerId(m, storageClass, type, used) {
    const explicit = storageClass === StorageClass.PhysicalStorageBuffer;
    return m.pointerType(storageClass, typeId(m, type, used, explicit));
}

// Shorthands of vector types: vec3u is vec3<u32>.
const SHORT = { "f": "f32", "h": "f16", "i": "i32", "u": "u32" };

/**
 * The type a type tree of the source names (expressions.js): `constant(expression)` gives an
 * array's length, and `alias(name)` a declared alias or undefined.
 */
export function resolveType(tree, constant) {
    const { name, template } = tree;
    if (Object.hasOwn(SCALARS, name) && !name.startsWith("abstract")) {
        return scalar(name);
    }
    const short = /^vec([234])([fhiu])$/.exec(name);
    if (short) {
        return vector(Number(short[1]), scalar(SHORT[short[2]]));
    }
    const generic = /^vec([234])$/.exec(name);
    if (generic && template?.length === 1) {
        return vector(Number(generic[1]), resolveType(template[0], constant));
    }
    if (name === "array" && template?.length >= 1) {
        const element = resolveType(template[0], constant);
        if (template.length === 1) {
            return array(element, null);
        }
        const length = template[1].kind === undefined ? { "kind": "identifier", "name": template[1].name, "line": template[1].line } : template[1];
        return array(element, Number(constant(length)));
    }
    if (name === "atomic" && template?.length === 1) {
        return atomic(resolveType(template[0], constant));
    }
    const kind = /^subgroup_matrix_(left|right|result)$/.exec(name);
    if (kind && template?.length === 3) {
        const size = (tree) => Number(constant(tree.kind === undefined ? { "kind": "identifier", "name": tree.name, "line": tree.line } : tree));
        return matrix(kind[1], resolveType(template[0], constant), size(template[1]), size(template[2]));
    }
    throw new WgslError(`Unknown type ${name}${template ? "<...>" : ""}.`, tree.line);
}

/** True if a name is a type's (a constructor where it is called). */
export function namesType(name) {
    return (Object.hasOwn(SCALARS, name) && !name.startsWith("abstract")) || /^vec[234][fhiu]?$/.test(name) || name === "array" || /^subgroup_matrix_(left|right|result)$/.test(name);
}
