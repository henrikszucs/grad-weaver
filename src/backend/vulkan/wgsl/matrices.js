// Dawn's subgroup matrices in the WGSL compiler (chromium_experimental_subgroup_matrix), written as
// SPIR-V's cooperative matrices (SPV_KHR_cooperative_matrix), which a GPU's matrix units multiply:
// - subgroup_matrix_result<f32, N, M>(value): a matrix filled with one value (a zero accumulator);
// - subgroupMatrixLoad<T>(&array, offset, colMajor, stride): matrix T from the elements of an array
//   (a storage buffer, or workgroup memory) from `offset` on, its rows (or with `colMajor` its
//   columns) `stride` elements apart; the array's elements need not be the matrix's components
//   (bfloat16 held as u16: ../dtypes.js);
// - subgroupMatrixStore(&array, offset, value, colMajor, stride): the same, into the array;
// - subgroupMatrixMultiplyAccumulate(left, right, result): left x right + result, its sums in the
//   result's type; subgroupMatrixMultiply<R>(left, right) of a zero result.
// The compiler's own, after SPV_NV_cooperative_matrix2 (a device's `matrixElements`), so that
// work on each element of a matrix of sums stays in the matrix units' registers (attention's
// weights: docs/plans/done/2026-12-17-rest-of-the-gap.md, Part 2):
// - subgroupMatrixElementwise(m, f, extra...): a matrix of sums like m, each element
//   f(row, column, value, extra...) of m's, f a function of the module (fn f(row: u32, column: u32,
//   value: f32, ...) -> f32); an extra matrix of m's type gives f its element at the same place;
// - subgroupMatrixConvert<T>(m): a matrix of sums as the left matrix T of 16-bit floats, each
//   value rounded to it;
// - subgroupMatrixRowReduce(m, f): a matrix of sums like m, each element of a row the
//   combination of that row's elements of m by f (fn f(a: f32, b: f32) -> f32, commutative and
//   associative: softmax's largest score, or a sum).
// The whole subgroup takes part in each, as SPIR-V asks; `colMajor` is a constant. A matrix's
// components are floats here (f16, bf16, f32); the GPU backends multiply 16-bit floats into f32.

import { CooperativeMatrixLayout, MemoryAccess, Op, StorageClass } from "../spirv/enums.js";
import { index } from "./access.js";
import { coerce, materialize, typeOf, valueOf } from "./builder.js";
import { WgslError } from "./lexer.js";
import { U32 } from "./types.js";

export const MATRIX_BUILTINS = new Set(["subgroupMatrixLoad", "subgroupMatrixStore", "subgroupMatrixMultiplyAccumulate", "subgroupMatrixMultiply", "subgroupMatrixConvert"]);

/** A matrix of `type` filled with one value, which becomes its component's type. */
export function fillMatrix(context, type, args) {
    if (args.length !== 1) {
        throw new WgslError(`${type.name}(...) takes one value, which fills it.`);
    }
    const id = materialize(context, coerce(context, valueOf(context, args[0]), type.component));
    return { type, "id": context.f.result(Op.CompositeConstruct, typeOf(context, type), id) };
}

// The pointer to the element at `offset` of the array that `reference` is, and the memory operands
// of a load or store through it (a storage buffer's, by its address, Aligned).
function elementAt(context, reference, offset) {
    if (!reference?.reference || reference.type.kind !== "array") {
        throw new WgslError("A subgroup matrix is loaded from and stored into an array: &buffer or &workgroupArray.");
    }
    const element = index(context, reference, offset);
    const memory = element.storageClass === StorageClass.PhysicalStorageBuffer ? [MemoryAccess.Aligned, element.align] : [];
    return { "pointer": element.pointer, memory };
}

// A constant bool, whether the matrix lies column-major in memory, as its layout's constant.
function layoutOf(context, value) {
    const read = valueOf(context, value);
    if (read.constant === undefined) {
        throw new WgslError("Whether a subgroup matrix is column-major must be a constant.");
    }
    return context.module.m.constant(typeOf(context, U32), read.constant ? CooperativeMatrixLayout.ColumnMajorKHR : CooperativeMatrixLayout.RowMajorKHR);
}

const u32Of = (context, value) => materialize(context, coerce(context, valueOf(context, value), U32));

// The type of a matrix argument, which must be a subgroup matrix of `use`.
function matrixOf(context, value, use, name) {
    const read = valueOf(context, value);
    if (read.type?.kind !== "matrix" || read.type.use !== use) {
        throw new WgslError(`${name} takes a subgroup_matrix_${use} there, not ${read.type?.name}.`);
    }
    return read;
}

// left x right + result, checked: left M x K, right K x N, result M x N.
function multiplyAdd(context, left, right, result, name) {
    const [a, b, c] = [matrixOf(context, left, "left", name), matrixOf(context, right, "right", name), matrixOf(context, result, "result", name)];
    if (a.type.rows !== c.type.rows || b.type.columns !== c.type.columns || a.type.columns !== b.type.rows) {
        throw new WgslError(`${name}: ${a.type.name} x ${b.type.name} is no ${c.type.name}.`);
    }
    const ids = [a, b, c].map((read) => materialize(context, read));
    return { "type": c.type, "id": context.f.result(Op.CooperativeMatrixMulAddKHR, typeOf(context, c.type), ...ids) };
}

/** A call of a subgroup matrix builtin; `typeIn(tree)` resolves its template's type. */
export function callMatrix(context, name, template, args, typeIn) {
    switch (name) {
        case "subgroupMatrixLoad": {
            const type = template?.length === 1 ? typeIn(template[0]) : null;
            if (type?.kind !== "matrix" || args.length !== 4) {
                throw new WgslError("subgroupMatrixLoad<T>(&array, offset, colMajor, stride) loads a subgroup matrix T.");
            }
            const { pointer, memory } = elementAt(context, args[0], args[1]);
            const id = context.f.result(Op.CooperativeMatrixLoadKHR, typeOf(context, type), pointer, layoutOf(context, args[2]), u32Of(context, args[3]), ...memory);
            return { type, id };
        }
        case "subgroupMatrixStore": {
            if (args.length !== 5) {
                throw new WgslError("subgroupMatrixStore(&array, offset, value, colMajor, stride) stores a subgroup matrix.");
            }
            const value = valueOf(context, args[2]);
            if (value.type?.kind !== "matrix") {
                throw new WgslError(`subgroupMatrixStore stores a subgroup matrix, not ${value.type?.name}.`);
            }
            const { pointer, memory } = elementAt(context, args[0], args[1]);
            context.f.emit(Op.CooperativeMatrixStoreKHR, pointer, materialize(context, value), layoutOf(context, args[3]), u32Of(context, args[4]), ...memory);
            return { "type": null };
        }
        case "subgroupMatrixConvert": {
            const type = template?.length === 1 ? typeIn(template[0]) : null;
            const from = args.length === 1 ? valueOf(context, args[0]) : null;
            if (type?.kind !== "matrix" || type.use !== "left" || type.component.width !== 16 || from?.type?.kind !== "matrix" || from.type.use !== "result" || from.type.rows !== type.rows || from.type.columns !== type.columns) {
                throw new WgslError("subgroupMatrixConvert<T>(m) makes a subgroup_matrix_result m the subgroup_matrix_left T of 16-bit floats, of its rows and columns.");
            }
            context.module.used.add("matrix-elements");
            return { type, "id": context.f.result(Op.FConvert, typeOf(context, type), materialize(context, from)) };
        }
        case "subgroupMatrixMultiplyAccumulate":
            if (args.length !== 3) {
                throw new WgslError("subgroupMatrixMultiplyAccumulate(left, right, result) takes three matrices.");
            }
            return multiplyAdd(context, args[0], args[1], args[2], name);
        default: {
            const type = template?.length === 1 ? typeIn(template[0]) : null;
            if (type?.kind !== "matrix" || type.use !== "result" || args.length !== 2) {
                throw new WgslError("subgroupMatrixMultiply<R>(left, right) multiplies into a subgroup_matrix_result R.");
            }
            return multiplyAdd(context, args[0], args[1], fillMatrix(context, type, [{ "type": type.component, "constant": 0 }]), name);
        }
    }
}

// Row of OpCooperativeMatrixReduceNV's reduce mask.
const ROWS = 0x1;

/** subgroupMatrixRowReduce(m, f), from the call's trees: see the file's comment. */
export function rowReduceMatrix(context, [matrixTree, fnTree, ...rest], evaluate) {
    const usage = "subgroupMatrixRowReduce(m, f) takes a subgroup_matrix_result m and the name of a function of the module, fn f(a, b) of m's component, returning it";
    const matrix = matrixTree === undefined ? null : valueOf(context, evaluate(matrixTree));
    const fn = fnTree?.kind === "identifier" ? context.module.functionNamed(fnTree.name) : undefined;
    if (matrix?.type?.kind !== "matrix" || matrix.type.use !== "result" || fn === undefined || rest.length > 0) {
        throw new WgslError(`${usage}.`);
    }
    const { id, params, returns } = context.module.declared(fn);
    const { component } = matrix.type;
    if (params.length !== 2 || params[0] !== component || params[1] !== component || returns !== component) {
        throw new WgslError(`${usage}.`);
    }
    context.module.used.add("matrix-elements");
    return { "type": matrix.type, "id": context.f.result(Op.CooperativeMatrixReduceNV, typeOf(context, matrix.type), materialize(context, matrix), ROWS, id) };
}

/**
 * subgroupMatrixElementwise(m, f, extra...), from the call's trees (`f` names a function of the
 * module): see the file's comment. `evaluate(tree)` gives an argument's value.
 */
export function elementwiseMatrix(context, [matrixTree, fnTree, ...extraTrees], evaluate) {
    const usage = "subgroupMatrixElementwise(m, f, extra...) takes a subgroup_matrix_result m and the name of a function of the module, fn f(row: u32, column: u32, value, extra...), of m's component";
    const matrix = matrixTree === undefined ? null : valueOf(context, evaluate(matrixTree));
    const fn = fnTree?.kind === "identifier" ? context.module.functionNamed(fnTree.name) : undefined;
    if (matrix?.type?.kind !== "matrix" || matrix.type.use !== "result" || fn === undefined) {
        throw new WgslError(`${usage}.`);
    }
    const { id, params, returns } = context.module.declared(fn);
    const extras = extraTrees.map((tree) => valueOf(context, evaluate(tree)));
    const { component } = matrix.type;
    // Each extra as its parameter takes it: a matrix of m's type by its elements.
    const takes = extras.map((extra) => (extra.type?.kind === "matrix" ? extra.type : null));
    const fits = params.length === 3 + extras.length && params[0] === U32 && params[1] === U32 && params[2] === component && returns === component
        && takes.every((type, k) => type === null || (type === matrix.type && params[3 + k] === component));
    if (!fits) {
        throw new WgslError(`${usage}, returning that component; an extra matrix of m's type is given by its elements.`);
    }
    context.module.used.add("matrix-elements");
    const ids = extras.map((extra, k) => materialize(context, takes[k] === null ? coerce(context, extra, params[3 + k]) : extra));
    return { "type": matrix.type, "id": context.f.result(Op.CooperativeMatrixPerElementOpNV, typeOf(context, matrix.type), materialize(context, matrix), id, ...ids) };
}
