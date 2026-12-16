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
// The whole subgroup takes part in each, as SPIR-V asks; `colMajor` is a constant. A matrix's
// components are floats here (f16, bf16, f32); the GPU backends multiply 16-bit floats into f32.

import { CooperativeMatrixLayout, MemoryAccess, Op, StorageClass } from "../spirv/enums.js";
import { index } from "./access.js";
import { coerce, materialize, typeOf, valueOf } from "./builder.js";
import { WgslError } from "./lexer.js";
import { U32 } from "./types.js";

export const MATRIX_BUILTINS = new Set(["subgroupMatrixLoad", "subgroupMatrixStore", "subgroupMatrixMultiplyAccumulate", "subgroupMatrixMultiply"]);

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
