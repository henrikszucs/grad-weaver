// Indexing and members in the WGSL compiler: array[index], vector[index], vector.x and swizzles
// (vector.xy), on references (memory: an access chain to the element, which stays a reference)
// and on values. A storage buffer is reached by its address (a pointer to its first element,
// whose type is decorated with its stride): an element by PtrAccessChain with a 64-bit index,
// read and written with its alignment, so a buffer can pass 4 GiB.

import { Op, StorageClass } from "../spirv/enums.js";
import { coerce, materialize, typeOf, valueOf } from "./builder.js";
import { WgslError } from "./lexer.js";
import { alignmentOf, concrete, isInteger, scalar, scalarOf, strideOf, typeId, vector } from "./types.js";

const COMPONENTS = { "x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3 };

// The pointer type of `type` in a storage class (a physical one decorated with a stride where
// `stride` is given: the base of PtrAccessChain).
function pointerTypeOf(context, storageClass, type, stride) {
    const { m, used } = context.module;
    const explicit = storageClass === StorageClass.PhysicalStorageBuffer;
    return m.pointerType(storageClass, typeId(m, type, used, explicit), stride);
}

/**
 * A reference to a storage buffer's elements of `element`, from its address (a u64 id): the
 * base that index() steps from.
 */
export function storageBase(context, element, address) {
    const pointer = pointerTypeOf(context, StorageClass.PhysicalStorageBuffer, element, strideOf(element));
    return context.f.early(Op.ConvertUToPtr, pointer, address);
}

// An index as a 64-bit integer id, for a storage buffer's elements.
function wideIndex(context, index) {
    const read = valueOf(context, index);
    if (read.constant !== undefined) {
        return context.module.m.constant(typeOf(context, scalar("u64")), BigInt(read.constant));
    }
    const type = concrete(read.type);
    const id = materialize(context, read);
    if (type.width === 64) {
        return id;
    }
    const wide = scalar(type.signed ? "i64" : "u64");
    return context.f.result(type.signed ? Op.SConvert : Op.UConvert, typeOf(context, wide), id);
}

/** base[index]: of a reference, a reference to the element; of a value, the element's value. */
export function index(context, base, indexValue) {
    if (!isInteger(valueOf(context, indexValue).type)) {
        throw new WgslError("An index must be an integer.");
    }
    const { type } = base;
    const element = type.kind === "vector" ? type.element : type.element;
    if (element === undefined) {
        throw new WgslError(`A value of ${type.name} has no elements.`);
    }
    if (base.reference && base.storageClass === StorageClass.PhysicalStorageBuffer && type.kind === "array" && base.base !== undefined) {
        const pointer = pointerTypeOf(context, StorageClass.PhysicalStorageBuffer, element, strideOf(element));
        const id = context.f.result(Op.PtrAccessChain, pointer, base.base, wideIndex(context, indexValue));
        return { "type": element, "reference": true, "pointer": id, "storageClass": base.storageClass, "align": alignmentOf(element) };
    }
    if (base.reference) {
        const position = materialize(context, coerce(context, indexValue, concrete(valueOf(context, indexValue).type)));
        const pointer = pointerTypeOf(context, base.storageClass, element);
        const id = context.f.result(Op.AccessChain, pointer, base.pointer, position);
        return { "type": element, "reference": true, "pointer": id, "storageClass": base.storageClass, "align": Math.min(base.align ?? 16, alignmentOf(element)) };
    }
    const position = valueOf(context, indexValue);
    if (base.constant !== undefined && position.constant !== undefined) {
        return { "type": element, "constant": base.constant[Number(position.constant)] };
    }
    if (position.constant !== undefined) {
        return { "type": element, "id": context.f.result(Op.CompositeExtract, typeOf(context, element), materialize(context, base), Number(position.constant)) };
    }
    if (type.kind === "vector") {
        return { "type": element, "id": context.f.result(Op.VectorExtractDynamic, typeOf(context, element), materialize(context, base), materialize(context, position)) };
    }
    // An array value indexed at run time: held in a variable of the function, then read.
    const variable = context.f.variable(pointerTypeOf(context, StorageClass.Function, type));
    context.f.emit(Op.Store, variable, materialize(context, base));
    return index(context, { type, "reference": true, "pointer": variable, "storageClass": StorageClass.Function }, position);
}

/** base.name: a vector's component (x, y, z, w; r, g, b, a), or several (a swizzle, read only). */
export function member(context, base, name) {
    const { type } = base;
    if (type.kind !== "vector" || ![...name].every((letter) => Object.hasOwn(COMPONENTS, letter))) {
        throw new WgslError(`A value of ${type.name} has no member ${name}.`);
    }
    const positions = [...name].map((letter) => COMPONENTS[letter]);
    if (positions.some((position) => position >= type.count)) {
        throw new WgslError(`${type.name} has no component ${name}.`);
    }
    if (positions.length === 1) {
        return index(context, base, { "type": scalar("u32"), "constant": positions[0] });
    }
    const read = valueOf(context, base);
    const result = vector(positions.length, scalarOf(type));
    if (read.constant !== undefined) {
        return { "type": result, "constant": positions.map((position) => read.constant[position]) };
    }
    const id = materialize(context, read);
    return { "type": result, "id": context.f.result(Op.VectorShuffle, typeOf(context, result), id, id, ...positions) };
}
