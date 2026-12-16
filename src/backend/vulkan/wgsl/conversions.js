// Conversions and constructors of the WGSL compiler: f32(x), u32(x), vec2<f32>(a, b), array<...>(...)
// and bitcast<T>(x), folded where the value is a constant. A float becomes an integer as in WGSL:
// rounded toward zero and saturated, NaN as 0 (SPIR-V leaves values out of range undefined, so
// they are clamped first). An integer becomes a narrower or wider one wrapped, or extended by its
// own sign; to bool, anything but 0 is true, NaN too.

import { fillMatrix } from "./matrices.js";
import { Glsl, Op } from "../spirv/enums.js";
import { constantId, materialize, typeOf, valueOf } from "./builder.js";
import { convertConstant, roundFloat } from "./constants.js";
import { WgslError } from "./lexer.js";
import { BOOL, concrete, isAbstract, scalar, scalarOf, sizeOf, withScalar } from "./types.js";
import { boolsLike, splat } from "./operators.js";

// The largest float of a width below `limit`, a power of two (2^31 for i32): the most that
// converts to the integer type.
function floatBelow(limit, width) {
    const rounded = roundFloat(width, limit);
    if (rounded < limit) {
        return rounded;
    }
    const view = new DataView(new ArrayBuffer(8));
    if (width === 64) {
        view.setFloat64(0, rounded);
        view.setBigUint64(0, view.getBigUint64(0) - 1n);
        return view.getFloat64(0);
    }
    if (width === 32) {
        view.setFloat32(0, rounded);
        view.setUint32(0, view.getUint32(0) - 1);
        return view.getFloat32(0);
    }
    view.setFloat16(0, rounded);
    view.setUint16(0, view.getUint16(0) - 1);
    return view.getFloat16(0);
}

// A runtime value of a float type as an integer type of 32 or 64 bits, as WGSL converts it.
function floatToInteger(context, id, from, to) {
    const { f } = context;
    const source = scalarOf(from);
    const target = scalarOf(to);
    const most = 2 ** (target.signed ? target.width - 1 : target.width);
    const low = target.signed ? -most : 0;
    const high = floatBelow(most, source.width);
    const clamped = f.result(Op.ExtInst, typeOf(context, from), context.module.glsl(), Glsl.FClamp, id, splat(context, from, low), splat(context, from, high));
    const converted = f.result(target.signed ? Op.ConvertFToS : Op.ConvertFToU, typeOf(context, to), clamped);
    const nan = f.result(Op.IsNan, typeOf(context, boolsLike(from)), id);
    return f.result(Op.Select, typeOf(context, to), nan, splat(context, to, 0n), converted);
}

// A runtime value of an integer type as another integer type: same width, the same bits; else
// extended by the source's sign, or cut to the narrower width.
function integerToInteger(context, id, from, to) {
    const { f } = context;
    const source = scalarOf(from);
    const target = scalarOf(to);
    if (source.width === target.width) {
        return f.result(Op.Bitcast, typeOf(context, to), id);
    }
    // UConvert's result is unsigned and SConvert's of the source's sign, then the bits as `to`.
    const sameSign = withScalar(from, scalar(`${source.signed ? "i" : "u"}${target.width}`));
    const resized = f.result(source.signed ? Op.SConvert : Op.UConvert, typeOf(context, sameSign), id);
    return sameSign === to ? resized : f.result(Op.Bitcast, typeOf(context, to), resized);
}

/** A runtime value (id, of type `from`) as type `to` (of the same shape), as WGSL converts. */
export function convertRuntime(context, id, from, to) {
    const { f } = context;
    const source = scalarOf(from);
    const target = scalarOf(to);
    if (from === to) {
        return id;
    }
    if (target.scalar === "bool") {
        const opcode = source.scalar === "float" ? Op.FUnordNotEqual : Op.INotEqual;
        return f.result(opcode, typeOf(context, boolsLike(from)), id, splat(context, from, 0n));
    }
    if (source.scalar === "bool") {
        return f.result(Op.Select, typeOf(context, to), id, splat(context, to, 1n), splat(context, to, 0n));
    }
    if (source.scalar === "float") {
        if (target.scalar === "float") {
            return f.result(Op.FConvert, typeOf(context, to), id);
        }
        if (target.width < 32) {
            const wide = withScalar(to, scalar(`${target.signed ? "i" : "u"}32`));
            return integerToInteger(context, floatToInteger(context, id, from, wide), wide, to);
        }
        return floatToInteger(context, id, from, to);
    }
    if (target.scalar === "float") {
        return f.result(source.signed ? Op.ConvertSToF : Op.ConvertUToF, typeOf(context, to), id);
    }
    return integerToInteger(context, id, from, to);
}

// A value as another type of the same shape, explicitly: folded for a constant.
function convertValue(context, value, to) {
    const read = valueOf(context, value);
    if (read.constant !== undefined) {
        return convertConstant(read, to, true);
    }
    return { "type": to, "id": convertRuntime(context, read.id, read.type, to) };
}

/**
 * A constructor of a type called with values: a scalar converts its argument; a vector repeats a
 * scalar, converts a vector, or gathers components and vectors; an array gathers its elements.
 * Without arguments, the type's zero.
 */
export function construct(context, type, args) {
    if (type.kind === "matrix") {
        return fillMatrix(context, type, args);
    }
    if (args.length === 0) {
        return { type, "id": context.module.m.nullConstant(typeOf(context, type)) };
    }
    if (type.kind === "scalar") {
        return convertValue(context, args[0], type);
    }
    if (type.kind === "vector") {
        const reads = args.map((arg) => valueOf(context, arg));
        if (reads.length === 1 && reads[0].type.kind === "vector") {
            return convertValue(context, reads[0], type);
        }
        if (reads.length === 1) {
            // A scalar, in every component.
            const one = convertValue(context, reads[0], type.element);
            if (one.constant !== undefined) {
                return { type, "constant": Array(type.count).fill(one.constant) };
            }
            const id = materialize(context, one);
            return { type, "id": context.f.result(Op.CompositeConstruct, typeOf(context, type), ...Array(type.count).fill(id)) };
        }
        // Components: scalars, and the components of vectors among them.
        const parts = reads.map((read) => convertValue(context, read, withScalar(read.type, type.element)));
        if (parts.every((part) => part.constant !== undefined)) {
            return { type, "constant": parts.flatMap((part) => (part.type.kind === "vector" ? part.constant : [part.constant])) };
        }
        return { type, "id": context.f.result(Op.CompositeConstruct, typeOf(context, type), ...parts.map((part) => materialize(context, part))) };
    }
    if (type.kind === "array") {
        if (args.length !== type.count) {
            throw new WgslError(`${type.name} takes ${type.count} elements, not ${args.length}.`);
        }
        const parts = args.map((arg) => convertValue(context, arg, type.element));
        if (parts.every((part) => part.constant !== undefined && part.type.kind === "scalar")) {
            return { type, "constant": parts.map((part) => part.constant) };
        }
        return { type, "id": context.f.result(Op.CompositeConstruct, typeOf(context, type), ...parts.map((part) => materialize(context, part))) };
    }
    throw new WgslError(`${type.name} has no constructor.`);
}

/** bitcast<to>(value): the same bits as another type of the same size. */
export function bitcast(context, to, value) {
    let read = valueOf(context, value);
    if (isAbstract(scalarOf(read.type))) {
        // An abstract integer as an unsigned one of the target's width (bitcast<f64>(0x7ff8...)).
        const width = scalarOf(to).width ?? 32;
        const bits = read.type.kind === "scalar" && scalarOf(read.type).scalar === "abstract-int" ? withScalar(to, scalar(`u${width}`)) : concrete(read.type);
        read = convertConstant(read, bits, true);
    }
    if (sizeOf(read.type) !== sizeOf(to) || scalarOf(to) === BOOL) {
        throw new WgslError(`bitcast<${to.name}> of ${read.type.name}: their sizes differ.`);
    }
    if (read.type === to) {
        return read;
    }
    return { "type": to, "id": context.f.result(Op.Bitcast, typeOf(context, to), materialize(context, read)) };
}

// A constant's id as a value, for arguments that must be ids.
export const idOf = (context, value) => (value.id ?? constantId(context, value));
