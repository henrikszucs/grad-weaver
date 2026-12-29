// Building a dtype from its definition, without registering it (registry.js does that). A native
// dtype has a typed array; a packed integer, float or codebook has a codec of core/packed/,
// which codes its values in 1 to 32 bits.

import { BFLOAT16_LOOPS, createPacked, floatCodec, integerCodec, minifloatTable, tableCodec } from "../packed/index.js";

// The kinds of dtype, in promotion order: mixing two kinds gives the later one (promote.js).
export const KIND_ORDER = ["bool", "int", "float"];

// Checks a definition and creates its dtype, without registering it.
export function buildDType(definition) {
    const { name } = definition;
    if (definition.format !== undefined) {
        return floatDType(name, definition.format);
    }
    if (definition.levels !== undefined) {
        return codebookDType(name, definition);
    }
    if (definition.array === undefined && definition.kind === "int") {
        return integerDType(name, definition);
    }
    return nativeDType(definition);
}

function nativeDType({ name, kind, bits, array, signed = true }) {
    if (!KIND_ORDER.includes(kind)) {
        throw new TypeError(`Dtype "${name}": kind must be one of ${KIND_ORDER.join(", ")}.`);
    }
    if (!Number.isInteger(bits) || bits <= 0) {
        throw new TypeError(`Dtype "${name}": bits must be a positive integer.`);
    }
    if (typeof array !== "function" || typeof array.BYTES_PER_ELEMENT !== "number") {
        throw new TypeError(`Dtype "${name}": array must be a typed array constructor.`);
    }
    return Object.freeze({ name, kind, bits, "signed": kind !== "bool" && signed, array, "packed": null });
}

/**
 * A packed dtype.
 * - array: what kernels calculate in. It must hold every value of the dtype exactly.
 * - widen: the native dtype that holds every value of this one; used when dtypes are mixed.
 * - loops: the format's own loops of createPacked(), or null for the codec's.
 */
function packedDType(name, kind, bits, signed, codec, array, widen, extra = {}, loops = null) {
    return Object.freeze({ name, kind, bits, signed, array, widen, ...extra, "packed": createPacked(bits, codec, array, loops) });
}

function integerDType(name, { bits, signed = true }) {
    if (!Number.isInteger(bits) || bits < 1 || bits > 32) {
        throw new TypeError(`Dtype "${name}": a packed integer needs between 1 and 32 bits.`);
    }
    // Kernels calculate in doubles, which are exact for integers up to 2^53. An intermediate
    // result (a sum in matmul, say) therefore does not wrap before it is rounded back and
    // saturated, which it would in an Int32Array.
    const widen = `${signed ? "int" : "uint"}${bits <= 8 ? 8 : (bits <= 16 ? 16 : 32)}`;
    return packedDType(name, "int", bits, signed, integerCodec(bits, signed), Float64Array, widen);
}

function floatDType(name, format) {
    const { exponentBits, mantissaBits, infinity = false, nan = false } = format;
    const bits = 1 + exponentBits + mantissaBits;
    const wellFormed = Number.isInteger(exponentBits) && exponentBits >= 1
        && Number.isInteger(mantissaBits) && mantissaBits >= 0 && bits <= 32;
    if (!wellFormed) {
        throw new TypeError(`Dtype "${name}": a float format needs exponentBits >= 1, mantissaBits >= 0 and at most 32 bits in total.`);
    }
    if (infinity && !nan) {
        throw new TypeError(`Dtype "${name}": a float format with infinity must also have NaN.`);
    }
    if (nan && mantissaBits < 1) {
        // NaN is told apart from infinity (or from a number) by the mantissa.
        throw new TypeError(`Dtype "${name}": a float format with NaN needs at least 1 mantissa bit.`);
    }
    // Kernels calculate in doubles at most, which limits the exponent. A format that reserves
    // its highest exponent for infinity has half the range, so it may have one bit more.
    if (exponentBits > (infinity ? 11 : 10) || (infinity && exponentBits < 2)) {
        throw new TypeError(`Dtype "${name}": exponentBits must be ${infinity ? "2 to 11" : "1 to 10"} for this kind of format.`);
    }

    let codec;
    if (infinity === nan) {
        codec = floatCodec({ exponentBits, mantissaBits, "ieee": infinity });
    } else if (bits <= 16) {
        // A NaN without infinity (FP8 E4M3) has an irregular layout; it is looked up in a table.
        codec = tableCodec(minifloatTable(format));
    } else {
        throw new TypeError(`Dtype "${name}": a float format with more than 16 bits must have both infinity and NaN, or neither.`);
    }
    // float32 holds the values exactly if the exponent and the mantissa both fit.
    const fitsFloat32 = exponentBits <= (infinity ? 8 : 7) && mantissaBits <= 23;
    // Two names can state one layout ("fp4_e2m1" and "float4_e2m1"); `layout` tells that they do.
    // `format` is the layout as fields, for whoever rounds to it (backend/gpu/formats.js).
    const layout = `float:e${exponentBits}m${mantissaBits}:${infinity ? "ieee" : (nan ? "nan" : "plain")}`;
    const extra = { layout, "format": Object.freeze({ exponentBits, mantissaBits, infinity, nan }) };
    // bfloat16, the top half of a float32, has loops of its own through float32's bits.
    const loops = layout === "float:e8m7:ieee" ? BFLOAT16_LOOPS : null;
    return packedDType(name, "float", bits, true, codec, fitsFloat32 ? Float32Array : Float64Array, fitsFloat32 ? "float32" : "float64", extra, loops);
}

// The fewest bits that can tell `count` codebook levels apart.
export function codebookBits(count) {
    return Math.max(1, Math.ceil(Math.log2(count)));
}

function codebookDType(name, { levels, bits }) {
    // Levels are rounded to float32, because that is what kernels calculate in. A level that
    // is finite as a double can be infinite as a float32, so this is checked after rounding.
    const valid = Array.isArray(levels) && levels.length >= 1
        && levels.every((level) => typeof level === "number" && Number.isFinite(Math.fround(level)));
    if (!valid) {
        throw new TypeError(`Dtype "${name}": levels must be a non-empty array of finite numbers (within the range of float32).`);
    }
    if (levels.length > 65536) {
        throw new TypeError(`Dtype "${name}": a codebook can have at most 65536 levels, but got ${levels.length}.`);
    }
    const needed = codebookBits(levels.length);
    const used = bits ?? needed;
    if (!Number.isInteger(used) || used < needed || used > 16) {
        throw new TypeError(`Dtype "${name}": ${levels.length} levels need between ${needed} and 16 bits.`);
    }
    const rounded = levels.map(Math.fround);
    return packedDType(name, "float", used, true, tableCodec(Float64Array.from(rounded)), Float32Array, "float32", { "levels": Object.freeze(rounded) });
}
