// Data type registry. Dtypes are registered, not hard-coded, so that more can be added
// (see "Data types" in docs/plans/core-architecture.md).
//
// There are two families:
// - native dtypes have a JavaScript typed array (float32, int8, ...), plus bool;
// - packed dtypes have 1 to 32 bits per element and no typed array: floats of any layout
//   (FP4, FP8, bfloat16, ...), integers of any width (int4, uint13, ...) and codebooks.
//   See packed.js.
// 64-bit integers are not supported: their values are BigInts, which kernels cannot mix with
// numbers.
//
// Packed integers and floats need no registration. Their name states their whole layout, and
// the dtype is created the first time the name is used:
// - "int5", "uint13":        an integer with that many bits (1 to 32);
// - "float6_e3m2":           a float with 6 bits: 1 sign, 3 exponent, 2 mantissa; every
//                            pattern is a number (no infinity, no NaN);
// - "float16_e5m10_ieee":    the same layout with the highest exponent reserved for infinity
//                            and NaN, as in IEEE 754;
// - "float8_e4m3_nan":       a single NaN pattern and no infinity (at most 16 bits).
// The public classes in src/dtypes/ (Integer, Float, Codebook) produce these names.
//
// Every function here that takes a dtype accepts its name or an object with a `name`.

import { createPacked, floatCodec, integerCodec, minifloatTable, tableCodec } from "./packed.js";

const registry = new Map();

// Promotion order of the kinds: mixing two kinds gives the later one.
const KIND_ORDER = ["bool", "int", "float"];

// Typed arrays whose dtype is implied when a Tensor is created without a "dtype" option.
const inferable = new Map();

/**
 * Registers a dtype and returns it.
 *
 * Every dtype has a `name`. Then one of:
 * - a native dtype: `kind` ("bool", "int", "float"), `bits`, `array` (typed array constructor),
 *   optional `signed` (default true) and `infer` (a typed array of this type implies the dtype);
 * - a packed float: `format: { exponentBits, mantissaBits, infinity?, nan? }`, up to 32 bits;
 * - a packed integer: `kind: "int"`, `bits` (1 to 32), optional `signed`;
 * - a codebook: `levels`, the list of values the dtype can hold (any quantization scheme).
 *
 * The registered dtype has: name, kind, bits, signed, array (what kernels calculate in) and
 * `packed` (null for native dtypes; otherwise quantize/encode/decode, see packed.js).
 */
export function defineDType(definition) {
    const name = definition?.name;
    if (typeof name !== "string" || name === "") {
        throw new TypeError("A dtype needs a non-empty name.");
    }
    if (registry.has(name)) {
        throw new Error(`Dtype "${name}" is already defined.`);
    }

    const dtype = buildDType(definition);
    registry.set(name, dtype);
    if (definition.infer && !dtype.packed) {
        // By the array's type name, so that arrays from another realm (an iframe, a worker)
        // and subclasses such as Node's Buffer are recognised too.
        inferable.set(dtype.array.name, dtype);
    }
    return dtype;
}

// Checks a definition and creates its dtype, without registering it.
function buildDType(definition) {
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
 */
function packedDType(name, kind, bits, signed, codec, array, widen, extra = {}) {
    return Object.freeze({ name, kind, bits, signed, array, widen, ...extra, "packed": createPacked(bits, codec, array) });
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
    const layout = `float:e${exponentBits}m${mantissaBits}:${infinity ? "ieee" : (nan ? "nan" : "plain")}`;
    return packedDType(name, "float", bits, true, codec, fitsFloat32 ? Float32Array : Float64Array, fitsFloat32 ? "float32" : "float64", { layout });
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

// The definition of a dtype whose name states its layout, or undefined. See the top of this
// file. Numbers are written without leading zeros, so that a layout has one name of this kind.
function definitionFromName(name) {
    if (typeof name !== "string") {
        return undefined;
    }
    const integer = /^(u?)int([1-9]\d?)$/.exec(name);
    if (integer) {
        return { name, "kind": "int", "bits": Number(integer[2]), "signed": integer[1] === "" };
    }
    const float = /^float([1-9]\d*)_e([1-9]\d*)m(0|[1-9]\d*)(_ieee|_nan)?$/.exec(name);
    if (float) {
        const [bits, exponentBits, mantissaBits] = float.slice(1, 4).map(Number);
        if (bits !== 1 + exponentBits + mantissaBits) {
            throw new TypeError(`Dtype "${name}": 1 sign bit, ${exponentBits} exponent bits and ${mantissaBits} mantissa bits make ${1 + exponentBits + mantissaBits} bits, not ${bits}.`);
        }
        return { name, "format": { exponentBits, mantissaBits, "infinity": float[4] === "_ieee", "nan": float[4] !== undefined } };
    }
    return undefined;
}

// Creates and registers a dtype from its name alone, if the name describes one.
function fromName(name) {
    const definition = definitionFromName(name);
    return definition && defineDType(definition);
}

// A dtype is given by its name, or by an object that carries the name (a gw.dtypes class).
function nameOf(dtype) {
    return typeof dtype === "object" && dtype !== null ? dtype.name : dtype;
}

// True for a registered dtype, and for a name that describes one. Asking registers nothing:
// the dtype is created when it is first used.
export function hasDType(dtype) {
    const name = nameOf(dtype);
    if (registry.has(name)) {
        return true;
    }
    try {
        const definition = definitionFromName(name);
        return definition !== undefined && buildDType(definition) !== undefined;
    } catch {
        return false;
    }
}

export function getDType(nameOrObject) {
    const name = nameOf(nameOrObject);
    const dtype = registry.get(name) ?? fromName(name);
    if (!dtype) {
        throw new TypeError(`Unknown dtype "${String(name)}". Known dtypes: ${[...registry.keys()].join(", ")}; also "int<bits>", "uint<bits>" and "float<bits>_e<exponent bits>m<mantissa bits>" with an optional "_ieee" or "_nan".`);
    }
    return dtype;
}

// Names of the dtypes registered so far: the built-in ones, those added with defineDType(),
// and those created from their name.
export function listDTypes() {
    return [...registry.keys()];
}

// The dtype a typed array implies, or undefined if there is none (e.g. BigInt64Array).
// A Uint8Array means "uint8"; for booleans, pass the dtype.
export function inferDType(values) {
    return inferable.get(Object.prototype.toString.call(values).slice(8, -1));
}

// A packed dtype takes part in promotion as the native dtype that holds all its values.
function widened(dtype) {
    return dtype.packed ? getDType(dtype.widen) : dtype;
}

/**
 * True if two dtypes are one: the same dtype, or two names of one layout ("fp8_e4m3" and
 * "float8_e4m3_nan"). Values of either are values of the other, in the same host array, so
 * they can be fed, assigned and stacked as each other.
 */
export function sameDType(a, b) {
    const first = getDType(a);
    const second = getDType(b);
    return first === second || (first.layout !== undefined && first.layout === second.layout);
}

/**
 * The dtype of a result that combines two dtypes:
 * - the same dtype twice: that dtype (so arithmetic on a narrow dtype stays narrow); for two
 *   names of one layout, the one defined first, whatever the order of the operands: the
 *   industry name ("fp8_e4m3", not "float8_e4m3_nan");
 * - a packed dtype with anything else: it first widens to float32 (small floats and codebooks)
 *   or to the integer type that holds it;
 * - different kinds: the later kind wins, with its own width (int32 with float32 is float32);
 * - same kind: the wider one;
 * - a signed with an unsigned integer: the smallest signed integer that holds both
 *   (uint8 with int8 is int16), or the widest float if there is none (uint32 with int32).
 */
export function promote(a, b) {
    if (sameDType(a, b)) {
        const [x, y] = [getDType(a).name, getDType(b).name];
        const order = [...registry.keys()];
        return order.indexOf(x) <= order.indexOf(y) ? x : y;
    }
    const first = widened(getDType(a));
    const second = widened(getDType(b));
    const order = KIND_ORDER.indexOf(first.kind) - KIND_ORDER.indexOf(second.kind);
    if (order !== 0) {
        return order > 0 ? first.name : second.name;
    }
    if (first.signed === second.signed) {
        return first.bits >= second.bits ? first.name : second.name;
    }
    const [signed, unsigned] = first.signed ? [first, second] : [second, first];
    if (signed.bits > unsigned.bits) {
        return signed.name;
    }
    const natives = [...registry.values()].filter((dtype) => !dtype.packed);
    const holdsBoth = natives
        .filter((dtype) => dtype.kind === "int" && dtype.signed && dtype.bits > unsigned.bits)
        .sort((x, y) => x.bits - y.bits)[0];
    const widestFloat = natives.filter((dtype) => dtype.kind === "float").sort((x, y) => y.bits - x.bits)[0];
    return (holdsBoth ?? widestFloat).name;
}

/**
 * Converts values to another dtype. Always returns a new typed array.
 * - to bool: anything that is not zero is true (NaN included);
 * - to a native integer: truncates towards zero, and wraps out-of-range values (300 is 44 as uint8);
 * - to a packed dtype: rounds to the nearest value it can hold, and saturates at its limits.
 *   This is quantization.
 */
export function castValues(values, to) {
    const target = getDType(to);
    if (target.packed) {
        return target.packed.quantize(values);
    }
    if (target.kind === "bool") {
        const result = new target.array(values.length);
        for (let i = 0; i < values.length; i++) {
            result[i] = values[i] !== 0 ? 1 : 0;
        }
        return result;
    }
    return new target.array(values);
}

// True for a typed array (a DataView is a view too, but holds no elements).
export function isTypedArray(value) {
    return ArrayBuffer.isView(value) && !(value instanceof DataView);
}

// Rejects a plain array that holds anything but numbers (a nested array, a string, a hole):
// a typed array would silently turn those into NaN or 0.
export function requireNumbers(data, what) {
    if (!Array.isArray(data)) {
        return;
    }
    for (let i = 0; i < data.length; i++) {
        if (typeof data[i] !== "number") {
            const found = Array.isArray(data[i]) ? "an array (values are given flat, with a shape)" : typeof data[i];
            throw new TypeError(`${what} must hold numbers, but element ${i} is ${found}.`);
        }
    }
}

// Copies a typed array or an array of numbers into what kernels calculate in for a dtype.
export function valuesFrom(data, dtype) {
    const target = getDType(dtype);
    return target.kind === "bool" || target.packed ? castValues(data, dtype) : new target.array(data);
}

// --- Native dtypes ----------------------------------------------------------------------------

// Float16Array is recent (Node 24, current browsers); without it, float16 is not available.
if (typeof Float16Array === "function") {
    defineDType({ "name": "float16", "kind": "float", "bits": 16, "array": Float16Array, "infer": true });
}
defineDType({ "name": "float32", "kind": "float", "bits": 32, "array": Float32Array, "infer": true });
defineDType({ "name": "float64", "kind": "float", "bits": 64, "array": Float64Array, "infer": true });

defineDType({ "name": "int8", "kind": "int", "bits": 8, "array": Int8Array, "infer": true });
defineDType({ "name": "int16", "kind": "int", "bits": 16, "array": Int16Array, "infer": true });
defineDType({ "name": "int32", "kind": "int", "bits": 32, "array": Int32Array, "infer": true });
defineDType({ "name": "uint8", "kind": "int", "bits": 8, "signed": false, "array": Uint8Array, "infer": true });
defineDType({ "name": "uint16", "kind": "int", "bits": 16, "signed": false, "array": Uint16Array, "infer": true });
defineDType({ "name": "uint32", "kind": "int", "bits": 32, "signed": false, "array": Uint32Array, "infer": true });

// One byte per value, 0 or 1. Stored in a Uint8Array, but never inferred from one.
defineDType({ "name": "bool", "kind": "bool", "bits": 8, "array": Uint8Array });

// --- Packed dtypes ----------------------------------------------------------------------------

// The industry formats have short names of their own. They are also reachable by layout:
// fp4_e2m1 is float4_e2m1, fp8_e4m3 is float8_e4m3_nan, fp8_e5m2 is float8_e5m2_ieee and
// bfloat16 is float16_e8m7_ieee. Both names stay valid and a tensor keeps the one it was
// given; sameDType() and promote() know that they are one layout.

// 4-bit float of the OCP Microscaling (MX) formats: +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}.
defineDType({ "name": "fp4_e2m1", "format": { "exponentBits": 2, "mantissaBits": 1 } });
// 8-bit floats of the OCP FP8 formats. E4M3: more precision, largest value 448.
defineDType({ "name": "fp8_e4m3", "format": { "exponentBits": 4, "mantissaBits": 3, "nan": true } });
// E5M2: more range (largest value 57344), with infinity.
defineDType({ "name": "fp8_e5m2", "format": { "exponentBits": 5, "mantissaBits": 2, "infinity": true, "nan": true } });
// The upper 16 bits of a float32: float32's range with 8 bits of precision.
defineDType({ "name": "bfloat16", "format": { "exponentBits": 8, "mantissaBits": 7, "infinity": true, "nan": true } });

defineDType({ "name": "int4", "kind": "int", "bits": 4 });
defineDType({ "name": "uint4", "kind": "int", "bits": 4, "signed": false });
