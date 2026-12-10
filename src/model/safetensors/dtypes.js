// The dtypes of a safetensors file: each code with the bytes of one element and the GradWeaver
// dtype it is read as (null for those GradWeaver lacks: int64 and uint64 are read as int32 and
// uint32 where every value fits; others are refused), and how values become bytes and back.

import { getDType, sameDType } from "../../core/dtype/index.js";
import { decodeValues } from "../file/format.js";

// Code -> [bytes per element, GradWeaver dtype].
const CODES = {
    "BOOL": [1, "bool"],
    "I8": [1, "int8"],
    "U8": [1, "uint8"],
    "I16": [2, "int16"],
    "U16": [2, "uint16"],
    "I32": [4, "int32"],
    "U32": [4, "uint32"],
    "I64": [8, null],
    "U64": [8, null],
    "F16": [2, "float16"],
    "BF16": [2, "bfloat16"],
    "F32": [4, "float32"],
    "F64": [8, "float64"],
    "F8_E4M3": [1, "fp8_e4m3"],
    "F8_E5M2": [1, "fp8_e5m2"],
    "F8_E8M0": [1, null],
    "C64": [8, null]
};

// The 64-bit integers, read as the 32-bit ones where every value fits: [dtype, least, most].
const WIDE = { "I64": ["int32", -(2n ** 31n), 2n ** 31n - 1n], "U64": ["uint32", 0n, 2n ** 32n - 1n] };

// The bytes of one element of a code, or undefined for a code that is not one.
export function widthOf(code) {
    return Object.hasOwn(CODES, code) ? CODES[code][0] : undefined;
}

// The GradWeaver dtype a code is read as, or null where it has none.
export function readDType(code) {
    return WIDE[code]?.[0] ?? CODES[code][1];
}

// The code of a GradWeaver dtype, such as "F32", or undefined where a file has none for it.
export function fileDType(dtype) {
    return Object.keys(CODES).find((code) => CODES[code][1] !== null && sameDType(CODES[code][1], dtype));
}

/**
 * The bytes of values of a dtype, as a safetensors file holds them. `values` is the typed array
 * that the dtype calculates in (GradWeaver's own): a native dtype's bytes as they are; bfloat16
 * as the upper halves of float32 (its values are float32 values with 16 bits to spare); fp8 as
 * the codes of its packed form, which are the bits of the format.
 */
export function bytesOf(values, dtype) {
    const { packed } = getDType(dtype);
    if (sameDType(dtype, "bfloat16")) {
        const words = new Uint32Array(Float32Array.from(values).buffer);
        return new Uint8Array(Uint16Array.from(words, (word) => word >>> 16).buffer);
    }
    if (packed) {
        return packed.encode(values);
    }
    return new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
}

/**
 * The values of `count` elements of a code from their bytes (at the start of a buffer of their
 * own), in the typed array of readDType(code); undefined for a 64-bit integer with a value that
 * does not fit in 32 bits.
 */
export function valuesOf(bytes, code, count) {
    if (code === "BF16") {
        const halves = new Uint16Array(bytes.buffer, bytes.byteOffset, count);
        return new Float32Array(Uint32Array.from(halves, (half) => half << 16).buffer);
    }
    if (Object.hasOwn(WIDE, code)) {
        const [dtype, least, most] = WIDE[code];
        const wide = new (code === "I64" ? BigInt64Array : BigUint64Array)(bytes.buffer, bytes.byteOffset, count);
        const values = new (getDType(dtype).array)(count);
        for (let index = 0; index < count; index++) {
            if (wide[index] < least || wide[index] > most) {
                return undefined;
            }
            values[index] = Number(wide[index]);
        }
        return values;
    }
    return decodeValues(bytes, CODES[code][1], count);
}
