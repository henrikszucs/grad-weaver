// The dtypes that a model exported to PyTorch can have: each GradWeaver dtype that PyTorch has
// too, with its name in Python and its code in a safetensors file, and how its values become
// the file's bytes (little-endian, as GradWeaver's files are).

import { getDType, sameDType } from "../../core/dtype/index.js";

const TABLE = [
    ["bool", "torch.bool", "BOOL"],
    ["int8", "torch.int8", "I8"],
    ["int16", "torch.int16", "I16"],
    ["int32", "torch.int32", "I32"],
    ["uint8", "torch.uint8", "U8"],
    ["uint16", "torch.uint16", "U16"],
    ["uint32", "torch.uint32", "U32"],
    ["float16", "torch.float16", "F16"],
    ["float32", "torch.float32", "F32"],
    ["float64", "torch.float64", "F64"],
    ["bfloat16", "torch.bfloat16", "BF16"],
    ["fp8_e4m3", "torch.float8_e4m3fn", "F8_E4M3"],
    ["fp8_e5m2", "torch.float8_e5m2", "F8_E5M2"]
];

// The entry of a dtype, by layout (two names of one layout are one dtype), or undefined.
function entryOf(dtype) {
    return TABLE.find(([name]) => sameDType(name, dtype));
}

// True if PyTorch has this dtype.
export function hasTorchDType(dtype) {
    return entryOf(dtype) !== undefined;
}

// The dtype in Python, such as "torch.float32".
export function torchDType(dtype) {
    return entryOf(dtype)[1];
}

/**
 * The dtype that a variable of `dtype` is kept in by the module: its own where PyTorch has it,
 * and for a packed integer (the int4 codes of a quantized model) the narrowest native integer
 * that holds every value, int8 for int4. null where there is none (a packed float that PyTorch
 * does not have).
 */
export function storageDType(dtype) {
    const entry = entryOf(dtype);
    if (entry) {
        return entry[0];
    }
    const { kind, bits, signed, packed } = getDType(dtype);
    if (kind !== "int" || !packed) {
        return null;
    }
    return `${signed ? "" : "u"}int${bits <= 8 ? 8 : bits <= 16 ? 16 : 32}`;
}

// The dtype's code in a safetensors file, such as "F32".
export function fileDType(dtype) {
    return entryOf(dtype)[2];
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
