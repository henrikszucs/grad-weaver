// The dtypes that a model exported to PyTorch can have: each GradWeaver dtype that PyTorch has
// too, with its name in Python. Their codes in model.safetensors, and their bytes, are in
// ../safetensors/dtypes.js.

import { getDType, sameDType } from "../../core/dtype/index.js";

const TABLE = [
    ["bool", "torch.bool"],
    ["int8", "torch.int8"],
    ["int16", "torch.int16"],
    ["int32", "torch.int32"],
    ["uint8", "torch.uint8"],
    ["uint16", "torch.uint16"],
    ["uint32", "torch.uint32"],
    ["float16", "torch.float16"],
    ["float32", "torch.float32"],
    ["float64", "torch.float64"],
    ["bfloat16", "torch.bfloat16"],
    ["fp8_e4m3", "torch.float8_e4m3fn"],
    ["fp8_e5m2", "torch.float8_e5m2"]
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
