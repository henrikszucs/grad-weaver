// Values: casting them to a dtype, and checking the data that tensors and constants are made
// from.

import { getDType } from "./registry.js";

/** The smallest and largest value of an integer dtype (a name or a dtype): { smallest, largest }. */
export function integerRange(dtype) {
    const { bits, signed } = getDType(dtype);
    return signed ? { "smallest": -(2 ** (bits - 1)), "largest": 2 ** (bits - 1) - 1 } : { "smallest": 0, "largest": 2 ** bits - 1 };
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
