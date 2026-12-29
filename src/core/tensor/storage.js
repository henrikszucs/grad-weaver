// How a tensor keeps its values in host memory: a native dtype in its typed array, a packed dtype
// (FP4, FP8, int4, ...) as tightly packed bytes, so that a float4 tensor really takes half a
// byte per element.

import { castValues, getDType, inferDType, isTypedArray, requireNumbers, valuesFrom } from "../dtype/index.js";
import { formatShape } from "../graph/shape.js";

// The storage of `size` values given to the constructor (a typed array or an array of numbers),
// and their dtype: { storage, dtype }. A typed array that already has the dtype's type is used
// as it is, without a copy; booleans are always converted, so that they are stored as 0 or 1.
export function storageFromValues(data, size, shape, options) {
    if (!Array.isArray(data) && !isTypedArray(data)) {
        throw new TypeError("Tensor data must be a typed array or an array of numbers.");
    }
    if (data instanceof BigInt64Array || data instanceof BigUint64Array) {
        throw new TypeError("64-bit integer arrays are not supported; convert the values to another typed array first.");
    }
    let dtype;
    if (options.dtype !== undefined) {
        dtype = getDType(options.dtype);
    } else if (Array.isArray(data)) {
        dtype = getDType("float32");
    } else {
        dtype = inferDType(data);
        if (!dtype) {
            throw new TypeError(`Cannot tell the dtype of a ${Object.prototype.toString.call(data).slice(8, -1)}; pass the "dtype" option.`);
        }
    }
    // Before the count: nested arrays, the usual mistake, have the wrong count too.
    requireNumbers(data, "Tensor data");
    if (size !== data.length) {
        throw new RangeError(`Shape ${formatShape(shape)} needs ${size} values, but got ${data.length}.`);
    }
    if (dtype.packed) {
        return { "storage": dtype.packed.encode(data), dtype };
    }
    return { "storage": data.constructor === dtype.array && dtype.kind !== "bool" ? data : valuesFrom(data, dtype.name), dtype };
}

// The storage of a tensor from its stored bytes (as bytes() gives them), copied; with `copied`
// false, a packed dtype's bytes as they are (fromCodes() of index.js).
export function storageFromBytes(bytes, dtype, size, copied = true) {
    if (!(bytes instanceof Uint8Array)) {
        throw new TypeError("Tensor bytes must be a Uint8Array.");
    }
    const expected = dtype.packed ? dtype.packed.byteLength(size) : size * dtype.array.BYTES_PER_ELEMENT;
    if (bytes.length !== expected) {
        throw new RangeError(`${size} elements of ${dtype.name} need ${expected} bytes, but got ${bytes.length}.`);
    }
    if (!copied && dtype.packed) {
        return bytes;
    }
    // Copied: the tensor must not change with the caller's buffer, and typed arrays need
    // alignment. Uint8Array's own slice() is called, because a Node Buffer overrides slice()
    // to return a view of its (shared) memory.
    const copy = Uint8Array.prototype.slice.call(bytes);
    if (dtype.kind === "bool") {
        // A boolean is stored as 0 or 1, whatever the bytes say.
        return castValues(copy, dtype.name);
    }
    return dtype.packed ? copy : new dtype.array(copy.buffer);
}

// The values of a storage as numbers that kernels calculate with: the storage itself for a
// native dtype, decoded for a packed one.
export function valuesOf(storage, dtype, size) {
    return dtype.packed ? dtype.packed.decode(storage, size) : storage;
}

// The stored bytes of values (a typed array of the dtype's numbers), as bytes() gives them: a
// copy.
export function bytesOf(values, dtype) {
    const stored = dtype.packed ? dtype.packed.encode(values) : values;
    return new Uint8Array(stored.buffer, stored.byteOffset, stored.byteLength).slice();
}
