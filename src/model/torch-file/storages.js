// The storages of PyTorch's files, as both formats read them (index.js: torch.save's zip;
// legacy.js: the format before PyTorch 1.6): the tensors chosen grouped by storage, so that one
// storage is held at a time, and each storage's bytes made into its tensors: decoded once per dtype
// (big-endian bytes swapped first), each tensor's view gathered by its offset and strides, all of
// it checked against what the records say.

import { BUFFER_LIMIT } from "../../formats/limits.js";
import { readDType, valuesOf, widthOf } from "../safetensors/dtypes.js";

/** The error of a PyTorch file whose contents are not what they should be. */
export const damaged = (what, Type = TypeError) => new Type(`The PyTorch file is damaged: ${what}.`);

/** Refuses, before anything is read, the chosen tensors ([[name, tensor]]) of a dtype GradWeaver lacks. */
export function refuseUnread(chosen) {
    for (const [name, tensor] of chosen) {
        if (tensor.code === null || readDType(tensor.code) === null) {
            throw new TypeError(`Tensor "${name}" of the PyTorch file is of ${tensor.type}, which GradWeaver does not have.`);
        }
    }
}

/** The chosen tensors ([[name, tensor]]) by storage key: Map key -> [[name, tensor]]. */
export function byStorage(chosen) {
    const groups = new Map();
    for (const [name, tensor] of chosen) {
        groups.set(tensor.storage.key, [...groups.get(tensor.storage.key) ?? [], [name, tensor]]);
    }
    return groups;
}

// The bytes of `bytes` with each element of `width` bytes reversed: a big-endian file's.
function swapped(bytes, width) {
    const result = new Uint8Array(bytes.length);
    for (let at = 0; at < bytes.length; at += width) {
        for (let index = 0; index < width; index++) {
            result[at + index] = bytes[at + width - 1 - index];
        }
    }
    return result;
}

// The elements of a view of `values` (a storage's, decoded): from `offset`, `shape` by `stride`, in
// row-major order, in an array of their own.
function gather(values, offset, shape, stride) {
    const count = shape.reduce((a, b) => a * b, 1);
    const contiguous = shape.every((_, axis) => shape[axis] === 1 || stride[axis] === shape.slice(axis + 1).reduce((a, b) => a * b, 1));
    if (contiguous || count === 0) {
        return values.slice(offset, offset + count);
    }
    const result = new values.constructor(count);
    const index = new Array(shape.length).fill(0);
    for (let element = 0; element < count; element++) {
        result[element] = values[offset + index.reduce((sum, at, axis) => sum + at * stride[axis], 0)];
        for (let axis = shape.length - 1; axis >= 0 && ++index[axis] === shape[axis]; axis--) {
            index[axis] = 0;
        }
    }
    return result;
}

/**
 * Makes a storage's bytes into the tensors on it (`list`, [[name, tensor]]) and awaits take(name,
 * { dtype, shape, values }) for each. `byteOrder` "little" or "big".
 */
export async function takeFromStorage(bytes, list, { storageKey, byteOrder, take }) {
    const decoded = new Map();
    for (const [name, { storage, code, offset, shape, stride }] of list) {
        const width = widthOf(code);
        const elements = bytes.length / width;
        if (bytes.length !== (storage.untyped ? storage.size : storage.size * width) || !Number.isInteger(elements)) {
            throw damaged(`storage "${storageKey}" does not have the bytes its record says`, RangeError);
        }
        const last = offset + shape.reduce((sum, size, axis) => sum + (size - 1) * stride[axis], 0);
        if (shape.every((size) => size > 0) && last >= elements) {
            throw damaged(`tensor "${name}" reaches past its storage`, RangeError);
        }
        // A view may repeat its storage's elements (a stride of 0), but a file's tensors are no
        // larger than what a reader may hold of it at once.
        const count = shape.reduce((product, size) => product * size, 1);
        if (count * width > Math.max(bytes.length, BUFFER_LIMIT)) {
            throw damaged(`tensor "${name}" of ${count} elements is a view of a storage of ${elements}`, RangeError);
        }
        if (!decoded.has(code)) {
            decoded.set(code, valuesOf(byteOrder === "big" && width > 1 ? swapped(bytes, width) : bytes, code, elements));
        }
        const values = decoded.get(code);
        if (values === undefined) {
            throw new RangeError(`Tensor "${name}" of the PyTorch file has ${code === "I64" ? "int64" : "uint64"} values beyond ${readDType(code)}, which GradWeaver reads it as.`);
        }
        await take(name, { "dtype": readDType(code), "shape": [...shape], "values": gather(values, offset, shape, stride) });
    }
}
