// How a serialized graph (serialize.js) stores what JSON cannot hold exactly: raw bytes as
// base64 text, which keeps NaN and -0; the values of a constant as its dtype stores them; and
// BATCH as "batch".

import { getDType } from "../dtype/index.js";
import { BATCH } from "./batch.js";
import { sizeOf } from "./shape.js";

// Raw bytes <-> text, for constants and codebook levels. Exact for every value, including NaN
// and -0, which JSON numbers cannot hold.
export function bytesToText(bytes) {
    let binary = "";
    for (let i = 0; i < bytes.length; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
}

export function textToBytes(text) {
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
}

export function arrayBytes(array) {
    return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

// The values of a constant are stored as the dtype stores them: the bytes of its typed array
// for a native dtype, the packed codes for a packed one. Not as the array a packed dtype
// calculates in, which is internal and may change.
export function encodeAttribute(value, attrs) {
    if (ArrayBuffer.isView(value)) {
        const { packed } = getDType(attrs.dtype);
        return { "bytes": bytesToText(packed ? packed.encode(value) : arrayBytes(value)) };
    }
    if (Array.isArray(value)) {
        return value.map((item) => (item === BATCH ? "batch" : item));
    }
    return value;
}

export function decodeAttribute(value, spec, attrs) {
    if (spec.type === "values") {
        if (typeof value?.bytes !== "string") {
            throw new TypeError("The values of a constant must be stored as { bytes }.");
        }
        const dtype = getDType(attrs.dtype);
        const bytes = textToBytes(value.bytes);
        if (dtype.packed) {
            // Packed codes do not say how many there are; the shape does.
            const { shape } = attrs;
            if (!Array.isArray(shape) || !shape.every((dimension) => Number.isInteger(dimension) && dimension >= 0)) {
                throw new TypeError(`A constant of dtype ${dtype.name} needs a shape to read its values.`);
            }
            return dtype.packed.decode(bytes, sizeOf(shape));
        }
        const { array } = dtype;
        if (bytes.length % array.BYTES_PER_ELEMENT !== 0) {
            throw new RangeError(`A constant of dtype ${dtype.name} has ${bytes.length} bytes, which is not a whole number of elements.`);
        }
        return new array(bytes.buffer, 0, bytes.length / array.BYTES_PER_ELEMENT);
    }
    if (Array.isArray(value)) {
        return value.map((item) => (item === "batch" ? BATCH : item));
    }
    return value;
}
