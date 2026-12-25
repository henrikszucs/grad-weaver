// The values of an HDF5 dataset or attribute, from its bytes and datatype: integers of 1 to 4
// bytes in their typed arrays and of 8 in BigInt64Array or BigUint64Array, floats of 2 bytes
// (decoded to a Float32Array), 4 and 8, either byte order; h5py's booleans (an enum FALSE, TRUE of
// int8) as a Uint8Array of 0 and 1, other enums as their base's values; fixed-length strings and
// variable-length ones (in a global heap, "GCOL") as arrays of strings. A dataset's bytes are read
// where its layout says: compact, contiguous (never written: zeros), or chunked through a version
// 1 B-tree, each chunk through its filters (deflate, shuffle, fletcher32's checksum dropped).

import { half } from "../half.js";
import { inflate } from "../zip/inflate.js";
import { Cursor, damagedHdf5 } from "./bytes.js";

// The most a deflated byte unpacks to (1,032), which bounds what a file can hold in chunks.
const MOST_PACKED = 1032;

const ARRAYS = { "1": [Int8Array, Uint8Array], "2": [Int16Array, Uint16Array], "4": [Int32Array, Uint32Array], "8": [BigInt64Array, BigUint64Array] };

// The string of fixed-length bytes: to the first zero (or without trailing spaces, padding 2).
function fixedString(bytes, padding) {
    const end = bytes.indexOf(0);
    const text = new TextDecoder().decode(end < 0 ? bytes : bytes.subarray(0, end));
    return padding === 2 ? text.replace(/ +$/, "") : text;
}

// A global heap object's bytes: of the collection at `address`, its object `index`.
async function heapObject(file, address, index, collections) {
    if (!collections.has(address)) {
        const head = new Cursor(await file.read(address, 8 + file.sizes.length, "a global heap"), file.sizes);
        head.signature("GCOL", "a global heap");
        head.skip(4);
        collections.set(address, file.read(address, head.length(), "a global heap"));
    }
    const cursor = new Cursor(await collections.get(address), file.sizes, 8 + file.sizes.length);
    while (cursor.left >= 8 + file.sizes.length) {
        const at = cursor.u16();
        cursor.skip(6);
        const size = cursor.length();
        if (at === 0) {
            break;
        }
        const data = cursor.take(Math.min(size, cursor.left));
        if (at === index) {
            return data;
        }
        cursor.align(8);
    }
    throw damagedHdf5(`a global heap has no object ${index}`);
}

/**
 * The values of `count` elements of `datatype` in `bytes`: { dtype, values }, dtype one of
 * "int8" to "uint64", "float16" (its values a Float32Array), "float32", "float64", "bool",
 * "string". `file` reads the global heap of variable-length strings.
 */
export async function valuesOf(file, datatype, bytes, count) {
    const { "class": kind, size, bigEndian } = datatype;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    // A size of 0 would make any number of values from no bytes.
    if (!(size > 0) || bytes.length < count * size) {
        throw damagedHdf5(`${count} values of ${size} bytes each have ${bytes.length} bytes`, RangeError);
    }
    if (kind === "fixed-point" && ARRAYS[size]) {
        const Type = ARRAYS[size][datatype.signed ? 0 : 1];
        const values = new Type(count);
        // getInt8, getUint16, ..., getBigInt64: DataView's reader of the type.
        const getter = `get${Type.name.replace("Array", "")}`;
        for (let index = 0; index < count; index++) {
            values[index] = size === 1 ? view[getter](index) : view[getter](index * size, !bigEndian);
        }
        return { "dtype": `${datatype.signed ? "int" : "uint"}${size * 8}`, values };
    }
    if (kind === "floating-point" && [2, 4, 8].includes(size)) {
        const values = new (size === 8 ? Float64Array : Float32Array)(count);
        for (let index = 0; index < count; index++) {
            values[index] = size === 2 ? half(view.getUint16(index * 2, !bigEndian)) : size === 4 ? view.getFloat32(index * 4, !bigEndian) : view.getFloat64(index * 8, !bigEndian);
        }
        return { "dtype": `float${size * 8}`, values };
    }
    if (kind === "enum") {
        const { members, base } = datatype;
        const decoded = await valuesOf(file, base, bytes, count);
        const names = Object.keys(members);
        const isBool = names.length === 2 && members.FALSE === 0 && members.TRUE === 1;
        return isBool ? { "dtype": "bool", "values": Uint8Array.from(decoded.values, Number) } : decoded;
    }
    if (kind === "string") {
        return { "dtype": "string", "values": Array.from({ "length": count }, (_, index) => fixedString(bytes.subarray(index * size, (index + 1) * size), datatype.padding)) };
    }
    if (kind === "variable-length" && datatype.string) {
        const collections = new Map();
        const cursor = new Cursor(bytes, file.sizes);
        const values = [];
        for (let index = 0; index < count; index++) {
            const length = cursor.u32();
            const address = cursor.address();
            const object = cursor.u32();
            values.push(address === null || length === 0 ? "" : new TextDecoder().decode((await heapObject(file, address, object, collections)).subarray(0, length)));
        }
        return { "dtype": "string", values };
    }
    throw damagedHdf5(`it holds values of the ${kind === "variable-length" ? "variable-length sequence" : kind} datatype${kind === "fixed-point" || kind === "floating-point" ? ` of ${size} bytes` : ""}, which is not read`, TypeError);
}

// A chunk's bytes through its filters, in reverse order (but those its mask skips).
async function unfiltered(bytes, filters, mask, length, elementSize) {
    let data = bytes;
    for (let index = filters.length - 1; index >= 0; index--) {
        if (mask & (1 << index)) {
            continue;
        }
        const { id } = filters[index];
        if (id === 1) {
            data = await inflate(data.subarray(2, data.length - 4), length, "a dataset's chunk", "HDF5 file");
        } else if (id === 2) {
            const count = data.length / elementSize;
            const out = new Uint8Array(data.length);
            for (let byte = 0; byte < elementSize; byte++) {
                for (let element = 0; element < count; element++) {
                    out[element * elementSize + byte] = data[byte * count + element];
                }
            }
            data = out;
        } else if (id === 3) {
            data = data.subarray(0, data.length - 4);
        } else {
            throw damagedHdf5(`a dataset is compressed with filter ${id} (deflate, shuffle and fletcher32 are read)`, TypeError);
        }
    }
    return data;
}

// Copies a chunk's `data` into the dataset's `result`: each of its rows along the last axis that
// lies in the dataset, clipped to it (a chunk may reach past the dataset's edge, and be larger
// than the dataset).
function copyChunk(data, { chunk, origin, shape, strides, size }, result) {
    const inside = chunk.map((length, axis) => Math.min(length, shape[axis] - origin[axis]));
    if (inside.some((length) => !(length > 0))) {
        return;
    }
    const chunkStrides = chunk.map((_, axis) => chunk.slice(axis + 1).reduce((product, length) => product * length, 1));
    const index = new Array(Math.max(chunk.length - 1, 0)).fill(0);
    const width = (inside.at(-1) ?? 1) * size;
    for (let more = true; more;) {
        const from = index.reduce((sum, each, axis) => sum + each * chunkStrides[axis], 0) * size;
        const target = (index.reduce((sum, each, axis) => sum + (origin[axis] + each) * strides[axis], 0) + (origin.at(-1) ?? 0)) * size;
        result.set(data.subarray(from, from + width), target);
        more = false;
        for (let axis = index.length - 1; axis >= 0 && !more; axis--) {
            index[axis] = (index[axis] + 1) % inside[axis];
            more = index[axis] !== 0;
        }
    }
}

/**
 * The bytes of a dataset of `shape` and element `size`, by its `layout` and `filters`
 * (messages.js): row-major, `count` elements.
 */
export async function datasetBytes(file, layout, filters, shape, size) {
    const count = shape.reduce((product, length) => product * length, 1);
    if (layout.kind === "compact") {
        return layout.data;
    }
    if (layout.kind === "contiguous" && layout.address !== null) {
        return file.values(layout.address, count * size, "a dataset's values");
    }
    // Values the file does not hold as they are (never written, or in chunks): no more of them
    // than deflate could have packed into the file.
    if (count * size > file.size * MOST_PACKED) {
        throw damagedHdf5(`a dataset of ${count * size} bytes is more than a file of ${file.size} bytes holds`, RangeError);
    }
    const result = new Uint8Array(count * size);
    if (layout.kind === "contiguous") {
        return result;
    }
    const chunk = layout.chunk.slice(0, shape.length);
    const chunkLength = chunk.reduce((product, length) => product * length, 1) * size;
    const strides = shape.map((_, axis) => shape.slice(axis + 1).reduce((product, length) => product * length, 1));
    const seen = new Set();
    let storedInAll = 0;
    const visit = async (address, depth) => {
        const { sizes } = file;
        if (seen.has(address)) {
            throw damagedHdf5("a chunk's B-tree holds a node twice");
        }
        seen.add(address);
        const keySize = 8 + 8 * (shape.length + 1);
        const head = new Cursor(await file.read(address, 8 + 2 * sizes.offset, "a chunk's B-tree node"), sizes);
        head.signature("TREE", "a chunk's B-tree node");
        const [, level, used] = [head.u8(), head.u8(), head.u16()];
        const body = new Cursor(await file.read(address + 8 + 2 * sizes.offset, used * (keySize + sizes.offset) + keySize, "a chunk's B-tree node"), sizes);
        for (let entry = 0; entry < used; entry++) {
            const [stored, mask] = [body.u32(), body.u32()];
            const origin = Array.from({ "length": shape.length + 1 }, () => body.uint(8)).slice(0, shape.length);
            const child = body.address();
            if (level > 0 && depth < 64) {
                await visit(child, depth + 1);
                continue;
            }
            // The chunks together are no more than the file, and none unpacks to more than
            // deflate packs.
            storedInAll += stored;
            if (storedInAll > file.size || chunkLength > stored * MOST_PACKED) {
                throw damagedHdf5(`a dataset's chunks of ${chunkLength} bytes are more than the file holds`, RangeError);
            }
            const data = await unfiltered(await file.values(child, stored, "a dataset's chunk"), filters, mask, chunkLength, size);
            if (data.length < chunkLength) {
                throw damagedHdf5(`a dataset's chunk of ${chunkLength} bytes holds ${data.length}`, RangeError);
            }
            copyChunk(data, { chunk, origin, shape, strides, size }, result);
        }
    };
    if (layout.address !== null) {
        await visit(layout.address, 0);
    }
    return result;
}
