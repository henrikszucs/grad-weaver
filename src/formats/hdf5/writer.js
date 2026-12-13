// Writing HDF5 as h5py writes it by default, which h5py and Keras read: superblock 0 (8-byte
// addresses and lengths), version 1 object headers, groups of symbol tables (a version 1 B-tree,
// of as many levels as the members need, over symbol table nodes of 8 entries, the names in a
// local heap, sorted as HDF5 compares them), contiguous datasets of integers and floats (little
// endian) and fixed-length UTF-8 string attributes. The file is laid out children first, its
// superblock at the start; writeHdf5() gives it whole.

const O = 8;
const LEAF_K = 4;
const INTERNAL_K = 16;
const UNDEFINED = 0xffffffffffffffffn;
const encoder = new TextEncoder();

// Datatype messages (version 1) of the dtypes written, by dtype.
const FLOATS = { "float16": [2, 15, 10, 5, 10, 15], "float32": [4, 31, 23, 8, 23, 127], "float64": [8, 63, 52, 11, 52, 1023] };
const INTEGERS = { "int8": [1, true], "uint8": [1, false], "int16": [2, true], "uint16": [2, false], "int32": [4, true], "uint32": [4, false], "int64": [8, true], "uint64": [8, false] };

// A little-endian buffer being filled.
class Bytes {
    constructor(size) {
        this.bytes = new Uint8Array(size);
        this.view = new DataView(this.bytes.buffer);
        this.at = 0;
    }

    u8(value) {
        this.view.setUint8(this.at++, value);
        return this;
    }

    u16(value) {
        this.view.setUint16(this.at, value, true);
        this.at += 2;
        return this;
    }

    u32(value) {
        this.view.setUint32(this.at, value, true);
        this.at += 4;
        return this;
    }

    u64(value) {
        this.view.setBigUint64(this.at, value === null ? UNDEFINED : BigInt(value), true);
        this.at += 8;
        return this;
    }

    put(bytes) {
        this.bytes.set(bytes, this.at);
        this.at += bytes.length;
        return this;
    }
}

const padded = (size) => Math.ceil(size / 8) * 8;

/** The datatype message of `dtype` ("string" with `length`: fixed-length UTF-8). */
function datatype(dtype, length = 0) {
    if (dtype === "string") {
        // Null-padded (1), UTF-8 (1 << 4).
        return new Bytes(8).u8(0x13).u8(0x11).u8(0).u8(0).u32(length).bytes;
    }
    if (FLOATS[dtype]) {
        const [size, sign, exponentAt, exponentSize, mantissaSize, bias] = FLOATS[dtype];
        return new Bytes(20).u8(0x11).u8(0x20).u8(sign).u8(0).u32(size).u16(0).u16(size * 8).u8(exponentAt).u8(exponentSize).u8(0).u8(mantissaSize).u32(bias).bytes;
    }
    const [size, signed] = INTEGERS[dtype] ?? [];
    if (size === undefined) {
        throw new TypeError(`An HDF5 file is written with integers and floats, and not ${dtype}.`);
    }
    return new Bytes(12).u8(0x10).u8(signed ? 0x08 : 0).u8(0).u8(0).u32(size).u16(0).u16(size * 8).bytes;
}

/** A dataspace message (version 1) of `shape` ([] a scalar). */
const dataspace = (shape) => {
    const bytes = new Bytes(8 + 8 * shape.length).u8(1).u8(shape.length).u8(0).u8(0).u32(0);
    shape.forEach((size) => bytes.u64(size));
    return bytes.bytes;
};

/** An attribute message (version 1) of a string or a number array. */
function attribute(name, value) {
    const nameBytes = encoder.encode(`${name}\0`);
    const text = typeof value === "string";
    const data = text ? encoder.encode(value) : new Uint8Array(Float64Array.from([value].flat()).buffer);
    const type = text ? datatype("string", Math.max(data.length, 1)) : datatype("float64");
    const space = dataspace(text || !Array.isArray(value) ? [] : [value.length]);
    const bytes = new Bytes(8 + padded(nameBytes.length) + padded(type.length) + padded(space.length) + Math.max(data.length, 1));
    bytes.u8(1).u8(0).u16(nameBytes.length).u16(type.length).u16(space.length);
    bytes.put(nameBytes).at = 8 + padded(nameBytes.length);
    bytes.put(type).at = 8 + padded(nameBytes.length) + padded(type.length);
    bytes.put(space).at = 8 + padded(nameBytes.length) + padded(type.length) + padded(space.length);
    return bytes.put(data).bytes;
}

// An object header (version 1) of messages [type, bytes].
function header(messages) {
    const size = messages.reduce((sum, [, data]) => sum + 8 + padded(data.length), 0);
    const bytes = new Bytes(16 + size).u8(1).u8(0).u16(messages.length).u32(1).u32(size).u32(0);
    for (const [type, data] of messages) {
        bytes.u16(type).u16(padded(data.length)).u8(0).u8(0).u8(0).u8(0).put(data);
        bytes.at = padded(bytes.at);
    }
    return bytes.bytes;
}

// HDF5 compares names as C strings, byte by byte.
const compare = (a, b) => {
    const [x, y] = [encoder.encode(a), encoder.encode(b)];
    for (let index = 0; index < Math.min(x.length, y.length); index++) {
        if (x[index] !== y[index]) {
            return x[index] - y[index];
        }
    }
    return x.length - y.length;
};

/**
 * The bytes of an HDF5 file of `root`: a group { attributes?, children: { name: group or dataset } },
 * a dataset { dtype, shape, values (the typed array of its dtype), attributes? }. Attributes are
 * strings or numbers (or lists of numbers, written as float64).
 */
export function writeHdf5(root) {
    const parts = [];
    let end = 96;
    const allocate = (bytes) => {
        parts.push({ "at": end, bytes });
        end += padded(bytes.length);
        return end - padded(bytes.length);
    };
    const attributesOf = (node) => Object.entries(node.attributes ?? {}).map(([name, value]) => [0x0c, attribute(name, value)]);
    const dataset = (node) => {
        const data = new Uint8Array(node.values.buffer, node.values.byteOffset, node.values.byteLength);
        const address = data.length === 0 ? null : allocate(data.slice());
        const layout = new Bytes(18).u8(3).u8(1).u64(address).u64(data.length).bytes;
        return allocate(header([[0x01, dataspace(node.shape)], [0x03, datatype(node.dtype)], [0x08, layout], ...attributesOf(node)]));
    };
    const group = (node) => {
        const names = Object.keys(node.children ?? {}).sort(compare);
        const addresses = names.map((name) => (node.children[name].children !== undefined ? group(node.children[name]).header : dataset(node.children[name])));
        // The local heap: "" at 0, then each name, each padded to 8.
        const offsets = [];
        let heapSize = 8;
        for (const name of names) {
            offsets.push(heapSize);
            heapSize += padded(encoder.encode(name).length + 1);
        }
        const heapData = new Uint8Array(heapSize);
        names.forEach((name, index) => heapData.set(encoder.encode(name), offsets[index]));
        const heap = allocate(new Bytes(32).put(encoder.encode("HEAP")).u32(0).u64(heapSize).u64(1).u64(allocate(heapData)).bytes);
        // Symbol table nodes of 2 LEAF_K entries, then B-tree nodes of 2 INTERNAL_K children, level by level.
        let level = [];
        for (let start = 0; start < names.length; start += 2 * LEAF_K) {
            const chunk = names.slice(start, start + 2 * LEAF_K);
            const node = new Bytes(8 + 2 * LEAF_K * 40).put(encoder.encode("SNOD")).u8(1).u8(0).u16(chunk.length);
            chunk.forEach((name, index) => node.u64(offsets[start + index]).u64(addresses[start + index]).u32(0).u32(0).put(new Uint8Array(16)));
            level.push({ "address": allocate(node.bytes), "last": offsets[start + chunk.length - 1] });
        }
        // An empty group: a B-tree of no entries.
        for (let depth = 0; level.length !== 1 || depth === 0; depth++) {
            const next = [];
            for (let start = 0; start < Math.max(level.length, 1); start += 2 * INTERNAL_K) {
                const children = level.slice(start, start + 2 * INTERNAL_K);
                const node = new Bytes(24 + (2 * INTERNAL_K + 1) * 8 + 2 * INTERNAL_K * O).put(encoder.encode("TREE")).u8(0).u8(depth).u16(children.length).u64(null).u64(null);
                node.u64(0);
                children.forEach((child) => node.u64(child.address).u64(child.last));
                next.push({ "address": allocate(node.bytes), "last": children.at(-1)?.last ?? 0 });
            }
            level = next;
        }
        const table = new Bytes(16).u64(level[0].address).u64(heap).bytes;
        return { "header": allocate(header([[0x11, table], ...attributesOf(node)])), "tree": level[0].address, heap };
    };
    const top = group(root);
    const file = new Uint8Array(end);
    for (const { at, bytes } of parts) {
        file.set(bytes, at);
    }
    const superblock = new Bytes(96).put(Uint8Array.of(0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a));
    superblock.u8(0).u8(0).u8(0).u8(0).u8(0).u8(8).u8(8).u8(0).u16(LEAF_K).u16(INTERNAL_K).u32(0);
    superblock.u64(0).u64(null).u64(end).u64(null);
    superblock.u64(0).u64(top.header).u32(1).u32(0).u64(top.tree).u64(top.heap);
    file.set(superblock.bytes, 0);
    return file;
}
