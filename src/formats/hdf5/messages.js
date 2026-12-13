// The HDF5 header messages an object is read by: dataspace (a shape, scalar or null), datatype
// (fixed-point, floating-point, strings, variable-length strings and sequences, enums, as
// { class, size, ... }), data layout (compact, contiguous, chunked by a version 1 B-tree; version
// 4's other chunk indexes refused), filter pipeline, attribute (versions 1 to 3), link (version 2
// groups), link info and symbol table. A shared message (stored once for several objects) is refused.

import { Cursor, damagedHdf5 } from "./bytes.js";

const CLASSES = ["fixed-point", "floating-point", "time", "string", "bitfield", "opaque", "compound", "reference", "enum", "variable-length", "array"];

/** The shape a dataspace message gives: an array of sizes, [] for a scalar, null for no data. */
export function dataspaceOf(bytes, sizes) {
    const cursor = new Cursor(bytes, sizes);
    const version = cursor.u8();
    const rank = cursor.u8();
    // The flags say whether maximum sizes follow the sizes, which are not read.
    cursor.u8();
    let type = rank === 0 ? 0 : 1;
    if (version === 1) {
        cursor.skip(5);
    } else if (version === 2) {
        type = cursor.u8();
    } else {
        throw damagedHdf5(`a dataspace message is of version ${version}`);
    }
    if (type === 2) {
        return null;
    }
    return Array.from({ "length": rank }, () => cursor.length());
}

/** A datatype message's datatype, from a cursor at its start (which it moves past it). */
export function datatypeAt(cursor) {
    const head = cursor.u8();
    const kind = CLASSES[head & 0x0f] ?? `class ${head & 0x0f}`;
    const version = head >> 4;
    const bits = cursor.u8() | (cursor.u8() << 8) | (cursor.u8() << 16);
    const size = cursor.u32();
    const type = { "class": kind, size, "bigEndian": (bits & 1) === 1 };
    if (kind === "fixed-point") {
        cursor.skip(4);
        return { ...type, "signed": (bits & 0x08) !== 0 };
    }
    if (kind === "floating-point") {
        cursor.skip(12);
        return type;
    }
    if (kind === "string") {
        return { ...type, "bigEndian": false, "padding": bits & 0x0f, "charset": (bits >> 4) & 0x0f };
    }
    if (kind === "variable-length") {
        return { ...type, "bigEndian": false, "string": (bits & 0x0f) === 1, "charset": (bits >> 8) & 0x0f, "base": datatypeAt(cursor) };
    }
    if (kind === "enum") {
        const count = bits & 0xffff;
        const base = datatypeAt(cursor);
        const names = [];
        for (let index = 0; index < count; index++) {
            const start = cursor.at;
            while (cursor.u8() !== 0) {
                // The name, to its terminating zero.
            }
            names.push(new TextDecoder().decode(cursor.bytes.subarray(start, cursor.at - 1)));
            if (version < 3) {
                cursor.align(8, start);
            }
        }
        const values = names.map(() => new Cursor(cursor.take(base.size), cursor.sizes).uint(base.size));
        return { ...type, "bigEndian": base.bigEndian, base, "members": Object.fromEntries(names.map((name, index) => [name, values[index]])) };
    }
    // Others are described, and refused where their values are read.
    cursor.skip(cursor.left);
    return type;
}

/**
 * A data layout message: { kind: "compact", data } | { kind: "contiguous", address, size } |
 * { kind: "chunked", address, chunk (sizes per axis, the element's size last) }.
 */
export function layoutOf(bytes, sizes) {
    const cursor = new Cursor(bytes, sizes);
    const version = cursor.u8();
    if (version === 1 || version === 2) {
        const rank = cursor.u8();
        const kind = cursor.u8();
        cursor.skip(5);
        const address = kind === 0 ? null : cursor.address();
        const dims = Array.from({ "length": rank }, () => cursor.u32());
        if (kind === 0) {
            return { "kind": "compact", "data": cursor.take(cursor.u32()) };
        }
        return kind === 1 ? { "kind": "contiguous", address, "size": null } : { "kind": "chunked", address, "chunk": [...dims, cursor.u32()] };
    }
    const kind = cursor.u8();
    if (kind === 0) {
        return { "kind": "compact", "data": cursor.take(cursor.u16()) };
    }
    if (kind === 1) {
        return { "kind": "contiguous", "address": cursor.address(), "size": cursor.length() };
    }
    if (kind === 2 && version === 3) {
        const rank = cursor.u8();
        const address = cursor.address();
        return { "kind": "chunked", address, "chunk": Array.from({ "length": rank }, () => cursor.u32()) };
    }
    throw damagedHdf5(kind === 2 ? "a dataset is chunked with an index of version 4 (libver \"latest\"), which is not read; save it without chunks, or with libver \"earliest\"" : `a dataset's layout is of kind ${kind}`, kind === 2 ? TypeError : RangeError);
}

/** A filter pipeline message: [{ id, values }] in the order they were applied. */
export function filtersOf(bytes, sizes) {
    const cursor = new Cursor(bytes, sizes);
    const version = cursor.u8();
    const count = cursor.u8();
    if (version === 1) {
        cursor.skip(6);
    }
    return Array.from({ "length": count }, () => {
        const id = cursor.u16();
        const nameLength = version === 1 || id >= 256 ? cursor.u16() : 0;
        cursor.u16();
        const valueCount = cursor.u16();
        cursor.skip(version === 1 ? Math.ceil(nameLength / 8) * 8 : nameLength);
        const values = Array.from({ "length": valueCount }, () => cursor.u32());
        if (version === 1 && valueCount % 2 === 1) {
            cursor.skip(4);
        }
        return { id, values };
    });
}

/** An attribute message: { name, datatype, shape, data } (its values' bytes, read by values.js). */
export function attributeOf(bytes, sizes) {
    const cursor = new Cursor(bytes, sizes);
    const version = cursor.u8();
    cursor.skip(1);
    const [nameSize, typeSize, spaceSize] = [cursor.u16(), cursor.u16(), cursor.u16()];
    if (version === 3) {
        cursor.skip(1);
    }
    const padded = (size) => (version === 1 ? Math.ceil(size / 8) * 8 : size);
    const name = new TextDecoder().decode(cursor.take(padded(nameSize)).subarray(0, Math.max(nameSize - 1, 0)));
    const datatype = datatypeAt(new Cursor(cursor.take(padded(typeSize)), sizes));
    const shape = dataspaceOf(cursor.take(padded(spaceSize)), sizes);
    return { name, datatype, shape, "data": cursor.take(cursor.left) };
}

/** A link message: { name, address } of a hard link, { name, soft } of another. */
export function linkOf(bytes, sizes) {
    const cursor = new Cursor(bytes, sizes);
    cursor.u8();
    const flags = cursor.u8();
    const type = (flags & 0x08) ? cursor.u8() : 0;
    if (flags & 0x04) {
        cursor.skip(8);
    }
    if (flags & 0x10) {
        cursor.skip(1);
    }
    const length = cursor.uint(1 << (flags & 0x03));
    const name = new TextDecoder().decode(cursor.take(length));
    return type === 0 ? { name, "address": cursor.address() } : { name, "soft": true };
}

/** A link info message's fractal heap address (of a group's links stored densely), or null. */
export function denseLinksOf(bytes, sizes) {
    const cursor = new Cursor(bytes, sizes);
    cursor.u8();
    if (cursor.u8() & 0x01) {
        cursor.skip(8);
    }
    return cursor.address();
}

/** A symbol table message: { tree, heap } addresses. */
export function symbolTableOf(bytes, sizes) {
    const cursor = new Cursor(bytes, sizes);
    return { "tree": cursor.address(), "heap": cursor.address() };
}
