// An HDF5 file opened: its superblock found (at 0, or at 512, 1024, 2048, ... where a user block
// comes first), versions 0 and 1 (what h5py writes by default) and 2 and 3 (libver "latest"), the
// sizes of its addresses and lengths, and the root group's object header; reads of the file's
// parts at addresses (relative to its base address), each checked against its end, the structure
// read in all held to STRUCTURE_LIMIT.

import { byteReader } from "../byte-reader.js";
import { isBlob, partReader } from "../part-reader.js";
import { BUFFER_LIMIT, STRUCTURE_LIMIT } from "../limits.js";
import { Cursor, damagedHdf5 } from "./bytes.js";

const SIGNATURE = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];

// Where the superblock is: 0, or a power of two from 512 on.
async function superblockAt(parts) {
    for (let at = 0; at + 8 <= parts.size; at = at === 0 ? 512 : at * 2) {
        const bytes = await parts.read(at, 8, "a superblock's signature");
        if (SIGNATURE.every((byte, index) => bytes[index] === byte)) {
            return at;
        }
    }
    throw damagedHdf5("it has no superblock: it is not an HDF5 file");
}

/**
 * Opens an HDF5 file (a Uint8Array or a Blob, read where its parts are; a stream is read whole
 * first): { size, base, sizes, root (the root group's object header address), read(address,
 * length, what), values(address, length, what): the same for a dataset's values }.
 */
export async function openFile(source, kind = "HDF5 file") {
    const parts = source instanceof Uint8Array || isBlob(source) ? partReader(source, kind) : partReader(await byteReader(source, kind).rest(BUFFER_LIMIT, "where its structures point"), kind);
    const start = await superblockAt(parts);
    const head = await parts.read(start, Math.min(parts.size - start, 120), "the superblock");
    const version = head[8];
    let read = 0;
    const file = {
        "size": parts.size,
        "base": start,
        "sizes": null,
        "root": null,
        async read(address, length, what) {
            read += length;
            if (read > STRUCTURE_LIMIT * 20) {
                throw damagedHdf5(`its structures take more than ${STRUCTURE_LIMIT * 20} bytes to read`, RangeError);
            }
            return parts.read(file.base + address, length, what);
        },
        // A dataset's values, which the limit on structures does not count: the file's size
        // bounds them.
        "values": (address, length, what) => parts.read(file.base + address, length, what)
    };
    if (version === 0 || version === 1) {
        const sizes = { "offset": head[13], "length": head[14] };
        const cursor = new Cursor(head, sizes, 24 + (version === 1 ? 4 : 0));
        file.sizes = sizes;
        const base = cursor.address();
        cursor.address();
        cursor.address();
        cursor.address();
        // The root group's symbol table entry: its name's offset, then its object header.
        cursor.address();
        file.root = cursor.address();
        file.base = base ?? 0;
    } else if (version === 2 || version === 3) {
        const sizes = { "offset": head[9], "length": head[10] };
        const cursor = new Cursor(head, sizes, 12);
        file.sizes = sizes;
        const base = cursor.address();
        cursor.address();
        cursor.address();
        file.root = cursor.address();
        file.base = base ?? 0;
    } else {
        throw damagedHdf5(`its superblock is of version ${version}, where 0 to 3 are read`);
    }
    if (![2, 4, 8].includes(file.sizes.offset) || ![2, 4, 8].includes(file.sizes.length) || file.root === null) {
        throw damagedHdf5("its superblock gives sizes of addresses that are not 2, 4 or 8 bytes, or no root group", RangeError);
    }
    return file;
}
