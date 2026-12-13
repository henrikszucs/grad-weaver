// Reading a zip archive by its central directory, at the end: from a Uint8Array or a Blob, whose
// parts are read where they are (a stream is read whole first, up to BUFFER_LIMIT). The directory
// is checked before any entry is read: within the structure limit, its entries in order before it,
// no two overlapping, no name twice. An entry is stored or deflated (inflated only up to its
// declared size), and its CRC-32 checked. stream.js reads a stream front to back instead.

import { byteReader } from "../../model/file/byte-reader.js";
import { isBlob, partReader } from "../../model/file/part-reader.js";
import { BUFFER_LIMIT, damagedFile, STRUCTURE_LIMIT } from "../limits.js";
import { crc32 } from "./crc32.js";
import { inflate } from "./inflate.js";
import { CENTRAL_SIZE, END_SIZE, FLAG_ENCRYPTED, LOCAL_SIZE, parseCentral, parseEnd, parseLocal } from "./records.js";

const KIND = "zip archive";

// The methods an entry may be stored with: 0, as it is; 8, deflated.
const STORED = 0;
const DEFLATED = 8;

/** Checks what an entry is stored as, before its data is read: `where` names it. */
export function requireReadable({ flags, method, size }, where) {
    if ((flags & FLAG_ENCRYPTED) !== 0) {
        throw new TypeError(`${where} of the zip archive is encrypted, which is not read.`);
    }
    if (method !== STORED && method !== DEFLATED) {
        throw new TypeError(`${where} of the zip archive is compressed with method ${method}; stored and deflated entries are read.`);
    }
    if (size > BUFFER_LIMIT) {
        throw new RangeError(`${where} of the zip archive is ${size} bytes, more than an entry read at once may be (${BUFFER_LIMIT}).`);
    }
}

/**
 * An entry's bytes from its data as the archive holds it (`data`), inflated where it is deflated,
 * its length and CRC-32 checked: `entry` { method, size, compressedSize, crc }.
 */
export async function entryBytes(data, entry, where) {
    if (entry.method === STORED && entry.size !== entry.compressedSize) {
        throw damagedFile(KIND, `${where} is stored, but its sizes differ`, RangeError);
    }
    const bytes = entry.method === STORED ? data : await inflate(data, entry.size, where);
    if (crc32(bytes) !== entry.crc) {
        throw damagedFile(KIND, `${where} does not have the CRC-32 its header gives`);
    }
    return bytes;
}

// A reader of parts of the source: itself where it is a Uint8Array or a Blob, else read whole (a
// stream, or a byte reader already started, whose first bytes told the format).
async function partsOf(source, kind) {
    if (source instanceof Uint8Array || isBlob(source)) {
        return partReader(source, kind);
    }
    const reader = typeof source?.rest === "function" ? source.named(kind) : byteReader(source, kind);
    return partReader(await reader.rest(BUFFER_LIMIT, "by its directory, at its end"), kind);
}

/**
 * Opens a zip archive (a Uint8Array, a Blob, a ReadableStream or an async iterable of Uint8Arrays):
 * resolves to { entries, find(name), read(entry) }. `entries`: [{ name, method, size,
 * compressedSize, crc }] in the order of the directory; read(entry) resolves to an entry's bytes.
 * `kind` names the file in the messages ("zip archive", or the format it is).
 */
export async function openZip(source, kind = KIND) {
    const parts = await partsOf(source, kind);
    const tailLength = Math.min(parts.size, END_SIZE + 0xffff);
    if (tailLength < END_SIZE) {
        throw new RangeError(`The ${kind} ends before its end records; it is truncated.`);
    }
    const tailStart = parts.size - tailLength;
    const tail = await parts.read(tailStart, tailLength, "its end records");
    const { count, size, offset, at } = await parseEnd(tail, tailStart, (where, length, what) => parts.read(where, length, what));
    if (size > STRUCTURE_LIMIT) {
        throw damagedFile(KIND, `its directory would be ${size} bytes long`, RangeError);
    }
    if (offset + size > at || count * CENTRAL_SIZE > size) {
        throw damagedFile(KIND, "its directory does not fit where its end records say it is", RangeError);
    }
    const entries = parseCentral(await parts.read(offset, size, "its directory"), count);
    // Each entry's header and data end before the next entry's header, or the directory.
    const byOffset = [...entries].sort((a, b) => a.offset - b.offset);
    const limits = new Map();
    byOffset.forEach((entry, index) => {
        const next = index + 1 < byOffset.length ? byOffset[index + 1].offset : offset;
        if (entry.offset + LOCAL_SIZE + entry.compressedSize > next) {
            throw damagedFile(KIND, `entry "${entry.name}" overlaps the next one, or the directory`, RangeError);
        }
        limits.set(entry, next);
    });
    const names = new Set();
    for (const { name } of entries) {
        if (names.has(name)) {
            throw damagedFile(KIND, `it has two entries named "${name}"`);
        }
        names.add(name);
    }
    const internal = new Map();
    const listed = entries.map((entry) => {
        const { name, method, size: length, compressedSize, crc } = entry;
        const shown = { name, method, "size": length, compressedSize, crc };
        internal.set(shown, entry);
        return shown;
    });
    return {
        "entries": listed,
        "find": (name) => listed.find((entry) => entry.name === name) ?? null,
        async read(shown) {
            const entry = internal.get(shown);
            if (entry === undefined) {
                throw new TypeError("read() takes an entry of this zip archive's `entries`.");
            }
            const where = `entry "${entry.name}"`;
            requireReadable(entry, where);
            const fixed = await parts.read(entry.offset, LOCAL_SIZE, `the local header of ${where}`);
            // A view of these bytes alone: a Node Buffer's part shares a larger buffer, at an offset.
            const fields = new DataView(fixed.buffer, fixed.byteOffset, fixed.byteLength);
            const extra = fields.getUint16(26, true) + fields.getUint16(28, true);
            const header = await parts.read(entry.offset, LOCAL_SIZE + extra, `the local header of ${where}`);
            const local = parseLocal(header, where);
            if (local.name !== entry.name || local.method !== entry.method) {
                throw damagedFile(KIND, `the local header of ${where} does not match its directory entry`);
            }
            const start = entry.offset + local.length;
            if (start + entry.compressedSize > limits.get(entry)) {
                throw damagedFile(KIND, `the data of ${where} overlaps the next entry, or the directory`, RangeError);
            }
            return entryBytes(await parts.read(start, entry.compressedSize, `the data of ${where}`), entry, where);
        }
    };
}
