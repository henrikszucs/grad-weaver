// The records of a zip archive (PKWARE's APPNOTE.TXT, 6.3.10), as the reader parses them: a local
// file header before each entry's data, the central directory's entry of each, the end of central
// directory record and, for archives past 4 GB or 65,535 entries, its ZIP64 forms and the ZIP64
// extra field that holds an entry's 64-bit sizes and offset.

import { damagedFile, safeCount } from "../limits.js";

const KIND = "zip archive";

export const SIGNATURES = {
    "local": 0x04034b50,
    "central": 0x02014b50,
    "end": 0x06054b50,
    "end64": 0x06064b50,
    "locator64": 0x07064b50,
    "descriptor": 0x08074b50
};

export const LOCAL_SIZE = 30;
export const CENTRAL_SIZE = 46;
export const END_SIZE = 22;
export const LOCATOR64_SIZE = 20;
export const END64_SIZE = 56;

// Flags: bit 0, encrypted; bit 3, the sizes follow the data (a data descriptor); bit 11, UTF-8 names.
export const FLAG_ENCRYPTED = 0x0001;
export const FLAG_DESCRIPTOR = 0x0008;
export const FLAG_UTF8 = 0x0800;

const view = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

// An entry's name: UTF-8 where its flag says so (and where every byte is ASCII, the same), else
// each byte as its Latin-1 character (code page 437's differ above 127; no format here uses them).
export function nameOf(bytes, flags) {
    return (flags & FLAG_UTF8) !== 0 ? new TextDecoder("utf-8", { "fatal": false }).decode(bytes) : String.fromCharCode(...bytes);
}

// The ZIP64 extra field (id 1) of `extra`: the 64-bit values of those of `wanted` (in its order:
// size, compressed size, offset) that the record marked 0xFFFFFFFF.
function zip64Values(extra, wanted, where) {
    const data = view(extra);
    for (let at = 0; at + 4 <= extra.length;) {
        const id = data.getUint16(at, true);
        const length = data.getUint16(at + 2, true);
        if (at + 4 + length > extra.length) {
            throw damagedFile(KIND, `the extra field of ${where} goes past its end`, RangeError);
        }
        if (id === 1) {
            if (length < wanted.length * 8) {
                throw damagedFile(KIND, `the ZIP64 field of ${where} is too short`, RangeError);
            }
            return wanted.map((what, index) => safeCount(data.getBigUint64(at + 4 + 8 * index, true), KIND, `the ${what} of ${where}`));
        }
        at += 4 + length;
    }
    throw damagedFile(KIND, `${where} has sizes past 4 GB but no ZIP64 field`, RangeError);
}

// The 32-bit fields `fields` ({ size, compressedSize, offset }) with those that are 0xFFFFFFFF
// taken from the ZIP64 field of `extra`.
function withZip64(fields, extra, where) {
    const marked = ["size", "compressedSize", "offset"].filter((key) => fields[key] === 0xffffffff);
    if (marked.length === 0) {
        return fields;
    }
    const names = { "size": "size", "compressedSize": "compressed size", "offset": "offset" };
    const values = zip64Values(extra, marked.map((key) => names[key]), where);
    return { ...fields, ...Object.fromEntries(marked.map((key, index) => [key, values[index]])) };
}

/**
 * The central directory's entries in `bytes` (the whole directory, `count` of them): [{ name,
 * flags, method, crc, size, compressedSize, offset }], `offset` that of its local header.
 */
export function parseCentral(bytes, count) {
    const data = view(bytes);
    const entries = [];
    let at = 0;
    for (let index = 0; index < count; index++) {
        if (at + CENTRAL_SIZE > bytes.length || data.getUint32(at, true) !== SIGNATURES.central) {
            throw damagedFile(KIND, `its directory ends before entry ${index + 1} of ${count}`, RangeError);
        }
        const nameLength = data.getUint16(at + 28, true);
        const extraLength = data.getUint16(at + 30, true);
        const commentLength = data.getUint16(at + 32, true);
        const end = at + CENTRAL_SIZE + nameLength + extraLength + commentLength;
        if (end > bytes.length) {
            throw damagedFile(KIND, `entry ${index + 1} of its directory goes past the directory's end`, RangeError);
        }
        const flags = data.getUint16(at + 8, true);
        const name = nameOf(bytes.subarray(at + CENTRAL_SIZE, at + CENTRAL_SIZE + nameLength), flags);
        const extra = bytes.subarray(at + CENTRAL_SIZE + nameLength, at + CENTRAL_SIZE + nameLength + extraLength);
        entries.push({
            name,
            flags,
            "method": data.getUint16(at + 10, true),
            "crc": data.getUint32(at + 16, true),
            ...withZip64({
                "size": data.getUint32(at + 24, true),
                "compressedSize": data.getUint32(at + 20, true),
                "offset": data.getUint32(at + 42, true)
            }, extra, `entry "${name}"`)
        });
        at = end;
    }
    return entries;
}

/**
 * A local file header at the start of `bytes` (with at least its name and extra field):
 * { name, flags, method, crc, size, compressedSize, length }, `length` that of the whole header.
 * The sizes are 0 where the flags say a data descriptor follows the data.
 */
export function parseLocal(bytes, where) {
    const data = view(bytes);
    if (bytes.length < LOCAL_SIZE || data.getUint32(0, true) !== SIGNATURES.local) {
        throw damagedFile(KIND, `${where} does not start with a local file header`);
    }
    const nameLength = data.getUint16(26, true);
    const extraLength = data.getUint16(28, true);
    const length = LOCAL_SIZE + nameLength + extraLength;
    if (bytes.length < length) {
        throw damagedFile(KIND, `the local header of ${where} goes past what was read of it`, RangeError);
    }
    const flags = data.getUint16(6, true);
    const name = nameOf(bytes.subarray(LOCAL_SIZE, LOCAL_SIZE + nameLength), flags);
    const sizes = (flags & FLAG_DESCRIPTOR) !== 0 ? { "size": 0, "compressedSize": 0 } : withZip64({
        "size": data.getUint32(22, true),
        "compressedSize": data.getUint32(18, true)
    }, bytes.subarray(LOCAL_SIZE + nameLength, length), `the local header of "${name}"`);
    return { name, flags, "method": data.getUint16(8, true), "crc": data.getUint32(14, true), ...sizes, length, "nameLength": nameLength, "extraLength": extraLength };
}

/**
 * The end of the central directory in `tail` (the last bytes of the archive, from `start`):
 * { count, size, offset, at }, the directory's entries, length and offset, and where the record
 * found begins; the ZIP64 record is read through `readAt(offset, length)` where the record says
 * so. Searched from the end, past a comment of up to 65,535 bytes.
 */
export async function parseEnd(tail, start, readAt) {
    const data = view(tail);
    for (let at = tail.length - END_SIZE; at >= 0; at--) {
        if (data.getUint32(at, true) !== SIGNATURES.end || at + END_SIZE + data.getUint16(at + 20, true) !== tail.length) {
            continue;
        }
        let count = data.getUint16(at + 10, true);
        let size = data.getUint32(at + 12, true);
        let offset = data.getUint32(at + 16, true);
        if (count === 0xffff || size === 0xffffffff || offset === 0xffffffff) {
            const locatorAt = start + at - LOCATOR64_SIZE;
            const locator = view(await readAt(locatorAt, LOCATOR64_SIZE, "its ZIP64 locator"));
            if (locator.getUint32(0, true) !== SIGNATURES.locator64) {
                throw damagedFile(KIND, "it marks ZIP64 sizes but has no ZIP64 locator");
            }
            const end64At = safeCount(locator.getBigUint64(8, true), KIND, "the offset of its ZIP64 record");
            const end64 = view(await readAt(end64At, END64_SIZE, "its ZIP64 record"));
            if (end64.getUint32(0, true) !== SIGNATURES.end64) {
                throw damagedFile(KIND, "its ZIP64 locator points at no ZIP64 record");
            }
            count = safeCount(end64.getBigUint64(32, true), KIND, "its number of entries");
            size = safeCount(end64.getBigUint64(40, true), KIND, "the length of its directory");
            offset = safeCount(end64.getBigUint64(48, true), KIND, "the offset of its directory");
            return { count, size, offset, "at": end64At };
        }
        return { count, size, offset, "at": start + at };
    }
    throw damagedFile(KIND, "it has no end of central directory record (is it a zip archive?)");
}
