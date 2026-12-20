// Readers for the file formats the datasets come in. Each takes bytes and returns what is in
// them, without touching the disk, so that the tests can check them on small made-up files.

import { gunzipSync, inflateRawSync } from "node:zlib";

export function gunzip(bytes) {
    return new Uint8Array(gunzipSync(bytes));
}

export function textOf(bytes) {
    return new TextDecoder("utf-8", { "fatal": true }).decode(bytes);
}

/**
 * The IDX format of MNIST and Fashion-MNIST: two zero bytes, a byte for the type of the values
 * (8 for unsigned bytes, the only type these datasets use), a byte for the number of dimensions,
 * the size of each dimension as a 32-bit big-endian integer, and then the values. Returns
 * { shape, values }; `values` shares the memory of `bytes`.
 */
export function readIdx(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (bytes.length < 4 || view.getUint16(0) !== 0 || view.getUint8(2) !== 8) {
        throw new Error("This is not an IDX file of unsigned bytes.");
    }
    const dimensions = view.getUint8(3);
    const start = 4 + 4 * dimensions;
    if (bytes.length < start) {
        throw new Error("This IDX file ends inside its header.");
    }
    const shape = Array.from({ "length": dimensions }, (_, index) => view.getUint32(4 + 4 * index));
    const count = shape.reduce((a, b) => a * b, 1);
    if (bytes.length !== start + count) {
        throw new Error(`This IDX file should hold ${count} values after its header, but holds ${bytes.length - start}.`);
    }
    return { shape, "values": bytes.subarray(start) };
}

// A field of a header: text up to the first zero byte.
function field(bytes, start, length) {
    const part = bytes.subarray(start, start + length);
    const end = part.indexOf(0);
    return new TextDecoder().decode(end < 0 ? part : part.subarray(0, end));
}

/**
 * The files in a .tar archive, as a Map from name to contents (which share the memory of
 * `bytes`). A .tar file is a row of files, each a 512-byte header followed by its contents,
 * padded to a multiple of 512 bytes. The header holds the name at byte 0, the size as an octal
 * number at byte 124, and the type at byte 156 ("0" or zero for a file). Folders and other
 * entries are left out.
 */
export function readTar(bytes) {
    const files = new Map();
    let offset = 0;
    while (offset + 512 <= bytes.length && bytes[offset] !== 0) {
        const name = field(bytes, offset, 100);
        const size = parseInt(field(bytes, offset + 124, 12).trim() || "0", 8);
        const type = bytes[offset + 156];
        if (!Number.isFinite(size) || offset + 512 + size > bytes.length) {
            throw new Error(`The .tar archive is damaged at "${name}".`);
        }
        if (type === 0 || type === 0x30) {
            files.set(name, bytes.subarray(offset + 512, offset + 512 + size));
        }
        offset += 512 + Math.ceil(size / 512) * 512;
    }
    return files;
}

/**
 * The files in a .zip archive, as a Map from name to contents. The list of files is at the
 * end of the archive (the central directory); each entry points to the file's own header, which
 * is followed by its contents: stored as they are (method 0) or deflated (method 8).
 */
export function readZip(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    // The end record is the last 22 bytes, unless the archive has a comment after it.
    let end = bytes.length - 22;
    while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) {
        end--;
    }
    if (end < 0) {
        throw new Error("This is not a .zip archive.");
    }
    const count = view.getUint16(end + 10, true);
    let entry = view.getUint32(end + 16, true);
    const files = new Map();
    for (let index = 0; index < count; index++) {
        if (view.getUint32(entry, true) !== 0x02014b50) {
            throw new Error("The .zip archive's list of files is damaged.");
        }
        const method = view.getUint16(entry + 10, true);
        const compressed = view.getUint32(entry + 20, true);
        const size = view.getUint32(entry + 24, true);
        const nameLength = view.getUint16(entry + 28, true);
        const extraLength = view.getUint16(entry + 30, true);
        const commentLength = view.getUint16(entry + 32, true);
        const header = view.getUint32(entry + 42, true);
        const name = new TextDecoder().decode(bytes.subarray(entry + 46, entry + 46 + nameLength));
        if (view.getUint32(header, true) !== 0x04034b50) {
            throw new Error(`The .zip archive is damaged at "${name}".`);
        }
        const start = header + 30 + view.getUint16(header + 26, true) + view.getUint16(header + 28, true);
        const data = bytes.subarray(start, start + compressed);
        if (!name.endsWith("/")) {
            if (method === 0) {
                files.set(name, data);
            } else if (method === 8) {
                const contents = new Uint8Array(inflateRawSync(data));
                if (contents.length !== size) {
                    throw new Error(`"${name}" in the .zip archive does not have the size it should.`);
                }
                files.set(name, contents);
            } else {
                throw new Error(`"${name}" in the .zip archive is compressed in a way this reader does not know (method ${method}).`);
            }
        }
        entry += 46 + nameLength + extraLength + commentLength;
    }
    return files;
}

/**
 * The rows of a text file with one record per line and values separated by `separator` (a comma
 * by default). Values cannot be quoted, which none of the datasets needs. Empty lines are left
 * out, and Windows line ends are accepted.
 */
export function readRows(text, separator = ",") {
    return text.split(/\r?\n/).filter((line) => line.trim() !== "").map((line) => line.split(separator));
}

// A value of a table: a number if it reads as one, null for "NA" or nothing, text otherwise.
function cell(text) {
    const trimmed = text.trim();
    if (trimmed === "" || trimmed === "NA") {
        return null;
    }
    const number = Number(trimmed);
    return Number.isNaN(number) ? trimmed : number;
}

/** A table, { columns, rows }, of `columns` and rows of texts: an object a row, a value a column. */
export function tableOf(columns, rows) {
    return {
        columns,
        "rows": rows.map((values) => {
            if (values.length !== columns.length) {
                throw new Error(`A row has ${values.length} values instead of ${columns.length}.`);
            }
            return Object.fromEntries(columns.map((column, index) => [column, cell(values[index])]));
        })
    };
}
