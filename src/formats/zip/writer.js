// Writing a zip archive, as torch.save writes one: entries stored (not compressed), each one's data
// starting at a multiple of 64 bytes (padded by an extra field, as PyTorch pads with its "FB"
// field), so that a reader can map a tensor in place; the sizes and CRC-32 in each local header (no
// data descriptors), so that the archive is read front to back from a stream too; ZIP64 records
// where a size, an offset or the number of entries needs them; every time stamp 1980-01-01, so that
// the same entries make the same bytes.

import { crc32 } from "./crc32.js";
import { CENTRAL_SIZE, END64_SIZE, END_SIZE, FLAG_UTF8, LOCAL_SIZE, LOCATOR64_SIZE, SIGNATURES } from "./records.js";

const MAX32 = 0xffffffff;
// The id of the padding field, "FB" as PyTorch's writer has it.
const PADDING_ID = 0x4246;
// DOS date of 1980-01-01 (time 00:00).
const DATE = (0 << 9) | (1 << 5) | 1;

const encoder = new TextEncoder();

// The bytes of a record of `length` bytes, written by `write(view)`.
function record(length, write) {
    const bytes = new Uint8Array(length);
    write(new DataView(bytes.buffer));
    return bytes;
}

// A ZIP64 extra field of `values` (64-bit, in the order APPNOTE gives).
function zip64Field(values) {
    return record(4 + 8 * values.length, (view) => {
        view.setUint16(0, 1, true);
        view.setUint16(2, 8 * values.length, true);
        values.forEach((value, index) => view.setBigUint64(4 + 8 * index, BigInt(value), true));
    });
}

const concat = (parts) => {
    const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
    parts.reduce((at, part) => (bytes.set(part, at), at + part.length), 0);
    return bytes;
};

/**
 * Writes a zip archive: an async generator of its chunks, in order. `entries`: [{ name, bytes }],
 * `bytes` a Uint8Array or a function that resolves to one, asked for as the entry is written, so
 * that one entry's data is in memory at a time. `align`: the multiple of bytes each entry's data
 * starts at (default 64; 1 for none).
 */
export async function* writeZip(entries, { align = 64 } = {}) {
    const central = [];
    let offset = 0;
    for (const entry of entries) {
        const data = typeof entry.bytes === "function" ? await entry.bytes() : entry.bytes;
        const name = encoder.encode(entry.name);
        const flags = /^[\x20-\x7e]*$/.test(entry.name) ? 0 : FLAG_UTF8;
        const crc = crc32(data);
        const wide = data.length >= MAX32;
        const sizes = wide ? zip64Field([data.length, data.length]) : new Uint8Array(0);
        // Padding so that the data starts at a multiple of `align`: a field of at least its 4 bytes.
        const before = offset + LOCAL_SIZE + name.length + sizes.length;
        const gap = (align - (before % align)) % align;
        const padding = gap === 0 ? new Uint8Array(0) : record(gap < 4 ? gap + align : gap, (view) => {
            view.setUint16(0, PADDING_ID, true);
            view.setUint16(2, (gap < 4 ? gap + align : gap) - 4, true);
        });
        const extra = concat([sizes, padding]);
        const header = record(LOCAL_SIZE, (view) => {
            view.setUint32(0, SIGNATURES.local, true);
            view.setUint16(4, wide ? 45 : 20, true);
            view.setUint16(6, flags, true);
            view.setUint16(12, DATE, true);
            view.setUint32(14, crc, true);
            view.setUint32(18, wide ? MAX32 : data.length, true);
            view.setUint32(22, wide ? MAX32 : data.length, true);
            view.setUint16(26, name.length, true);
            view.setUint16(28, extra.length, true);
        });
        central.push({ name, flags, crc, "size": data.length, offset });
        yield concat([header, name, extra]);
        yield data;
        offset += header.length + name.length + extra.length + data.length;
    }
    const directoryOffset = offset;
    for (const { name, flags, crc, size, "offset": at } of central) {
        const wide = size >= MAX32 || at >= MAX32;
        const extra = wide ? zip64Field([size, size, at]) : new Uint8Array(0);
        const header = record(CENTRAL_SIZE, (view) => {
            view.setUint32(0, SIGNATURES.central, true);
            view.setUint16(4, wide ? 45 : 20, true);
            view.setUint16(6, wide ? 45 : 20, true);
            view.setUint16(8, flags, true);
            view.setUint16(14, DATE, true);
            view.setUint32(16, crc, true);
            view.setUint32(20, wide ? MAX32 : size, true);
            view.setUint32(24, wide ? MAX32 : size, true);
            view.setUint16(28, name.length, true);
            view.setUint16(30, extra.length, true);
            view.setUint32(42, wide ? MAX32 : at, true);
        });
        yield concat([header, name, extra]);
        offset += header.length + name.length + extra.length;
    }
    const directorySize = offset - directoryOffset;
    const wide = central.length >= 0xffff || directoryOffset >= MAX32 || directorySize >= MAX32;
    if (wide) {
        yield record(END64_SIZE, (view) => {
            view.setUint32(0, SIGNATURES.end64, true);
            view.setBigUint64(4, BigInt(END64_SIZE - 12), true);
            view.setUint16(12, 45, true);
            view.setUint16(14, 45, true);
            view.setBigUint64(24, BigInt(central.length), true);
            view.setBigUint64(32, BigInt(central.length), true);
            view.setBigUint64(40, BigInt(directorySize), true);
            view.setBigUint64(48, BigInt(directoryOffset), true);
        });
        yield record(LOCATOR64_SIZE, (view) => {
            view.setUint32(0, SIGNATURES.locator64, true);
            view.setBigUint64(8, BigInt(offset), true);
            view.setUint32(16, 1, true);
        });
    }
    yield record(END_SIZE, (view) => {
        view.setUint32(0, SIGNATURES.end, true);
        view.setUint16(8, wide ? 0xffff : central.length, true);
        view.setUint16(10, wide ? 0xffff : central.length, true);
        view.setUint32(12, wide ? MAX32 : directorySize, true);
        view.setUint32(16, wide ? MAX32 : directoryOffset, true);
    });
}
