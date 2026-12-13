// Reading a zip archive front to back, entry by entry from their local headers, so that a stream of
// several GB (a large PyTorch checkpoint, fetched) is never one buffer: its entries must give their
// sizes in their local headers, as torch.save's do. An archive whose first entry gives them after
// its data (a data descriptor, as a writer to a stream leaves) is read whole instead, up to
// BUFFER_LIMIT, by its directory (reader.js); a later entry that does so is refused, since the
// entries before it were already handed on. A Uint8Array or a Blob is read by its directory.

import { byteReader } from "../../model/file/byte-reader.js";
import { isBlob } from "../../model/file/part-reader.js";
import { BUFFER_LIMIT, damagedFile } from "../limits.js";
import { entryBytes, openZip, requireReadable } from "./reader.js";
import { FLAG_DESCRIPTOR, LOCAL_SIZE, parseLocal, SIGNATURES } from "./records.js";

const signatureOf = (bytes) => (bytes.length < 4 ? null : new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true));

/**
 * The entries of a zip archive in the order of its bytes, an async generator of { name, method,
 * size, compressedSize, crc, read() }: read() resolves to an entry's bytes, and must be called
 * before the next entry is asked for (the entry is passed over otherwise, without being kept).
 * `kind` names the file in the messages.
 */
export async function* zipEntries(source, kind = "zip archive") {
    if (source instanceof Uint8Array || isBlob(source)) {
        yield* entriesOf(await openZip(source, kind));
        return;
    }
    const reader = byteReader(source, kind);
    try {
        const first = await reader.peek(LOCAL_SIZE);
        if (signatureOf(first) === SIGNATURES.local && (new DataView(first.buffer, first.byteOffset, first.byteLength).getUint16(6, true) & FLAG_DESCRIPTOR) !== 0) {
            yield* entriesOf(await openZip(await reader.rest(BUFFER_LIMIT, "by its directory: its entries give their sizes after their data"), kind));
            return;
        }
        for (let index = 1; ; index++) {
            const signature = signatureOf(await reader.peek(4));
            if (signature === SIGNATURES.central || signature === SIGNATURES.end) {
                // The directory: every entry has been read.
                return;
            }
            if (signature !== SIGNATURES.local) {
                throw signature === null
                    ? new RangeError(`The ${kind} ends before its directory; it is truncated.`)
                    : damagedFile("zip archive", `entry ${index} does not start with a local file header`);
            }
            const fixed = await reader.read(LOCAL_SIZE, "a local file header");
            const view = new DataView(fixed.buffer, fixed.byteOffset, fixed.byteLength);
            const rest = await reader.read(view.getUint16(26, true) + view.getUint16(28, true), "a local file header");
            const header = new Uint8Array(fixed.length + rest.length);
            header.set(fixed);
            header.set(rest, fixed.length);
            const local = parseLocal(header, `entry ${index}`);
            const where = `entry "${local.name}"`;
            if ((local.flags & FLAG_DESCRIPTOR) !== 0) {
                throw new TypeError(`${where} of the ${kind} gives its sizes after its data, which a stream is not read by; give a Blob or a Uint8Array.`);
            }
            requireReadable(local, where);
            let taken = false;
            const take = () => {
                if (taken) {
                    throw new Error(`${where} was read, or passed over, already.`);
                }
                taken = true;
            };
            yield {
                "name": local.name,
                "method": local.method,
                "size": local.size,
                "compressedSize": local.compressedSize,
                "crc": local.crc,
                "read": async () => {
                    take();
                    return entryBytes(await reader.read(local.compressedSize, `the data of ${where}`), local, where);
                }
            };
            if (!taken) {
                take();
                await reader.skip(local.compressedSize, `the data of ${where}`);
            }
        }
    } finally {
        reader.cancel();
    }
}

// The entries of an open archive (openZip()), as zipEntries() gives them.
function* entriesOf(zip) {
    for (const entry of zip.entries) {
        yield { ...entry, "read": () => zip.read(entry) };
    }
}
