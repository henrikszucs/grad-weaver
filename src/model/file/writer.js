// Writes a model file (see format.js) as a stream of chunks, asking for the values of each
// variable only when they are written.

import { sizeOf } from "../../core/graph/shape.js";
import { byteLengthOf, encodeValues, formatFor, MAGIC, requireLittleEndian } from "./format.js";

// Values are written in chunks of at most this many bytes.
const CHUNK = 16 * 1024 * 1024;

/**
 * Writes a model file: an async generator of its chunks, in order.
 * - header:  everything but `format` and `variables`
 * - entries: [{ name, role, dtype, shape, values }], where values() resolves to the values in
 *            the typed array of `dtype`. They are asked for one after the other, as they are
 *            written, so a large model is never in memory twice.
 */
export async function* writeModelFile(header, entries) {
    requireLittleEndian();
    let offset = 0;
    const variables = entries.map(({ name, role, dtype, shape }) => {
        const byteLength = byteLengthOf(dtype, sizeOf(shape));
        const entry = { name, role, dtype, "shape": [...shape], offset, byteLength };
        offset += byteLength;
        return entry;
    });
    const text = new TextEncoder().encode(JSON.stringify({ "format": formatFor(header), ...header, variables }));
    const start = new Uint8Array(MAGIC.length + 4 + text.length);
    start.set(MAGIC);
    new DataView(start.buffer).setUint32(MAGIC.length, text.length, true);
    start.set(text, MAGIC.length + 4);
    yield start;
    for (const [index, entry] of entries.entries()) {
        const bytes = encodeValues(await entry.values(), entry.dtype);
        if (bytes.length !== variables[index].byteLength) {
            throw new Error(`Variable "${entry.name}" came to ${bytes.length} bytes instead of ${variables[index].byteLength}.`);
        }
        // Copies: the caller may keep them, and the model's own values go on changing.
        for (let first = 0; first < bytes.length; first += CHUNK) {
            yield bytes.slice(first, first + CHUNK);
        }
    }
}
