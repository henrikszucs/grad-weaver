// Inflating a zip entry stored with deflate (method 8), through the platform's DecompressionStream
// ("deflate-raw"), which Node.js, Bun, Deno and the browsers have: into a buffer of the entry's
// declared size, so that an entry that inflates past it (a zip bomb whose header lies) is refused
// as soon as it does, not after filling memory.

import { damagedFile } from "../limits.js";

/**
 * The bytes of `compressed` inflated, which must be `size` bytes long. `what` names the entry, for
 * the messages, and `kind` the file (an HDF5 file's chunks are deflated too).
 */
export async function inflate(compressed, size, what, kind = "zip archive") {
    const stream = new DecompressionStream("deflate-raw");
    const writer = stream.writable.getWriter();
    // Written and closed without waiting: the reading below drives it; a failure shows there.
    writer.write(compressed).catch(() => {});
    writer.close().catch(() => {});
    const reader = stream.readable.getReader();
    const result = new Uint8Array(size);
    let filled = 0;
    try {
        for (;;) {
            let chunk;
            try {
                chunk = await reader.read();
            } catch (error) {
                throw damagedFile(kind, `${what} is not valid deflate data`, TypeError, { "cause": error });
            }
            if (chunk.done) {
                break;
            }
            if (filled + chunk.value.length > size) {
                throw damagedFile(kind, `${what} inflates past its declared size of ${size} bytes`, RangeError);
            }
            result.set(chunk.value, filled);
            filled += chunk.value.length;
        }
    } finally {
        reader.cancel().catch(() => {});
    }
    if (filled !== size) {
        throw damagedFile(kind, `${what} inflates to ${filled} bytes, not its declared ${size}`, RangeError);
    }
    return result;
}
