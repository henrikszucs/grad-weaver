// Reads a source of bytes chunk by chunk, front to back: a Uint8Array, a Blob (read a slice at a
// time, and skipped over without reading), a ReadableStream or an async iterable of Uint8Arrays.
// The readers of model files (reader.js) and of safetensors files (../safetensors/reader.js) take
// exactly the bytes of each part of a file from it. part-reader.js reads at any offset instead.

import { isBlob } from "./part-reader.js";

// A Blob is read in slices of this many bytes.
const BLOB_SLICE = 4 * 1024 * 1024;

/**
 * Reads a source chunk by chunk, a file of a kind ("model file", for the messages):
 * - read(count, what): resolves to exactly `count` bytes in a buffer of their own, or fails if
 *   the source ends first ("what" names the part, for the message)
 * - skip(count, what): passes over `count` bytes without keeping them, or fails as read() does
 * - peek(count):       resolves to a copy of the next bytes, at most `count`, which stay to read
 * - named(kind):       the reader, its messages now naming the file as `kind` (once the format
 *                      of a file is known from its first bytes)
 * - rest(limit, why):  everything left, at most `limit` bytes, in one buffer
 * - atEnd(), cancel()
 */
export function byteReader(source, kind = "model file") {
    let next;
    let cancel = () => {};
    // Of a Blob: the bytes not yet read, and passing over some of them without reading them.
    let unread = null;
    let jump = null;
    if (source instanceof Uint8Array) {
        let given = false;
        next = async () => {
            if (given) {
                return null;
            }
            given = true;
            return source;
        };
    } else if (isBlob(source)) {
        let offset = 0;
        next = async () => {
            if (offset >= source.size) {
                return null;
            }
            const end = Math.min(source.size, offset + BLOB_SLICE);
            const bytes = new Uint8Array(await source.slice(offset, end).arrayBuffer());
            offset = end;
            return bytes;
        };
        unread = () => source.size - offset;
        jump = (count) => {
            offset += count;
        };
    } else if (typeof source?.getReader === "function") {
        const reader = source.getReader();
        next = async () => {
            const { value, done } = await reader.read();
            return done ? null : value;
        };
        cancel = () => {
            reader.cancel().catch(() => {});
        };
    } else if (typeof source?.[Symbol.asyncIterator] === "function") {
        const iterator = source[Symbol.asyncIterator]();
        next = async () => {
            const { value, done } = await iterator.next();
            return done ? null : value;
        };
        cancel = () => {
            Promise.resolve(iterator.return?.()).catch(() => {});
        };
    } else {
        throw new TypeError(`A ${kind} is read from a Uint8Array, a Blob, a ReadableStream or an async iterable of Uint8Arrays.`);
    }

    const chunks = [];
    let buffered = 0;
    let ended = false;
    const fill = async (count) => {
        while (buffered < count && !ended) {
            const chunk = await next();
            if (chunk === null) {
                ended = true;
            } else if (!(chunk instanceof Uint8Array)) {
                throw new TypeError(`A ${label} is read as Uint8Array chunks, but the source gave something else.`);
            } else if (chunk.length > 0) {
                chunks.push(chunk);
                buffered += chunk.length;
            }
        }
    };
    let label = kind;
    const truncated = (what) => new RangeError(`The ${label} ends in ${what}; it is truncated.`);
    // Takes `count` bytes off the front of the buffered chunks, which hold them; gives each piece
    // and where it goes to `put`, if one is given.
    const take = (count, put) => {
        let taken = 0;
        while (taken < count) {
            const chunk = chunks[0];
            const length = Math.min(chunk.length, count - taken);
            put?.(chunk.subarray(0, length), taken);
            taken += length;
            if (length === chunk.length) {
                chunks.shift();
            } else {
                chunks[0] = chunk.subarray(length);
            }
        }
        buffered -= count;
    };
    return {
        named(name) {
            label = name;
            return this;
        },
        async read(count, what) {
            await fill(count);
            if (buffered < count) {
                throw truncated(what);
            }
            const bytes = new Uint8Array(count);
            take(count, (piece, at) => bytes.set(piece, at));
            return bytes;
        },
        async skip(count, what) {
            let left = count;
            if (jump !== null) {
                // A Blob's bytes beyond those read are passed over where they are.
                const held = Math.min(left, buffered);
                take(held);
                left -= held;
                if (left > unread()) {
                    throw truncated(what);
                }
                jump(left);
                return;
            }
            while (left > 0) {
                await fill(1);
                if (buffered === 0) {
                    throw truncated(what);
                }
                const length = Math.min(left, buffered);
                take(length);
                left -= length;
            }
        },
        async peek(count) {
            await fill(count);
            const bytes = new Uint8Array(Math.min(count, buffered));
            let filled = 0;
            for (const chunk of chunks) {
                if (filled === bytes.length) {
                    break;
                }
                const piece = chunk.subarray(0, bytes.length - filled);
                bytes.set(piece, filled);
                filled += piece.length;
            }
            return bytes;
        },
        // Everything left of the source, at most `limit` bytes, in one buffer; `why` says, past the
        // limit, why it was read whole.
        async rest(limit, why) {
            await fill(limit + 1);
            if (buffered > limit) {
                cancel();
                throw new RangeError(`The ${label} is over ${limit} bytes, which is as much of a stream as is held to read it ${why}; give a Blob or a Uint8Array.`);
            }
            const bytes = new Uint8Array(buffered);
            take(buffered, (piece, at) => bytes.set(piece, at));
            return bytes;
        },
        async atEnd() {
            await fill(1);
            return buffered === 0;
        },
        cancel
    };
}
