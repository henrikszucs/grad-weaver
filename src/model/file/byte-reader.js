// Reads a source of bytes chunk by chunk: a Uint8Array, a ReadableStream or an async iterable
// of Uint8Arrays. The reader of model files (reader.js) takes exactly the bytes of each part
// of a file from it.

/**
 * Reads a source chunk by chunk. read(count, what) resolves to exactly `count` bytes in a buffer
 * of their own, or fails if the source ends first ("what" names the part, for the message).
 */
export function byteReader(source) {
    let next;
    let cancel = () => {};
    if (source instanceof Uint8Array) {
        let given = false;
        next = async () => {
            if (given) {
                return null;
            }
            given = true;
            return source;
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
        throw new TypeError("A saved model is read from a Uint8Array, a ReadableStream or an async iterable of Uint8Arrays.");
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
                throw new TypeError("A saved model is read as Uint8Array chunks, but the source gave something else.");
            } else if (chunk.length > 0) {
                chunks.push(chunk);
                buffered += chunk.length;
            }
        }
    };
    return {
        async read(count, what) {
            await fill(count);
            if (buffered < count) {
                throw new RangeError(`The model file ends in ${what}; it is truncated.`);
            }
            const bytes = new Uint8Array(count);
            let filled = 0;
            while (filled < count) {
                const chunk = chunks[0];
                const take = Math.min(chunk.length, count - filled);
                bytes.set(chunk.subarray(0, take), filled);
                filled += take;
                if (take === chunk.length) {
                    chunks.shift();
                } else {
                    chunks[0] = chunk.subarray(take);
                }
            }
            buffered -= count;
            return bytes;
        },
        async atEnd() {
            await fill(1);
            return buffered === 0;
        },
        cancel
    };
}
