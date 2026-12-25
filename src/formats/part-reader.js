// Reads parts of a file at any offset, for the formats whose structures point anywhere in the
// file (a zip's directory at its end, HDF5's objects, an ONNX file's tensors): from a Uint8Array,
// or from a Blob (a browser's File, Node's fs.openAsBlob(), Bun's Bun.file()), whose parts are
// read where they are, so that a file of several GB is never one buffer. A stream is read front to
// back instead (byte-reader.js).

/** Whether `source` is a Blob: told by what it has, so that every runtime's (and a File) is one. */
export function isBlob(source) {
    return typeof source?.slice === "function" && typeof source?.arrayBuffer === "function" && typeof source?.size === "number" && !(source instanceof Uint8Array);
}

/**
 * A reader of parts of a Uint8Array or a Blob, a file of a kind ("ONNX file", for the messages):
 * - size: its length in bytes
 * - read(offset, count, what): resolves to the `count` bytes from `offset`, in a buffer of their
 *   own, or fails where the file ends first ("what" names the part, for the message)
 */
export function partReader(source, kind = "file") {
    let readPart;
    if (source instanceof Uint8Array) {
        // Uint8Array's own slice: a Node Buffer's gives a view of the same memory, not a copy.
        readPart = async (offset, count) => Uint8Array.prototype.slice.call(source, offset, offset + count);
    } else if (isBlob(source)) {
        readPart = async (offset, count) => new Uint8Array(await source.slice(offset, offset + count).arrayBuffer());
    } else {
        throw new TypeError(`A ${kind} is read from a Uint8Array or a Blob, whose parts can be read where they are; a stream would have to be read whole first.`);
    }
    const size = source instanceof Uint8Array ? source.length : source.size;
    return {
        size,
        async read(offset, count, what) {
            if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(count) || offset < 0 || count < 0) {
                throw new RangeError(`The ${kind} names ${what} at an invalid place; it is damaged.`);
            }
            if (offset + count > size) {
                throw new RangeError(`The ${kind} ends in ${what}; it is truncated.`);
            }
            return readPart(offset, count);
        }
    };
}
