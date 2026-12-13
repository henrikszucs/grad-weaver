// What every reader of src/formats/ holds a file to: the most structure it reads (a pickle, a zip's
// directory: 100 MB, the safetensors package's limit on a header), never counting tensor data, so
// that a large model is not refused for its size; the most a stream is buffered where a format
// needs to read it out of order (2 GB, protobuf's limit on a message); and the errors of a file
// that is not what it says.

/** The most bytes of structure a reader reads, tensor data aside. */
export const STRUCTURE_LIMIT = 100_000_000;

/** The most bytes of a stream that a reader buffers where it must read it out of order. */
export const BUFFER_LIMIT = 2 ** 31;

/**
 * The error for a file of a kind ("zip archive", "pickle") whose contents are not what they
 * should be: "The <kind> is damaged: <what>." A TypeError, or `Type` (RangeError for sizes and
 * positions).
 */
export function damagedFile(kind, what, Type = TypeError, options = undefined) {
    return new Type(`The ${kind} is damaged: ${what}.`, options);
}

/** A 64-bit count read from a file as a Number: refused past 2^53, which no real file reaches. */
export function safeCount(value, kind, what) {
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw damagedFile(kind, `${what} is ${value}, beyond what can be read`, RangeError);
    }
    return Number(value);
}
