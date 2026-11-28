// The native file format of a saved model, "model.gw". See "Saving, loading and export" in
// docs/plans/core-architecture.md.
//
// Layout: the 8 bytes "GWMODEL\n", the length of the header as a 32-bit little-endian
// integer, the header as UTF-8 JSON, then the values of the variables one after another, at
// the offsets the header gives (counted from the end of the header). The header comes first
// and says how long everything is, so a file is written and read as a stream, and it is
// checked before anything is allocated for it.
//
// Header:
// { format, library, version,
//   graph:     the saved part of the model's graph (core/graph/serialize.js)
//   model:     which of its nodes are outputs, losses and metrics (saveParts() in build.js)
//   optimizer: the settings of a built-in optimizer, or null (optimizerSettings())
//   training:  { step, epoch }: only in checkpoints
//   variables: [{ name, role, dtype, shape, offset, byteLength }] }
// Roles: "weight": every variable the graph keeps, except metric accumulators, in its own
// dtype: a narrow weight is saved narrow, as every forward pass used it. Checkpoints also hold
// "master": the masters of narrow weights, and "optimizer": the optimizer's state.
// Values are stored as their dtype stores them: packed codes for a packed dtype, typed-array
// bytes for a native one, little-endian.

import { castValues, getDType, hasDType } from "../core/dtype.js";
import { defineGraphDTypes } from "../core/graph/serialize.js";
import { sizeOf, validateShape } from "../core/graph/shape.js";

export const MODEL_FILE = "model.gw";
export const MODEL_FORMAT = 1;

// "GWMODEL\n"
const MAGIC = [0x47, 0x57, 0x4d, 0x4f, 0x44, 0x45, 0x4c, 0x0a];
// A header beyond this is not a header: the file is damaged, or not a model file.
const HEADER_LIMIT = 256 * 1024 * 1024;
// Values are written in chunks of at most this many bytes.
const CHUNK = 16 * 1024 * 1024;
const ROLES = new Set(["weight", "master", "optimizer"]);

// Typed arrays use the byte order of the platform; the format is little-endian, which every
// platform GradWeaver runs on is.
const LITTLE_ENDIAN = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1;
function requireLittleEndian() {
    if (!LITTLE_ENDIAN) {
        throw new Error("Saving and loading models needs a little-endian platform.");
    }
}

// The bytes that `count` values of a dtype take in a file.
function byteLengthOf(dtype, count) {
    const resolved = getDType(dtype);
    return resolved.packed ? resolved.packed.byteLength(count) : count * resolved.array.BYTES_PER_ELEMENT;
}

// Values (in the dtype's typed array) as the bytes a file holds.
function encodeValues(values, dtype) {
    const resolved = getDType(dtype);
    if (resolved.packed) {
        return resolved.packed.encode(values);
    }
    const typed = values.constructor === resolved.array ? values : castValues(values, resolved.name);
    return new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
}

// The bytes of `count` values as values in the dtype's typed array. `bytes` starts at the
// beginning of a buffer of its own (see byteReader()), so a typed array can be made on it.
function decodeValues(bytes, dtype, count) {
    const resolved = getDType(dtype);
    if (resolved.packed) {
        return resolved.packed.decode(bytes, count);
    }
    const values = new resolved.array(bytes.buffer, bytes.byteOffset, count);
    // A boolean is always 0 or 1, whatever the bytes say.
    return resolved.kind === "bool" ? castValues(values, "bool") : values;
}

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
    const text = new TextEncoder().encode(JSON.stringify({ "format": MODEL_FORMAT, ...header, variables }));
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

/**
 * Reads a source chunk by chunk. read(count, what) resolves to exactly `count` bytes in a buffer
 * of their own, or fails if the source ends first ("what" names the part, for the message).
 */
function byteReader(source) {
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

// Checks a header that came from a file, and makes its codebook dtypes known.
function checkHeader(header) {
    if (header === null || typeof header !== "object" || Array.isArray(header)) {
        throw new TypeError("The header of the model file is not an object; the file is damaged.");
    }
    if (header.format !== MODEL_FORMAT) {
        throw new Error(`This model file has format ${String(header.format)}; this version of GradWeaver reads format ${MODEL_FORMAT}.`);
    }
    defineGraphDTypes(header.graph);
    if (header.training !== undefined) {
        const { step, epoch } = header.training ?? {};
        if (!Number.isInteger(step) || step < 0 || !Number.isInteger(epoch) || epoch < 0) {
            throw new TypeError("The model file is damaged: its training counters are not counts.");
        }
    }
    if (!Array.isArray(header.variables)) {
        throw new TypeError("The model file is damaged: it has no list of variables.");
    }
    const seen = new Set();
    let offset = 0;
    for (const entry of header.variables) {
        const { name, role, dtype, shape } = entry ?? {};
        const where = `The model file is damaged: variable "${String(name)}"`;
        if (typeof name !== "string" || name === "" || !ROLES.has(role) || seen.has(`${role}:${name}`)) {
            throw new TypeError(`${where} has no name, an unknown role, or appears twice.`);
        }
        seen.add(`${role}:${name}`);
        if (typeof dtype !== "string" || !hasDType(dtype)) {
            throw new TypeError(`${where} has an unknown dtype, ${String(dtype)}.`);
        }
        try {
            validateShape(shape);
        } catch (error) {
            throw new TypeError(`${where} has an invalid shape.`, { "cause": error });
        }
        if (entry.offset !== offset || entry.byteLength !== byteLengthOf(dtype, sizeOf(shape))) {
            throw new RangeError(`${where} does not take the bytes its dtype and shape need, where they belong.`);
        }
        offset += entry.byteLength;
    }
}

/**
 * Opens a model file. Resolves to { header, read, close }:
 * - header:  the checked header
 * - read():  resolves to the values of every variable: Map `${role}:${name}` -> values in the
 *            typed array of the entry's dtype. A file that ends early, or goes on after its last
 *            variable, is an error.
 * - close(): gives the source up, for a caller that stops before read()
 * The source is given up when anything fails.
 */
export async function openModelFile(source) {
    requireLittleEndian();
    const reader = byteReader(source);
    try {
        const start = await reader.read(MAGIC.length + 4, "its first bytes");
        if (!MAGIC.every((byte, index) => start[index] === byte)) {
            throw new TypeError("This is not a GradWeaver model file: it does not start with \"GWMODEL\".");
        }
        const length = new DataView(start.buffer).getUint32(MAGIC.length, true);
        if (length > HEADER_LIMIT) {
            throw new RangeError(`The model file is damaged: its header would be ${length} bytes long.`);
        }
        const text = await reader.read(length, "its header");
        let header;
        try {
            header = JSON.parse(new TextDecoder("utf-8", { "fatal": true }).decode(text));
        } catch (error) {
            throw new TypeError("The model file is damaged: its header is not JSON.", { "cause": error });
        }
        checkHeader(header);
        return {
            header,
            async read() {
                try {
                    const values = new Map();
                    for (const { name, role, dtype, shape, byteLength } of header.variables) {
                        const bytes = await reader.read(byteLength, `the values of variable "${name}"`);
                        values.set(`${role}:${name}`, decodeValues(bytes, dtype, sizeOf(shape)));
                    }
                    if (!(await reader.atEnd())) {
                        throw new RangeError("The model file is damaged: it goes on after its last variable.");
                    }
                    return values;
                } catch (error) {
                    reader.cancel();
                    throw error;
                }
            },
            close: () => reader.cancel()
        };
    } catch (error) {
        reader.cancel();
        throw error;
    }
}
