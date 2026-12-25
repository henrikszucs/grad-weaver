// NumPy's .npy (a codec that knows nothing of models): its magic, version (1.0 to 3.0), and header,
// a Python dict literal of 'descr', 'fortran_order' and 'shape', read by a small parser of that
// literal (strings, True and False, tuples of whole numbers), never evaluated; the values of its
// descr (integers and floats of each width, either byte order, booleans), a Fortran-ordered array
// transposed to C order. And writing one, version 1.0, its header padded to 64 bytes, as NumPy does.

import { half } from "./half.js";
import { damagedFile, STRUCTURE_LIMIT } from "./limits.js";

const KIND = "NumPy .npy file";
const MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];

// NumPy's kinds and sizes -> our dtypes; 8-byte integers come as BigInts, read by the caller.
const DESCRS = {
    "f2": "float16", "f4": "float32", "f8": "float64", "i1": "int8", "u1": "uint8", "i2": "int16", "u2": "uint16",
    "i4": "int32", "u4": "uint32", "i8": "int64", "u8": "uint64", "b1": "bool"
};
const OURS = Object.fromEntries(Object.entries(DESCRS).filter(([, dtype]) => !dtype.endsWith("64") || dtype === "float64").map(([descr, dtype]) => [dtype, descr]));

/** Whether bytes start as a .npy file does. */
export const isNpy = (bytes) => MAGIC.every((byte, index) => bytes[index] === byte);

// The header's dict literal: { descr, fortran_order, shape }, of Python's syntax.
function parseHeader(text) {
    let at = 0;
    const fail = () => damagedFile(KIND, `its header is not the dict NumPy writes (${JSON.stringify(text.slice(0, 80))})`);
    const space = () => {
        while (/\s/.test(text[at] ?? "")) {
            at++;
        }
    };
    const value = () => {
        space();
        const quote = text[at];
        if (quote === "'" || quote === "\"") {
            const end = text.indexOf(quote, at + 1);
            if (end < 0) {
                throw fail();
            }
            const result = text.slice(at + 1, end);
            at = end + 1;
            return result;
        }
        if (text[at] === "(") {
            at++;
            const items = [];
            for (space(); text[at] !== ")"; space()) {
                const match = /^\d+/.exec(text.slice(at));
                if (match === null) {
                    throw fail();
                }
                items.push(Number(match[0]));
                at += match[0].length;
                space();
                if (text[at] === ",") {
                    at++;
                }
            }
            at++;
            return items;
        }
        for (const [word, result] of [["True", true], ["False", false]]) {
            if (text.startsWith(word, at)) {
                at += word.length;
                return result;
            }
        }
        throw fail();
    };
    space();
    if (text[at++] !== "{") {
        throw fail();
    }
    const dict = {};
    for (space(); text[at] !== "}"; space()) {
        const key = value();
        space();
        if (text[at++] !== ":") {
            throw fail();
        }
        dict[key] = value();
        space();
        if (text[at] === ",") {
            at++;
        }
        if (at >= text.length) {
            throw fail();
        }
    }
    if (typeof dict.descr !== "string" || typeof dict.fortran_order !== "boolean" || !Array.isArray(dict.shape)) {
        throw fail();
    }
    return dict;
}

/**
 * Reads the .npy file in `bytes`: { dtype, shape, values } (values in the typed array of the dtype;
 * int64 and uint64 in BigInt64Array and BigUint64Array, float16 decoded to a Float32Array).
 */
export function readNpy(bytes) {
    if (!isNpy(bytes) || bytes.length < 10) {
        throw damagedFile(KIND, "it does not start with NumPy's magic");
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const major = bytes[6];
    const start = major === 1 ? 10 : 12;
    if (bytes.length < start) {
        throw damagedFile(KIND, "it ends in the length of its header", RangeError);
    }
    const length = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
    if (length > STRUCTURE_LIMIT || start + length > bytes.length) {
        throw damagedFile(KIND, "its header goes past its end", RangeError);
    }
    const { descr, fortran_order: fortran, shape } = parseHeader(new TextDecoder(major === 3 ? "utf-8" : "latin1").decode(bytes.subarray(start, start + length)));
    const order = descr[0];
    const dtype = Object.hasOwn(DESCRS, descr.slice(1)) ? DESCRS[descr.slice(1)] : undefined;
    if (shape.some((size) => !Number.isSafeInteger(size) || size < 0)) {
        throw damagedFile(KIND, `its shape is [${shape.join(", ")}]`, RangeError);
    }
    if (dtype === undefined || !["<", ">", "|", "="].includes(order)) {
        throw new TypeError(`The ${KIND} holds values of NumPy's dtype "${descr}", which is not read.`);
    }
    const width = Number(descr.slice(2));
    const count = shape.reduce((product, size) => product * size, 1);
    const offset = start + length;
    if (offset + count * width > bytes.length) {
        throw damagedFile(KIND, `its values take ${count * width} bytes, and it has ${bytes.length - offset}`, RangeError);
    }
    const big = order === ">";
    const read = {
        "float16": (at) => half(view.getUint16(at, !big)), "float32": (at) => view.getFloat32(at, !big), "float64": (at) => view.getFloat64(at, !big),
        "int8": (at) => view.getInt8(at), "uint8": (at) => view.getUint8(at), "int16": (at) => view.getInt16(at, !big), "uint16": (at) => view.getUint16(at, !big),
        "int32": (at) => view.getInt32(at, !big), "uint32": (at) => view.getUint32(at, !big), "int64": (at) => view.getBigInt64(at, !big),
        "uint64": (at) => view.getBigUint64(at, !big), "bool": (at) => (view.getUint8(at) ? 1 : 0)
    }[dtype];
    const Type = { "float16": Float32Array, "float32": Float32Array, "float64": Float64Array, "int8": Int8Array, "uint8": Uint8Array, "int16": Int16Array, "uint16": Uint16Array, "int32": Int32Array, "uint32": Uint32Array, "int64": BigInt64Array, "uint64": BigUint64Array, "bool": Uint8Array }[dtype];
    const values = new Type(count);
    // Fortran order: the first axis varies fastest; element i of C order is read where it is.
    const strides = shape.map((_, axis) => (fortran ? shape.slice(0, axis) : shape.slice(axis + 1)).reduce((product, size) => product * size, 1));
    const index = new Array(shape.length).fill(0);
    for (let position = 0; position < count; position++) {
        values[position] = read(offset + index.reduce((sum, each, axis) => sum + each * strides[axis], 0) * width);
        for (let axis = shape.length - 1; axis >= 0 && ++index[axis] === shape[axis]; axis--) {
            index[axis] = 0;
        }
    }
    return { dtype, shape, values };
}

/** NumPy's descr of a dtype of ours, or undefined where NumPy has none (bfloat16, fp8, int4). */
export const descrOf = (dtype) => (OURS[dtype] === undefined ? undefined : `${dtype === "bool" || dtype.endsWith("int8") ? "|" : "<"}${OURS[dtype]}`);

/** The bytes of a .npy file of `data` (the values' little-endian bytes) of `dtype` and `shape`, version 1.0, C order. */
export function writeNpy(dtype, shape, data) {
    const descr = descrOf(dtype);
    if (descr === undefined) {
        throw new TypeError(`A .npy file has no dtype for ${dtype}.`);
    }
    const dims = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(", ")})`;
    let header = `{'descr': '${descr}', 'fortran_order': False, 'shape': ${dims}, }`;
    header += " ".repeat((64 - ((10 + header.length + 1) % 64)) % 64) + "\n";
    const bytes = new Uint8Array(10 + header.length + data.length);
    bytes.set([...MAGIC, 1, 0, header.length & 0xff, header.length >> 8]);
    bytes.set(new TextEncoder().encode(header), 10);
    bytes.set(data, 10 + header.length);
    return bytes;
}
