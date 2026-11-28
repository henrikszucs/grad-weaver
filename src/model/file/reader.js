// Reads a model file (see format.js) from a stream: checks its header before anything is
// allocated for it, then reads the values of its variables.

import { hasDType } from "../../core/dtype/index.js";
import { defineGraphDTypes } from "../../core/graph/codebooks.js";
import { sizeOf, validateShape } from "../../core/graph/shape.js";
import { byteReader } from "./byte-reader.js";
import { byteLengthOf, decodeValues, MAGIC, MODEL_FORMAT, requireLittleEndian, ROLES } from "./format.js";

// A header beyond this is not a header: the file is damaged, or not a model file.
const HEADER_LIMIT = 256 * 1024 * 1024;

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
