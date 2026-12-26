// Reads a model file (see format.js) from a stream: checks its header before anything is
// allocated for it, then reads the values of its variables one after another, handing each over
// as it is read.

import { hasDType } from "../../core/dtype/index.js";
import { defineGraphDTypes } from "../../core/graph/codebooks.js";
import { sizeOf, validateShape } from "../../core/graph/shape.js";
import { byteReader } from "../../formats/byte-reader.js";
import { byteLengthOf, damaged, decodeValues, formatFor, MAGIC, MODEL_FORMAT, requireLittleEndian, ROLES } from "./format.js";

// A header beyond this is not a header: the file is damaged, or not a model file.
const HEADER_LIMIT = 256 * 1024 * 1024;

// Checks a header that came from a file, and makes its codebook dtypes known.
function checkHeader(header) {
    if (header === null || typeof header !== "object" || Array.isArray(header)) {
        throw new TypeError("The header of the model file is not an object; the file is damaged.");
    }
    if (!Number.isInteger(header.format) || header.format < 1 || header.format > MODEL_FORMAT) {
        throw new Error(`This model file has format ${String(header.format)}; this version of GradWeaver reads formats 1 to ${MODEL_FORMAT}.`);
    }
    const fits = formatFor(header);
    if (header.format !== fits) {
        if (header.format === 5 || fits === 5) {
            throw damaged(`it is of format ${header.format}, ${header.format === 5 ? "but its decoding pass holds no inputs, which only it holds" : "which holds no decoding pass of held inputs, but has one"}`);
        }
        if (header.format >= 3 && fits >= 3) {
            throw damaged(`it is of format ${header.format}, ${fits === 4 ? "which holds no phase's \"every\", but has one" : "but has no phase's \"every\", which only it holds"}`);
        }
        if (header.format >= 3 || fits >= 3) {
            throw damaged(`it is of format ${header.format}, ${header.format >= 3 ? "but has no phases, which only it holds" : "which holds no phases, but has some"}`);
        }
        throw damaged(`it is of format ${header.format}, ${header.format === 1 ? "which holds no predictions, but has some" : "but has no predictions, which only it holds"}`);
    }
    defineGraphDTypes(header.graph);
    if (header.training !== undefined) {
        const { step, epoch, rateScale = 1 } = header.training ?? {};
        if (!Number.isInteger(step) || step < 0 || !Number.isInteger(epoch) || epoch < 0) {
            throw damaged("its training counters are not counts");
        }
        if (!Number.isFinite(rateScale) || rateScale < 0 || rateScale > 1) {
            throw damaged("the scale of its learning rate is not from 0 to 1");
        }
    }
    if (!Array.isArray(header.variables)) {
        throw damaged("it has no list of variables");
    }
    const seen = new Set();
    let offset = 0;
    for (const entry of header.variables) {
        const { name, role, dtype, shape } = entry ?? {};
        const where = `variable "${String(name)}"`;
        if (typeof name !== "string" || name === "" || !ROLES.has(role) || seen.has(`${role}:${name}`)) {
            throw damaged(`${where} has no name, an unknown role, or appears twice`);
        }
        seen.add(`${role}:${name}`);
        if (typeof dtype !== "string" || !hasDType(dtype)) {
            throw damaged(`${where} has an unknown dtype, ${String(dtype)}`);
        }
        try {
            validateShape(shape);
        } catch (error) {
            throw damaged(`${where} has an invalid shape`, TypeError, { "cause": error });
        }
        if (entry.offset !== offset || entry.byteLength !== byteLengthOf(dtype, sizeOf(shape))) {
            throw damaged(`${where} does not take the bytes its dtype and shape need, where they belong`, RangeError);
        }
        offset += entry.byteLength;
    }
}

/**
 * Opens a model file: a Uint8Array, a ReadableStream or an async iterable of Uint8Arrays, or a
 * reader of one already started (byteReader() of byte-reader.js). Resolves to
 * { header, read, close }:
 * - header:  the checked header
 * - read(take, wanted): reads the variables in the order of the file, and for each whose key
 *            (`${role}:${name}`) wanted(key) is true for (default: every one) awaits
 *            take(key, values), values in the typed array of the entry's dtype; passes over the
 *            others without keeping them. Resolves once all are read. A file that ends early, or
 *            goes on after its last variable, is an error.
 * - close(): gives the source up, for a caller that stops before read()
 * The source is given up when anything fails.
 */
export async function openModelFile(source) {
    requireLittleEndian();
    const reader = typeof source?.skip === "function" ? source.named("model file") : byteReader(source);
    try {
        const start = await reader.read(MAGIC.length + 4, "its first bytes");
        if (!MAGIC.every((byte, index) => start[index] === byte)) {
            throw new TypeError("This is not a GradWeaver model file: it does not start with \"GWMODEL\".");
        }
        const length = new DataView(start.buffer).getUint32(MAGIC.length, true);
        if (length > HEADER_LIMIT) {
            throw damaged(`its header would be ${length} bytes long`, RangeError);
        }
        const text = await reader.read(length, "its header");
        let header;
        try {
            header = JSON.parse(new TextDecoder("utf-8", { "fatal": true }).decode(text));
        } catch (error) {
            throw damaged("its header is not JSON", TypeError, { "cause": error });
        }
        checkHeader(header);
        return {
            header,
            async read(take, wanted = () => true) {
                try {
                    for (const { name, role, dtype, shape, byteLength } of header.variables) {
                        const what = `the values of variable "${name}"`;
                        const key = `${role}:${name}`;
                        if (!wanted(key)) {
                            await reader.skip(byteLength, what);
                            continue;
                        }
                        await take(key, decodeValues(await reader.read(byteLength, what), dtype, sizeOf(shape)));
                    }
                    if (!(await reader.atEnd())) {
                        throw damaged("it goes on after its last variable", RangeError);
                    }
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
