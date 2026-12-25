// Reads a safetensors file (https://github.com/huggingface/safetensors) from a stream: checks its
// header before anything is allocated for it (the tensors' dtypes, shapes and byte ranges, which
// must follow one another from the first byte to the last), then reads the tensors asked for and
// passes over the others.

import { requireLittleEndian } from "../file/format.js";
import { byteReader } from "../../formats/byte-reader.js";
import { readDType, valuesOf, widthOf } from "./dtypes.js";

// A header beyond this is not a header, as the safetensors package has it: the file is damaged,
// or not a safetensors file.
const HEADER_LIMIT = 100_000_000;

/**
 * The error for a safetensors file whose contents are not what they should be: "The safetensors
 * file is damaged: <what>." A TypeError, or `Type` (RangeError for sizes and positions).
 */
export function damagedSafetensors(what, Type = TypeError, options = undefined) {
    return new Type(`The safetensors file is damaged: ${what}.`, options);
}

const isCount = (value) => Number.isSafeInteger(value) && value >= 0;

// The checked entry of tensor `key`: { key, code, shape, begin, end }.
function checkEntry(key, entry) {
    const where = `tensor "${key}"`;
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
        throw damagedSafetensors(`${where} is not described by an object`);
    }
    const { dtype, shape, "data_offsets": offsets } = entry;
    const width = widthOf(dtype);
    if (width === undefined) {
        throw damagedSafetensors(`${where} has an unknown dtype, ${String(dtype)}`);
    }
    if (!Array.isArray(shape) || !shape.every(isCount)) {
        throw damagedSafetensors(`${where} has an invalid shape`);
    }
    if (!Array.isArray(offsets) || offsets.length !== 2 || !offsets.every(isCount) || offsets[0] > offsets[1]) {
        throw damagedSafetensors(`${where} has invalid data_offsets`, RangeError);
    }
    const size = shape.reduce((product, length) => product * length, 1);
    if (!Number.isSafeInteger(size * width) || offsets[1] - offsets[0] !== size * width) {
        throw damagedSafetensors(`${where} does not take the bytes its dtype and shape need`, RangeError);
    }
    return { key, "code": dtype, "dtype": readDType(dtype), "shape": [...shape], "begin": offsets[0], "end": offsets[1] };
}

// Checks a header that came from a file: { metadata, entries }, the entries in the order of their
// bytes.
function checkHeader(header) {
    if (header === null || typeof header !== "object" || Array.isArray(header)) {
        throw damagedSafetensors("its header is not an object");
    }
    const { "__metadata__": metadata = {}, ...described } = header;
    if (metadata === null || typeof metadata !== "object" || Array.isArray(metadata) || !Object.values(metadata).every((value) => typeof value === "string")) {
        throw damagedSafetensors("its __metadata__ is not an object of strings");
    }
    const entries = Object.entries(described).map(([key, entry]) => checkEntry(key, entry)).sort((a, b) => a.begin - b.begin || a.end - b.end);
    let offset = 0;
    for (const { key, begin, end } of entries) {
        if (begin !== offset) {
            throw damagedSafetensors(`the bytes of tensor "${key}" ${begin < offset ? "overlap another's" : "do not follow the last tensor's"}`, RangeError);
        }
        offset = end;
    }
    return { "metadata": { ...metadata }, entries };
}

/**
 * Opens a safetensors file: a Uint8Array, a ReadableStream or an async iterable of Uint8Arrays,
 * or a reader of one already started (byteReader() of ../../formats/byte-reader.js). Resolves to
 * { metadata, entries, read, close }:
 * - metadata: the strings of its __metadata__
 * - entries:  [{ key, code, dtype, shape, begin, end }] in the order of their bytes; `code` is the
 *             file's dtype ("F32"), `dtype` GradWeaver's that its values are read in (int32 for
 *             int64), or null where GradWeaver has none, as the other files' readers give it
 * - read(wanted, take): reads the tensors in the order of their bytes, and for each whose key
 *             wanted(key) is true for awaits take(key, { dtype, shape, values }), values in the
 *             typed array of GradWeaver's dtype; passes over the others without keeping them.
 *             Resolves once all are read. A wanted tensor of a dtype GradWeaver lacks is refused
 *             before anything is read; a file that ends early, or goes on after its last tensor,
 *             is an error.
 * - close():  gives the source up, for a caller that stops before read()
 * The source is given up when anything fails.
 */
export async function openSafetensors(source) {
    requireLittleEndian();
    const reader = typeof source?.skip === "function" ? source.named("safetensors file") : byteReader(source, "safetensors file");
    try {
        const start = await reader.read(8, "its first bytes");
        const length = new DataView(start.buffer).getBigUint64(0, true);
        if (length > BigInt(HEADER_LIMIT)) {
            throw damagedSafetensors(`its header would be ${length} bytes long`, RangeError);
        }
        const text = await reader.read(Number(length), "its header");
        let header;
        try {
            header = JSON.parse(new TextDecoder("utf-8", { "fatal": true }).decode(text));
        } catch (error) {
            throw damagedSafetensors("its header is not JSON", TypeError, { "cause": error });
        }
        const { metadata, entries } = checkHeader(header);
        return {
            metadata,
            entries,
            async read(wanted, take) {
                try {
                    const taken = new Set(entries.filter(({ key }) => wanted(key)));
                    for (const { key, code } of taken) {
                        if (readDType(code) === null) {
                            throw new TypeError(`Tensor "${key}" of the safetensors file has dtype ${code}, which GradWeaver does not have.`);
                        }
                    }
                    for (const entry of entries) {
                        const what = `the bytes of tensor "${entry.key}"`;
                        if (!taken.has(entry)) {
                            await reader.skip(entry.end - entry.begin, what);
                            continue;
                        }
                        const { key, code, shape, begin, end } = entry;
                        const values = valuesOf(await reader.read(end - begin, what), code, (end - begin) / widthOf(code));
                        if (values === undefined) {
                            throw new RangeError(`Tensor "${key}" of the safetensors file has ${code === "I64" ? "int64" : "uint64"} values beyond ${readDType(code)}, which GradWeaver reads it as.`);
                        }
                        await take(key, { "dtype": readDType(code), shape, values });
                    }
                    if (!(await reader.atEnd())) {
                        throw damagedSafetensors("it goes on after its last tensor", RangeError);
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
