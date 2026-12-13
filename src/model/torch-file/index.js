// Reading what torch.save() writes (a zip of `<name>/data.pkl`, the pickled object, and
// `<name>/data/<key>`, each storage's bytes; and `<name>/byteorder`), with no Python and without
// running the pickle: the codecs of src/formats/ (loaded on demand, formats()), the records of
// records.js, the dtypes of dtypes.js. openTorchFile() gives an open file of the shape
// openSafetensors() gives, so that importWeights() and readTensors() take it as they take one.
//
// torch.save writes each entry's sizes after its data (data descriptors), so a stream is read whole
// first (up to 2 GB; a Blob is read where its parts are), by the archive's directory.

import { formats } from "../../formats/load.js";
import { readDType, valuesOf, widthOf } from "../safetensors/dtypes.js";
import { recordsOf } from "./records.js";

const damaged = (what, Type = TypeError) => new Type(`The PyTorch file is damaged: ${what}.`);

// The bytes of `bytes` with each element of `width` bytes reversed: a big-endian file's.
function swapped(bytes, width) {
    const result = new Uint8Array(bytes.length);
    for (let at = 0; at < bytes.length; at += width) {
        for (let index = 0; index < width; index++) {
            result[at + index] = bytes[at + width - 1 - index];
        }
    }
    return result;
}

// The elements of a view of `values` (a storage's, decoded): from `offset`, `shape` by `stride`, in
// row-major order, in an array of their own.
function gather(values, offset, shape, stride) {
    const count = shape.reduce((a, b) => a * b, 1);
    const contiguous = shape.every((_, axis) => shape[axis] === 1 || stride[axis] === shape.slice(axis + 1).reduce((a, b) => a * b, 1));
    if (contiguous || count === 0) {
        return values.slice(offset, offset + count);
    }
    const result = new values.constructor(count);
    const index = new Array(shape.length).fill(0);
    for (let element = 0; element < count; element++) {
        result[element] = values[offset + index.reduce((sum, at, axis) => sum + at * stride[axis], 0)];
        for (let axis = shape.length - 1; axis >= 0 && ++index[axis] === shape[axis]; axis--) {
            index[axis] = 0;
        }
    }
    return result;
}

/**
 * Opens a file torch.save() wrote (a Uint8Array, a Blob, a stream, or a byte reader already
 * started): resolves to { metadata, entries, skipped, read(wanted, take), close }, as
 * openSafetensors() gives (entries [{ key, dtype, shape }], dtype null for a dtype GradWeaver
 * lacks). `key` chooses the state dict of a checkpoint (records.js).
 */
export async function openTorchFile(source, { key } = {}) {
    const codecs = await formats();
    const zip = await codecs.openZip(source, "PyTorch file");
    const pickles = zip.entries.filter(({ name }) => name === "data.pkl" || name.endsWith("/data.pkl"));
    if (pickles.length !== 1) {
        throw damaged(pickles.length === 0 ? "it has no data.pkl" : "it has several data.pkl");
    }
    const prefix = pickles[0].name.slice(0, -"data.pkl".length);
    const order = zip.find(`${prefix}byteorder`);
    const byteOrder = order === null ? "little" : new TextDecoder().decode(await zip.read(order)).trim();
    if (byteOrder !== "little" && byteOrder !== "big") {
        throw damaged(`its byteorder is ${JSON.stringify(byteOrder.slice(0, 20))}`);
    }
    const { value } = codecs.readPickle(await zip.read(pickles[0]));
    const { tensors, skipped } = recordsOf(codecs, damaged).stateDictOf(value, key);
    const entries = [...tensors].map(([name, tensor]) => ({ "key": name, "dtype": tensor.code === null ? null : readDType(tensor.code), "shape": [...tensor.shape] }));
    return {
        "format": "pytorch",
        "metadata": {},
        entries,
        skipped,
        async read(wanted, take) {
            const chosen = [...tensors].filter(([name]) => wanted(name));
            for (const [name, tensor] of chosen) {
                if (tensor.code === null || readDType(tensor.code) === null) {
                    throw new TypeError(`Tensor "${name}" of the PyTorch file is of ${tensor.type}, which GradWeaver does not have.`);
                }
            }
            // A storage at a time, its tensors read from it, so that one storage is held at once.
            const byStorage = new Map();
            for (const [name, tensor] of chosen) {
                byStorage.set(tensor.storage.key, [...byStorage.get(tensor.storage.key) ?? [], [name, tensor]]);
            }
            for (const [storageKey, list] of byStorage) {
                const entry = zip.find(`${prefix}data/${storageKey}`);
                if (entry === null) {
                    throw damaged(`it has no bytes for storage "${storageKey}"`);
                }
                const bytes = await zip.read(entry);
                const decoded = new Map();
                for (const [name, { storage, code, offset, shape, stride }] of list) {
                    const width = widthOf(code);
                    const elements = bytes.length / width;
                    if (bytes.length !== (storage.untyped ? storage.size : storage.size * width) || !Number.isInteger(elements)) {
                        throw damaged(`storage "${storageKey}" does not have the bytes its record says`, RangeError);
                    }
                    const last = offset + shape.reduce((sum, size, axis) => sum + (size - 1) * stride[axis], 0);
                    if (shape.every((size) => size > 0) && last >= elements) {
                        throw damaged(`tensor "${name}" reaches past its storage`, RangeError);
                    }
                    if (!decoded.has(code)) {
                        decoded.set(code, valuesOf(byteOrder === "big" && width > 1 ? swapped(bytes, width) : bytes, code, elements));
                    }
                    const values = decoded.get(code);
                    if (values === undefined) {
                        throw new RangeError(`Tensor "${name}" of the PyTorch file has ${code === "I64" ? "int64" : "uint64"} values beyond ${readDType(code)}, which GradWeaver reads it as.`);
                    }
                    await take(name, { "dtype": readDType(code), "shape": [...shape], "values": gather(values, offset, shape, stride) });
                }
            }
        },
        "close": () => {}
    };
}
