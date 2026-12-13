// The formats of the files that gw.model.import(), Model.importWeights() and gw.data.readTensors()
// read, told from a file's first bytes: a GradWeaver model file by its magic, a safetensors file by
// the length of its header and its "{", a PyTorch file (torch.save's zip) by the name of its first
// entry, which ends in "data.pkl" or lies under "data/" (TorchScript's), or by the pickled magic
// number of the format before PyTorch 1.6, the index of a sharded checkpoint by its "weight_map",
// TensorFlow.js's model.json by its "modelTopology", NumPy's .npy by its magic and an .npz by its
// zip's first entry (a .npy), a Keras file by its zip's first entry, an HDF5 file (Keras's
// weights) by its signature, an ONNX file by how its ModelProto starts (it has no magic). The
// `format` option names one instead. A file of a format a function does not read is refused naming
// it; a file of none, with what its first bytes look like. Each format gets its test here.

import { MAGIC } from "./file/index.js";
import { looksLikeOnnx } from "./onnx/import/read.js";
import { looksLikeTfjs } from "./tfjs/read.js";

/** How many bytes formatOf() looks at: a zip's first local header, with its name. */
export const FIRST_BYTES = 1024;

const NAMES = { "gradweaver": "a GradWeaver model file", "safetensors": "a safetensors file", "pytorch": "a PyTorch file", "sharded": "the index of a sharded checkpoint", "onnx": "an ONNX file", "keras": "a Keras file", "hdf5": "an HDF5 file (Keras's .weights.h5 or .h5)", "tfjs": "TensorFlow.js's model.json", "npy": "a NumPy .npy file", "npz": "a NumPy .npz file" };

const startsWith = (bytes, signature) => signature.every((byte, index) => bytes[index] === byte);

// The name of a zip's first entry, from its local header, or null.
function firstEntryName(bytes) {
    if (bytes.length < 30 || !startsWith(bytes, [0x50, 0x4b, 0x03, 0x04])) {
        return null;
    }
    const length = bytes[26] | (bytes[27] << 8);
    return bytes.length < 30 + length ? null : new TextDecoder().decode(bytes.subarray(30, 30 + length));
}

/** The format of a file by its first bytes (FIRST_BYTES of them, or all it has): a name, or null. */
export function formatOf(bytes) {
    if (bytes.length >= MAGIC.length && startsWith(bytes, MAGIC)) {
        return "gradweaver";
    }
    // The index of a sharded checkpoint: JSON with a weight_map (Hugging Face's *.index.json).
    const text = new TextDecoder("utf-8", { "fatal": false }).decode(bytes);
    if (/^\s*\{/.test(text) && text.includes("\"weight_map\"")) {
        return "sharded";
    }
    // TensorFlow.js's model.json: JSON with its modelTopology.
    if (looksLikeTfjs(text)) {
        return "tfjs";
    }
    // Safetensors: an 8-byte length, then a JSON header that starts with "{".
    if (bytes.length >= 9 && bytes[8] === 0x7b) {
        return "safetensors";
    }
    const entry = firstEntryName(bytes);
    // NumPy: a .npy by its magic, an .npz (a zip of .npy files) by its first entry.
    if (startsWith(bytes, [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59])) {
        return "npy";
    }
    if (entry !== null && entry.endsWith(".npy")) {
        return "npz";
    }
    // A .keras file: a zip of metadata.json, config.json and model.weights.h5 (Keras 3 writes them in that order).
    if (entry !== null && /^(metadata\.json|config\.json|model\.weights\.h5)$/.test(entry)) {
        return "keras";
    }
    if (entry !== null && /(^|\/)(data\.pkl|version|data\/[^/]*|\.format_version)$/.test(entry)) {
        return "pytorch";
    }
    // The format before PyTorch 1.6: a pickle of its magic number, 0x1950a86a20f9469cfc6c.
    if (startsWith(bytes, [0x80, 0x02, 0x8a, 0x0a, 0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19])) {
        return "pytorch";
    }
    // HDF5: Keras's .weights.h5 and legacy .h5 (its superblock at 0; one after a user block is not looked for).
    if (startsWith(bytes, [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a])) {
        return "hdf5";
    }
    return looksLikeOnnx(bytes) ? "onnx" : null;
}

// What a file of no format read here looks like, from its first bytes.
function lookOf(bytes) {
    const text = String.fromCharCode(...bytes);
    if (startsWith(bytes, [0x50, 0x4b, 0x03, 0x04])) {
        return "a zip archive of none of them";
    }
    if (bytes[0] === 0x80 && bytes[1] >= 2 && bytes[1] <= 5) {
        return "a Python pickle (as PyTorch's files before version 1.6 are)";
    }
    if (/^\s*[{[]/.test(text)) {
        return "JSON (as TensorFlow.js's model.json is)";
    }
    const hex = Array.from(bytes.subarray(0, 8), (byte) => byte.toString(16).padStart(2, "0")).join(" ");
    return `none of them: its first bytes are ${hex}`;
}

// A list in words: "a, b or c".
const inWords = (items) => (items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} or ${items.at(-1)}`);

/**
 * The format a file is read as: `format` where given (one of `reads`), else the one its first bytes
 * tell (`bytes`), which must be one of `reads`. `caller` names the function for the messages,
 * `others` says where a file of a format it does not read goes, by format.
 */
export function chooseFormat(bytes, format, { caller, reads, others = {} }) {
    if (format !== undefined) {
        if (!reads.includes(format)) {
            throw new TypeError(`${caller}: "format" must be ${inWords(reads.map((name) => `"${name}"`))}.`);
        }
        return format;
    }
    const found = formatOf(bytes);
    if (found !== null && reads.includes(found)) {
        return found;
    }
    if (found !== null) {
        throw new TypeError(`${caller} reads ${inWords(reads.map((name) => NAMES[name]))}, and this is ${NAMES[found]}${others[found] ? `: ${others[found]}` : "."}`);
    }
    throw new TypeError(`${caller} reads ${inWords(reads.map((name) => NAMES[name]))}, and this is ${lookOf(bytes)}.`);
}
