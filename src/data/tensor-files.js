// gw.data.readTensors(): the tensors of a file onto the host, with no model, from any format read
// so far, told from its first bytes (../model/formats.js) or named by `format`: a safetensors file's
// tensors by key, with its __metadata__; a PyTorch file's (torch.save's) state dict by key, a
// checkpoint's chosen by `key`; an ONNX file's initializers by name; a GradWeaver model file's
// weights by variable name. And
// gw.data.readSafetensors(), which is readTensors() of a safetensors file. Each format that the
// model formats plan adds gets its reader here.

import { requireOptions } from "../core/options.js";
import { Tensor } from "../core/tensor/index.js";
import { byteReader } from "../formats/byte-reader.js";
import { openModelFile } from "../model/file/index.js";
import { chooseFormat, FIRST_BYTES } from "../model/formats.js";
import { openTensorFile, randomSource } from "../model/import-model.js";
import { formats } from "../formats/load.js";
import { kerasTensors } from "../model/keras/import-weights.js";
import { openNumpy } from "../model/npy/index.js";

const READS = ["gradweaver", "safetensors", "pytorch", "sharded", "onnx", "keras", "hdf5", "npy", "npz"];

// The `names` option: which keys to read, as a function of the key.
function wantedOf(names, keys, caller) {
    if (names === undefined) {
        return () => true;
    }
    if (typeof names === "function") {
        return (key) => names(key) === true;
    }
    if (!Array.isArray(names) || !names.every((name) => typeof name === "string")) {
        throw new TypeError(`${caller}: "names" must be a function of a key that returns true for those to read, or an array of keys.`);
    }
    const missing = names.filter((name) => !keys.has(name));
    if (missing.length > 0) {
        throw new Error(`${caller}: the file has no tensor ${missing.map((name) => `"${name}"`).join(", ")}.`);
    }
    const wanted = new Set(names);
    return (key) => wanted.has(key);
}

// An open file as readTensors() reads it: { keys, read(wanted, take), metadata, skipped, close },
// its tensors by the keys readTensors() gives them, take(key, { dtype, shape, values }).
async function tensorsOf(source, reader, format, { key, files, caller }) {
    if (format === "npy") {
        const random = randomSource(source, reader);
        const file = await openNumpy(random === reader ? await reader.rest(2 ** 31, "whole") : random, "npy");
        return { "keys": file.entries.map((entry) => entry.key), "read": file.read, "metadata": file.metadata, "skipped": [], "close": file.close };
    }
    if (format === "keras" || format === "hdf5") {
        const random = randomSource(source, reader);
        if (random !== reader) {
            reader.cancel();
        }
        return kerasTensors(random, format, (await formats()).openHdf5);
    }
    if (format !== "gradweaver") {
        const file = await openTensorFile(source, reader, format, { key, files, caller });
        return { "keys": file.entries.map((entry) => entry.key), "read": file.read, "metadata": file.metadata, "skipped": file.skipped, "close": file.close };
    }
    if (key !== undefined || files !== undefined) {
        throw new TypeError(`${caller}: "key" and "files" are for PyTorch files and sharded checkpoints, and this is a GradWeaver model file.`);
    }
    // A model file's weights by name; a checkpoint's master where it holds no weight of that name
    // (a scaled weight's), its optimizer state left out.
    const file = await openModelFile(reader);
    const weights = new Set(file.header.variables.filter(({ role }) => role === "weight").map(({ name }) => name));
    const entries = new Map(file.header.variables
        .filter(({ role, name }) => role === "weight" || (role === "master" && !weights.has(name)))
        .map((entry) => [`${entry.role}:${entry.name}`, entry]));
    return {
        "keys": [...entries.values()].map(({ name }) => name),
        "read": (wanted, take) => file.read((key, values) => {
            const { name, dtype, shape } = entries.get(key);
            return take(name, { dtype, shape, values });
        }, (key) => entries.has(key) && wanted(entries.get(key).name)),
        "metadata": {},
        "close": file.close
    };
}

/**
 * Reads tensors of a file onto the host (see gw.data.readTensors()): resolves to
 * { tensors, metadata, skipped }, tensors by key, which the caller frees. Made once all are read,
 * so that a read that fails leaves no tensor behind.
 * - options.names:  which to read, a function of the key or an array of keys. Default: all.
 * - options.format: "gradweaver", "safetensors" or "pytorch". Default: told from the file's first
 *                   bytes.
 * - options.key:    of a PyTorch checkpoint, the state dict to read (../model/torch-file/).
 * - options.files:  of a sharded checkpoint's index, (name) => the source of a shard (../model/shards.js).
 */
export async function readTensors(source, options = {}) {
    const caller = "readTensors()";
    const { names, format, key, files } = requireOptions(options, ["names", "format", "key", "files"], `The options of ${caller}`);
    const reader = byteReader(source, format === "safetensors" ? "safetensors file" : (format === "gradweaver" ? "model file" : "file of tensors"));
    let file;
    try {
        // Its first bytes are looked at only to tell its format.
        const start = format === undefined ? await reader.peek(FIRST_BYTES) : new Uint8Array(0);
        if (start.length < 9 && format === undefined) {
            throw new RangeError("The file of tensors ends in its first bytes; it is truncated.");
        }
        file = await tensorsOf(source, reader, chooseFormat(start, format, { caller, "reads": READS }), { key, files, caller });
    } catch (error) {
        reader.cancel();
        throw error;
    }
    let wanted;
    try {
        wanted = wantedOf(names, new Set(file.keys), caller);
    } catch (error) {
        file.close();
        throw error;
    }
    const read = new Map();
    await file.read(wanted, (key, tensor) => {
        read.set(key, tensor);
    });
    const tensors = Object.fromEntries([...read].map(([key, { dtype, shape, values }]) => [key, new Tensor(values, shape, { dtype })]));
    return { tensors, "metadata": file.metadata, "skipped": file.skipped ?? [] };
}

/** gw.data.readSafetensors(): readTensors() of a safetensors file. */
export async function readSafetensors(source, options = {}) {
    const { names, format } = requireOptions(options, ["names", "format"], "The options of readSafetensors()");
    if (format !== undefined && format !== "safetensors") {
        throw new TypeError("readSafetensors(): \"format\" can only be \"safetensors\"; readTensors() reads the other formats.");
    }
    return readTensors(source, { names, "format": "safetensors" }, "readSafetensors()");
}
