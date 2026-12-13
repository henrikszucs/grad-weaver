// Safetensors files (https://github.com/huggingface/safetensors): the reader (reader.js), the
// writer (writer.js) that the PyTorch export uses, the dtypes of both (dtypes.js), and
// gw.data.readSafetensors(), which reads a file's tensors onto the host. Model.importWeights()
// copies them into a model (../import/).

import { requireOptions } from "../../core/options.js";
import { Tensor } from "../../core/tensor/index.js";
import { openSafetensors } from "./reader.js";

export { damagedSafetensors, openSafetensors } from "./reader.js";
export { writeSafetensors } from "./writer.js";

// The `names` of readSafetensors(): which keys to read, as a function of the key.
function wantedOf(names, keys) {
    if (names === undefined) {
        return () => true;
    }
    if (typeof names === "function") {
        return (key) => names(key) === true;
    }
    if (!Array.isArray(names) || !names.every((name) => typeof name === "string")) {
        throw new TypeError("readSafetensors(): \"names\" must be a function of a key that returns true for those to read, or an array of keys.");
    }
    const missing = names.filter((name) => !keys.has(name));
    if (missing.length > 0) {
        throw new Error(`readSafetensors(): the file has no tensor ${missing.map((name) => `"${name}"`).join(", ")}.`);
    }
    const wanted = new Set(names);
    return (key) => wanted.has(key);
}

/**
 * Reads tensors of a safetensors file onto the host (see gw.data.readSafetensors()): resolves to
 * { tensors, metadata }, tensors by key, which the caller frees. Made once all are read, so that
 * a read that fails leaves no tensor behind.
 * - options.names: which to read, a function of the key or an array of keys. Default: all.
 */
export async function readSafetensors(source, options = {}) {
    const { names } = requireOptions(options, ["names"], "The options of readSafetensors()");
    const file = await openSafetensors(source);
    let wanted;
    try {
        wanted = wantedOf(names, new Set(file.entries.map(({ key }) => key)));
    } catch (error) {
        file.close();
        throw error;
    }
    const read = new Map();
    await file.read(wanted, (key, tensor) => {
        read.set(key, tensor);
    });
    const tensors = Object.fromEntries([...read].map(([key, { dtype, shape, values }]) => [key, new Tensor(values, shape, { dtype })]));
    return { tensors, "metadata": file.metadata };
}
