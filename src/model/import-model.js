// What gw.model.import() and Model.importWeights() read, told from the file's first bytes or named
// by `format` (formats.js), and the reader of each: a GradWeaver model file (load.js), or for
// weights a safetensors file or a PyTorch file too (import/, torch-file/). Each format the plan of
// model formats adds gets its reader here.

import { byteReader } from "./file/byte-reader.js";
import { isBlob } from "./file/part-reader.js";
import { openModelFile } from "./file/index.js";
import { chooseFormat, FIRST_BYTES } from "./formats.js";
import { importSafetensorsWeights, importWeightsOptions } from "./import/index.js";
import { importModelFileWeights, readModel } from "./load.js";
import { openSafetensors } from "./safetensors/index.js";
import { openSharded } from "./shards.js";
import { openTorchFile } from "./torch-file/index.js";

/**
 * The source a format read at any offset is given (a zip's, by its directory): a Uint8Array or a
 * Blob itself, else the byte reader that looked at its first bytes (the stream is read whole).
 */
export const randomSource = (source, reader) => (source instanceof Uint8Array || isBlob(source) ? source : reader);

// A reader of `source` and the format it is read as: { reader, format }, the first bytes looked at
// only where `format` is not given. The source is given up when the format is refused.
async function opened(source, kind, format, choice) {
    const reader = byteReader(source, kind);
    try {
        const start = format === undefined ? await reader.peek(FIRST_BYTES) : new Uint8Array(0);
        if (start.length < 9 && format === undefined) {
            throw new RangeError(`The ${kind} ends in its first bytes; it is truncated.`);
        }
        return { reader, "format": chooseFormat(start, format, choice) };
    } catch (error) {
        reader.cancel();
        throw error;
    }
}

/**
 * Opens a file of tensors of a format told already (`format`: "safetensors", "pytorch" or
 * "sharded", `reader` the byte reader that told it): the open file of openSafetensors(),
 * openTorchFile() or openSharded(), whose shards are opened so too. `key` chooses a PyTorch
 * checkpoint's state dict, `files` gives a sharded checkpoint's shards, `caller` names the function.
 */
export async function openTensorFile(source, reader, format, { key, files, caller }) {
    if (format === "sharded") {
        const openShard = async (shard, name) => {
            const opening = await opened(shard, `shard "${name}"`, undefined, { caller, "reads": ["safetensors", "pytorch"] });
            return openTensorFile(shard, opening.reader, opening.format, { key, caller });
        };
        return openSharded(reader, { files, openShard, caller });
    }
    if (files !== undefined) {
        reader.cancel();
        throw new TypeError(`${caller}: "files" gives the shards of a sharded checkpoint's index, and this is not one.`);
    }
    if (format === "pytorch") {
        return openTorchFile(randomSource(source, reader), { key });
    }
    if (key !== undefined) {
        reader.cancel();
        throw new TypeError(`${caller}: "key" chooses the state dict of a PyTorch checkpoint, and this is not a PyTorch file.`);
    }
    return openSafetensors(reader);
}

/**
 * Reads a whole model for model.import(): resolves to what buildModel() returns, with `incoming`
 * (the values, read once the model's variables exist) and `training`, as readModel() gives them.
 * A GradWeaver model file is the one format that holds a whole model so far; options.format may
 * name it.
 */
export async function readImported(source, options, { parallel = false, accumulate } = {}) {
    const { format, ...training } = options;
    const { reader } = await opened(source, "model file", format, {
        "caller": "model.import()",
        "reads": ["gradweaver"],
        "others": {
            "safetensors": "it holds weights, which Model.importWeights() reads into a model made with model.create().",
            "pytorch": "it holds weights, which Model.importWeights() reads into a model made with model.create().",
            "sharded": "it holds weights, which Model.importWeights() reads into a model made with model.create()."
        }
    });
    return readModel(reader, training, { parallel, accumulate });
}

/**
 * Copies the weights of a file into a model (see Model.importWeights()): `built` is what
 * model/build made of the model, `store` the store of its variables, and `options` those of
 * importWeights(). A GradWeaver model file or a safetensors file, told by its first bytes or by
 * options.format.
 */
export async function importWeights(built, store, source, options) {
    const { strict, layout, names, format, key, files } = importWeightsOptions(options);
    const caller = "importWeights()";
    const opening = await opened(source, "file of weights", format, { caller, "reads": ["gradweaver", "safetensors", "pytorch", "sharded"] });
    const { reader } = opening;
    if (opening.format === "gradweaver") {
        if (layout !== undefined || names !== undefined || key !== undefined || files !== undefined) {
            reader.cancel();
            throw new TypeError("importWeights(): \"layout\", \"names\", \"key\" and \"files\" are for safetensors and PyTorch files, and this is a GradWeaver model file.");
        }
        return importModelFileWeights(built, store, await openModelFile(reader), strict);
    }
    const file = await openTensorFile(source, reader, opening.format, { key, files, caller });
    return importSafetensorsWeights(built, store, file, { strict, layout, names });
}
