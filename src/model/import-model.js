// What gw.model.import() and Model.importWeights() read, told from the file's first bytes or named
// by `format` (formats.js), and the reader of each: a GradWeaver model file (load.js) or an ONNX
// file (onnx/import/) as a whole model, and for weights a safetensors file, a PyTorch file or an
// ONNX file's initializers too (import/, torch-file/). Each format the plan of model formats adds
// gets its reader here.

import { BUFFER_LIMIT } from "../formats/limits.js";
import { formats } from "../formats/load.js";
import { checkImportOptions, rebuildModel } from "./build/index.js";
import { byteReader } from "../formats/byte-reader.js";
import { isBlob } from "../formats/part-reader.js";
import { openModelFile } from "./file/index.js";
import { chooseFormat, FIRST_BYTES } from "./formats.js";
import { importSafetensorsWeights, importWeightsOptions } from "./import/index.js";
import { importModelFileWeights, readModel } from "./load.js";
import { keepNote } from "./notes.js";
import { importOnnx } from "./onnx/import/index.js";
import { openNumpy } from "./npy/index.js";
import { openOnnxTensors } from "./onnx/import/tensor-file.js";
import { importKerasWeights } from "./keras/import-weights.js";
import { readKeras } from "./keras/index.js";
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
 * Opens a file of tensors of a format told already (`format`: "safetensors", "pytorch", "sharded"
 * or "onnx", `reader` the byte reader that told it): the open file of openSafetensors(),
 * openTorchFile(), openSharded() (whose shards are opened so too) or openOnnxTensors(). `key`
 * chooses a PyTorch checkpoint's state dict, `files` gives a sharded checkpoint's shards or an
 * ONNX file's external data, `caller` names the function; `dotted` gives an ONNX file's
 * initializers at "." for each "/".
 */
export async function openTensorFile(source, reader, format, { key, files, caller, dotted = false }) {
    if (format === "sharded") {
        const openShard = async (shard, name) => {
            const opening = await opened(shard, `shard "${name}"`, undefined, { caller, "reads": ["safetensors", "pytorch"] });
            return openTensorFile(shard, opening.reader, opening.format, { key, caller });
        };
        return openSharded(reader, { files, openShard, caller });
    }
    if (format === "npz") {
        const random = randomSource(source, reader);
        if (random !== reader) {
            reader.cancel();
        }
        return openNumpy(random, "npz");
    }
    if (format === "onnx") {
        if (key !== undefined) {
            reader.cancel();
            throw new TypeError(`${caller}: "key" chooses the state dict of a PyTorch checkpoint, and this is an ONNX file.`);
        }
        return openOnnxTensors(await wholeOf(source, reader), { files, dotted });
    }
    if (files !== undefined) {
        reader.cancel();
        throw new TypeError(`${caller}: "files" gives the shards of a sharded checkpoint's index, or an ONNX file's external data, and this is neither.`);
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
    const { format, shapes, trainable, files, channels, outputs, ...training } = options;
    const { reader, "format": found } = await opened(source, "model file", format, {
        "caller": "model.import()",
        "reads": ["gradweaver", "onnx", "keras", "hdf5", "tfjs"],
        "others": {
            "safetensors": "it holds weights, which Model.importWeights() reads into a model made with model.create().",
            "pytorch": "it holds weights, which Model.importWeights() reads into a model made with model.create().",
            "sharded": "it holds weights, which Model.importWeights() reads into a model made with model.create()."
        }
    });
    if (found === "tfjs") {
        if ([shapes, trainable, channels, outputs].some((option) => option !== undefined)) {
            reader.cancel();
            throw new TypeError("model.import(): \"shapes\", \"trainable\", \"channels\" and \"outputs\" are for ONNX files, and this is TensorFlow.js's model.json.");
        }
        return readKeras(await wholeOf(source, reader), training, { parallel, accumulate, "format": "tfjs", files });
    }
    if (found === "keras" || found === "hdf5") {
        if ([shapes, trainable, files, channels, outputs].some((option) => option !== undefined)) {
            reader.cancel();
            throw new TypeError("model.import(): \"shapes\", \"trainable\", \"files\", \"channels\" and \"outputs\" are for ONNX files, and this is a Keras file.");
        }
        // A zip is read by its directory: a Uint8Array or a Blob where its parts are, a stream whole.
        const random = randomSource(source, reader);
        if (random !== reader) {
            reader.cancel();
        }
        return readKeras(random, training, { parallel, accumulate, "format": found });
    }
    if (found === "onnx") {
        return readOnnxModel(await wholeOf(source, reader), training, { shapes, trainable, files, channels, outputs }, { parallel, accumulate });
    }
    if ([shapes, trainable, files, channels, outputs].some((option) => option !== undefined)) {
        reader.cancel();
        throw new TypeError("model.import(): \"shapes\", \"trainable\", \"files\", \"channels\" and \"outputs\" are for ONNX files, and this is a GradWeaver model file.");
    }
    return readModel(reader, training, { parallel, accumulate });
}

// The bytes of a file read whole (an ONNX file is one protobuf message, read out of order): a
// Uint8Array as it is, a Blob or a stream read to its end.
async function wholeOf(source, reader) {
    if (source instanceof Uint8Array) {
        reader.cancel();
        return source;
    }
    if (isBlob(source)) {
        reader.cancel();
        if (source.size > BUFFER_LIMIT) {
            throw new RangeError(`The ONNX file is ${source.size} bytes, past protobuf's 2 GB: its tensors belong in external data, which the option "files" gives.`);
        }
        return new Uint8Array(await source.arrayBuffer());
    }
    return reader.rest(BUFFER_LIMIT, "as protobuf, whose messages are read out of order");
}

// An ONNX model as what buildModel() returns, with `incoming` and `training` as readModel() gives
// them, and the import's notes kept with it.
async function readOnnxModel(bytes, options, onnxOptions, { parallel, accumulate }) {
    const { saved, incoming, notes } = await importOnnx(bytes, onnxOptions);
    const training = checkImportOptions(options, saved.model.outputs.training.length);
    const built = rebuildModel(saved, { ...training, "optimizer": training.optimizer ?? null }, { parallel, accumulate });
    for (const note of notes) {
        keepNote(built, note);
    }
    return Object.assign(built, { incoming, "training": null });
}

/**
 * Copies the weights of a file into a model (see Model.importWeights()): `built` is what
 * model/build made of the model, `store` the store of its variables, and `options` those of
 * importWeights(). A GradWeaver model file or a safetensors file, told by its first bytes or by
 * options.format.
 */
export async function importWeights(built, store, source, options) {
    const { strict, layout, names, format, key, files, conv1d } = importWeightsOptions(options);
    const caller = "importWeights()";
    const opening = await opened(source, "file of weights", format, { caller, "reads": ["gradweaver", "safetensors", "pytorch", "sharded", "onnx", "keras", "hdf5", "npz"] });
    const { reader } = opening;
    if (opening.format === "keras" || opening.format === "hdf5") {
        if ((layout !== undefined && layout !== "keras") || names !== undefined || key !== undefined || files !== undefined) {
            reader.cancel();
            throw new TypeError("importWeights(): a Keras file is read in Keras's layout (\"layout\": \"keras\"), by its layers' names; \"names\", \"key\" and \"files\" are for other files.");
        }
        const random = randomSource(source, reader);
        if (random !== reader) {
            reader.cancel();
        }
        return importKerasWeights(built, store, random, { strict, "format": opening.format, "openHdf5": (await formats()).openHdf5 });
    }
    if (opening.format === "gradweaver") {
        if (layout !== undefined || names !== undefined || key !== undefined || files !== undefined) {
            reader.cancel();
            throw new TypeError("importWeights(): \"layout\", \"names\", \"key\" and \"files\" are for safetensors and PyTorch files, and this is a GradWeaver model file.");
        }
        return importModelFileWeights(built, store, await openModelFile(reader), strict);
    }
    // An ONNX file's initializers at "." for "/", as the layouts but "source" look for them.
    const file = await openTensorFile(source, reader, opening.format, { key, files, caller, "dotted": layout !== "source" });
    return importSafetensorsWeights(built, store, file, { strict, layout, names, conv1d });
}
