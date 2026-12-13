// What gw.model.import() and Model.importWeights() read, told from the file's first bytes or named
// by `format` (formats.js), and the reader of each: a GradWeaver model file (load.js), or for
// weights a safetensors file too (import/). Each format the plan of model formats adds gets its
// reader here.

import { byteReader } from "./file/byte-reader.js";
import { openModelFile } from "./file/index.js";
import { chooseFormat, FIRST_BYTES } from "./formats.js";
import { importSafetensorsWeights, importWeightsOptions } from "./import/index.js";
import { importModelFileWeights, readModel } from "./load.js";
import { openSafetensors } from "./safetensors/index.js";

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
        "others": { "safetensors": "it holds weights, which Model.importWeights() reads into a model made with model.create()." }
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
    const { strict, layout, names, format } = importWeightsOptions(options);
    const opening = await opened(source, "file of weights", format, { "caller": "importWeights()", "reads": ["gradweaver", "safetensors"] });
    const { reader } = opening;
    if (opening.format === "gradweaver") {
        if (layout !== undefined || names !== undefined) {
            reader.cancel();
            throw new TypeError("importWeights(): \"layout\" and \"names\" are for safetensors files, and this is a GradWeaver model file.");
        }
        return importModelFileWeights(built, store, await openModelFile(reader), strict);
    }
    return importSafetensorsWeights(built, store, await openSafetensors(reader), { strict, layout, names });
}
