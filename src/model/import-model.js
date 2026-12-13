// What gw.model.import() and Model.importWeights() read, told from the file's first bytes, and
// the reader of each: a GradWeaver model file (load.js), or for weights a safetensors file too
// (import/). Each format the plan of model formats adds gets its reader here.

import { byteReader } from "./file/byte-reader.js";
import { MAGIC, openModelFile } from "./file/index.js";
import { importSafetensorsWeights, importWeightsOptions } from "./import/index.js";
import { importModelFileWeights, readModel } from "./load.js";
import { openSafetensors } from "./safetensors/index.js";

/**
 * Reads a whole model for model.import(): resolves to what buildModel() returns, with `incoming`
 * (the values, read once the model's variables exist) and `training`, as readModel() gives them.
 * A GradWeaver model file is the one format that holds a whole model so far.
 */
export function readImported(source, options, { parallel = false, accumulate } = {}) {
    return readModel(source, options, { parallel, accumulate });
}

/**
 * Copies the weights of a file into a model (see Model.importWeights()): `built` is what
 * model/build made of the model, `store` the store of its variables, and `options` those of
 * importWeights(). A model file starts with its magic bytes; anything else is read as a
 * safetensors file, whose first eight bytes are the length of a header that starts with "{".
 */
export async function importWeights(built, store, source, options) {
    const { strict, layout, names } = importWeightsOptions(options);
    const reader = byteReader(source, "file of weights");
    const start = await reader.peek(9);
    if (start.length < 9) {
        reader.cancel();
        throw new RangeError("The file of weights ends in its first bytes; it is truncated.");
    }
    if (MAGIC.every((byte, index) => start[index] === byte)) {
        if (layout !== undefined || names !== undefined) {
            reader.cancel();
            throw new TypeError("importWeights(): \"layout\" and \"names\" are for safetensors files, and this is a GradWeaver model file.");
        }
        return importModelFileWeights(built, store, await openModelFile(reader), strict);
    }
    if (start[8] !== 0x7b) {
        reader.cancel();
        throw new TypeError("importWeights() reads a GradWeaver model file or a safetensors file, and this is neither.");
    }
    return importSafetensorsWeights(built, store, await openSafetensors(reader), { strict, layout, names });
}
