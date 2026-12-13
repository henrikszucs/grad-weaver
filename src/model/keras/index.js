// Import of a Keras 3 file, .keras (decision 8 of the model formats plan: layers rebuilt where the
// file has them): a zip of config.json (the model's configuration, structure.js), metadata.json and
// model.weights.h5 (HDF5, weights.js). The model is made of our layers as Keras's configuration
// says, built as create() builds one (without losses unless import() is given them), its weights
// read from the file once its variables exist. What we cannot make is refused, every one listed.

import { formats } from "../../formats/load.js";
import { buildModel, checkImportOptions } from "../build/index.js";
import { buildStructure } from "./structure.js";
import { incomingKeras, kerasPlan } from "./weights.js";

/** The parts of a .keras file: { config, metadata, weights (the HDF5 root group of its weights) }. */
export async function openKeras(source) {
    const { openZip, openHdf5 } = await formats();
    const zip = await openZip(source, "Keras file");
    const entry = (name) => {
        const found = zip.find(name);
        if (found === null) {
            throw new TypeError(`The Keras file is damaged: it has no ${name}.`);
        }
        return zip.read(found);
    };
    const json = async (name) => JSON.parse(new TextDecoder().decode(await entry(name)));
    return { "config": await json("config.json"), "metadata": await json("metadata.json"), "weights": await openHdf5(await entry("model.weights.h5"), "Keras file's weights") };
}

/**
 * Reads a .keras file for model.import(): what buildModel() returns, with `incoming` and
 * `training` as readModel() gives them. `training`: the losses, metrics, lossWeights and optimizer
 * of import(); `custom`: registered name -> (config) => a layer of the user's.
 */
export async function readKeras(source, training, { parallel = false, accumulate, custom = {} } = {}) {
    const { config, weights } = await openKeras(source);
    const problems = [];
    const { inputs, outputs, layers } = buildStructure(config, problems, custom);
    if (problems.length > 0) {
        throw new TypeError(`Importing a Keras model: these are not read: ${problems.join("; ")}.`);
    }
    const { losses, metrics, lossWeights, optimizer } = checkImportOptions(training, outputs.length);
    const options = { inputs, outputs, ...(losses ? { losses, optimizer } : {}), ...(metrics ? { metrics } : {}), ...(lossWeights ? { lossWeights } : {}) };
    const built = buildModel(options, { parallel, accumulate, "predictsOnly": losses === undefined });
    try {
        const plan = await kerasPlan(layers, weights, [...built.graph.variables.keys()]);
        return Object.assign(built, { "incoming": incomingKeras(plan, built.graph), "training": null });
    } catch (error) {
        built.release();
        throw error;
    }
}
