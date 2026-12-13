// Import of Keras's whole models (decision 8 of the model formats plan: layers rebuilt where the
// file has them): a .keras (a zip of config.json, metadata.json and model.weights.h5) or a legacy
// .h5 (its configuration and compile settings in attributes, its weights under model_weights).
// The model is made of our layers as the configuration says (structure.js), and trains with the
// file's compile settings (compile.js; a cross-entropy on probabilities given the scores of its
// output, which then predicts the probabilities) unless import() is given losses; its weights,
// and Adam's state, are read from the file once its variables exist (state.js).

import { formats } from "../../formats/load.js";
import { BinaryCrossEntropy, SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy } from "../../losses/index.js";
import { buildModel, checkImportOptions } from "../build/index.js";
import { keepNote } from "../notes.js";
import { compileOf } from "./compile.js";
import { openTfjs } from "../tfjs/read.js";
import { adamState, weightsPlan } from "./state.js";
import { buildStructure, scoresFor } from "./structure.js";
import { incomingKeras } from "./weights.js";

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

// A file's model: { config, compile (its compile settings, or null), root (where its weights are),
// kind ("keras", "legacy" or "tfjs") }.
async function openModel(source, format, files) {
    if (format === "tfjs") {
        const { config, compile, weights } = await openTfjs(source, files);
        return { config, compile, "root": weights, "kind": "tfjs" };
    }
    if (format !== "hdf5") {
        const { config, weights } = await openKeras(source);
        return { config, "compile": config.compile_config ?? null, "root": weights, "kind": "keras" };
    }
    const root = await (await formats()).openHdf5(source, "Keras file");
    const attributes = await root.attributes();
    const text = (name) => (attributes[name] ? JSON.parse(attributes[name].values[0]) : null);
    if (!attributes.model_config) {
        throw new TypeError("model.import(): this HDF5 file holds no model's configuration: it is Keras's weights (.weights.h5), which Model.importWeights() reads into a model made with model.create() ({ layout: \"keras\" }).");
    }
    return { "config": text("model_config"), "compile": text("training_config"), root, "kind": "legacy" };
}

// The paths of a configuration's layers in its order, a nested model's after its own.
function orderOf(config, prefix = "") {
    return (config.config?.layers ?? []).flatMap((entry) => {
        const name = entry.name ?? entry.config?.name;
        const path = prefix ? `${prefix}/${name}` : name;
        return [path, ...(["Functional", "Sequential", "Model"].includes(entry.class_name) ? orderOf(entry, path) : [])];
    });
}

// The activation a loss of the user's takes the scores of, where its output ends in it.
const neededBy = (loss) => (loss instanceof SoftmaxCrossEntropy || loss instanceof SparseSoftmaxCrossEntropy ? "softmax" : loss instanceof BinaryCrossEntropy ? "sigmoid" : null);

/**
 * Reads a Keras model for model.import() (`format`: "keras" for a .keras, "hdf5" for a legacy .h5,
 * "tfjs" for TensorFlow.js's model.json, its shards given by `files`):
 * what buildModel() returns, with `incoming` and `training` as readModel() gives them. `training`:
 * the losses, metrics, lossWeights and optimizer of import(); `custom`: registered name -> (config)
 * => a layer of the user's.
 */
export async function readKeras(source, training, { parallel = false, accumulate, custom = {}, format = "keras", files } = {}) {
    const { config, compile, root, kind } = await openModel(source, format, files);
    const problems = [];
    const structure = buildStructure(config, problems, custom);
    if (problems.length > 0) {
        throw new TypeError(`Importing a Keras model: these are not read: ${problems.join("; ")}.`);
    }
    const notes = [];
    const own = training.losses !== undefined;
    let settings = null;
    if (!own && compile?.loss) {
        const skipped = [];
        const outputNames = (Array.isArray(config.config.output_layers?.[0]) ? config.config.output_layers : [config.config.output_layers]).map((each) => each?.[0]);
        settings = compileOf(compile, outputNames, skipped);
        const scored = skipped.length > 0 ? null : scoresFor(structure, settings.needs, skipped);
        if (skipped.length > 0) {
            notes.push({ "level": "warning", "code": "import-compile-skipped", "message": `The Keras file's compile settings are not read (${skipped.join("; ")}): the model predicts; give import() { losses, optimizer } to train it.` });
            settings = null;
        } else {
            Object.assign(structure, scored);
        }
    } else if (own) {
        Object.assign(structure, scoresFor(structure, training.losses.map(neededBy), [], true));
    }
    const { outputs, inputs, predictions = null } = structure;
    const checked = checkImportOptions(training, outputs.length);
    const losses = checked.losses ?? settings?.losses;
    const optimizer = checked.optimizer ?? settings?.optimizer;
    const options = {
        inputs, outputs, ...(losses ? { losses, optimizer } : {}),
        ...(checked.metrics ?? settings?.metrics ? { "metrics": checked.metrics ?? settings.metrics } : {}),
        ...(checked.lossWeights ?? settings?.lossWeights ? { "lossWeights": checked.lossWeights ?? settings.lossWeights } : {})
    };
    const built = buildModel(options, { parallel, accumulate, "predictsOnly": losses === undefined, "predictions": predictions?.some(Boolean) ? predictions : null });
    try {
        const names = [...built.graph.variables.keys()];
        const plan = await weightsPlan(structure.layers, root, names, kind);
        // Adam's state where the model trains with the file's own Adam (or AdamW).
        const fromFile = !checked.optimizer && ["Adam", "AdamW"].includes((compile?.optimizer ?? compile?.optimizer_config)?.class_name);
        const state = fromFile && losses && kind !== "tfjs" ? await adamState(root, plan, orderOf(config), structure.layers, built.graph, kind === "legacy") : null;
        const step = state ? [{ "variable": "optimizer/step", "dataset": { "shape": [], "read": async () => ({ "values": Int32Array.of(state.step) }) } }] : [];
        for (const note of notes) {
            keepNote(built, note);
        }
        return Object.assign(built, { "incoming": incomingKeras([...plan, ...state?.plan ?? [], ...step], built.graph), "training": state ? { "step": state.step, "epoch": 0, "rateScale": 1 } : null });
    } catch (error) {
        built.release();
        throw error;
    }
}
