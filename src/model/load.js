// Loading from a model file: readModel() rebuilds a saved model with the values of its
// variables (for model.load() in index.js), and loadWeights() copies the weights of a file into
// a model that exists (Model.loadWeights()): of a model file, or of a safetensors file (import/).
// The file format is in file/. What loadWeights() shares with setWeights() is in weights.js.

import { isScaledWeight } from "../core/dtype/index.js";
import { formatShape, sameShape } from "../core/graph/shape.js";
import { optimizerFromSettings } from "../optimizers/index.js";
import { checkLoadOptions, rebuildModel, saveParts } from "./build/index.js";
import { byteReader } from "./file/byte-reader.js";
import { damaged, MAGIC, openModelFile } from "./file/index.js";
import { loadOptions, loadSafetensorsWeights } from "./import/index.js";
import { dequantizeValues, quantizedNames } from "./quantize.js";
import { openSafetensors } from "./safetensors/index.js";
import { keptValues, requireWeightShape, weightVariables } from "./weights.js";

/**
 * Reads a model file for model.load(): checks it, rebuilds its model with the training options
 * of load() (`options`), and reads the values of its variables. Resolves to what buildModel()
 * returns, with `initial` (variable name -> values from the file, in the dtype each variable is
 * kept in) and `training` (the counters of a checkpoint, or null). The source is given up when
 * anything fails.
 */
export async function readModel(source, options, { parallel = false } = {}) {
    const file = await openModelFile(source);
    try {
        const { header } = file;
        const outputs = header.model?.outputs?.training;
        if (!Array.isArray(outputs)) {
            throw damaged("it does not say what the model's outputs are");
        }
        const training = checkLoadOptions(options, outputs.length);
        const built = rebuildModel(header, { ...training, "optimizer": training.optimizer ?? optimizerFromSettings(header.optimizer) }, { parallel });
        const kept = checkSavedVariables(header.variables, built);
        const values = await file.read();
        built.initial = new Map();
        for (const { name, role, dtype } of header.variables) {
            const variable = kept.get(`${role}:${name}`);
            // A master replaces the weight it was saved with, wherever the file lists the two.
            if (variable && !(role === "weight" && kept.has(`master:${name}`))) {
                built.initial.set(name, keptValues(values.get(`${role}:${name}`), dtype, variable.masterDType));
            }
        }
        // An optimizer that replaces the file's has the learning rate it was given, not scaled.
        built.training = training.optimizer && header.optimizer && header.training ? { ...header.training, "rateScale": 1 } : header.training ?? null;
        return built;
    } catch (error) {
        file.close();
        throw error;
    }
}

/**
 * Checks that the variables a file holds values for are those of the graph built from it:
 * every weight is there, with its shape and dtype; a scaled weight (in a checkpoint) by its
 * master. Returns `${role}:${name}` -> variable for the values to use. Optimizer state is used
 * where a variable of that name, shape and dtype exists (the same optimizer); another optimizer
 * starts afresh.
 */
function checkSavedVariables(entries, built) {
    const kept = new Map();
    const metricVariables = new Set(built.metricVariables);
    // The variables of the saved part of the graph; the others are the optimizer's.
    const savedNames = new Set(saveParts(built).graph.variables.map(({ name }) => name));
    for (const { name, role, dtype, shape } of entries) {
        const variable = built.graph.variables.get(name);
        const fits = variable !== undefined && sameShape(variable.shape, shape);
        if (role === "weight") {
            if (!fits || variable.dtype !== dtype || isScaledWeight(variable)) {
                throw damaged(`it has values for variable "${name}", which its graph does not have in that shape and dtype`);
            }
            kept.set(`${role}:${name}`, variable);
        } else if (role === "master") {
            if (!fits || variable.masterDType !== dtype) {
                throw damaged(`it has a master for variable "${name}", which its graph does not keep in that shape and dtype`);
            }
            kept.set(`${role}:${name}`, variable);
        } else if (fits && variable.masterDType === dtype && !savedNames.has(name)) {
            kept.set(`${role}:${name}`, variable);
        }
    }
    for (const name of savedNames) {
        const role = isScaledWeight(built.graph.getVariable(name)) ? "master" : "weight";
        if (!metricVariables.has(name) && !kept.has(`${role}:${name}`)) {
            throw damaged(`it has no values for variable "${name}"`);
        }
    }
    return kept;
}

/**
 * Where a model file holds the values of a variable of a model (`entries`: `${role}:${name}` ->
 * the file's entry): the key of its master where that is kept in the variable's own master
 * dtype, or is all there is; else of its weight; else, where the file holds the weight as codes
 * and a scale (a quantized export, or a model file's scaled weight), the keys of the two. Null
 * where it holds none of these.
 */
function sourceOf(entries, { name, masterDType }) {
    const master = entries.get(`master:${name}`);
    if (master !== undefined && (master.dtype === masterDType || !entries.has(`weight:${name}`))) {
        return [`master:${name}`];
    }
    if (entries.has(`weight:${name}`)) {
        return [`weight:${name}`];
    }
    const { codes, scale } = quantizedNames(name);
    const pair = [`weight:${codes}`, `weight:${scale}`];
    return pair.every((key) => entries.has(key)) ? pair : null;
}

/**
 * Copies the weights of a file into a model (see Model.loadWeights()): `built` is what
 * model/build made of the model, `store` the store of its variables, and `options` those of
 * loadWeights(). A model file starts with its magic bytes; anything else is read as a
 * safetensors file, whose first eight bytes are the length of a header that starts with "{".
 */
export async function loadWeights(built, store, source, options) {
    const { strict, layout, names } = loadOptions(options);
    const reader = byteReader(source, "file of weights");
    const start = await reader.peek(9);
    if (start.length < 9) {
        reader.cancel();
        throw new RangeError("The file of weights ends in its first bytes; it is truncated.");
    }
    if (MAGIC.every((byte, index) => start[index] === byte)) {
        if (layout !== undefined || names !== undefined) {
            reader.cancel();
            throw new TypeError("loadWeights(): \"layout\" and \"names\" are for safetensors files, and this is a GradWeaver model file.");
        }
        return loadModelFileWeights(built, store, await openModelFile(reader), strict);
    }
    if (start[8] !== 0x7b) {
        reader.cancel();
        throw new TypeError("loadWeights() reads a GradWeaver model file or a safetensors file, and this is neither.");
    }
    return loadSafetensorsWeights(built, store, await openSafetensors(reader), { strict, layout, names });
}

/**
 * Copies the weights of an open model file into a model. A weight the file holds as codes and a
 * scale gets the values they stand for, each code times its channel's scale, rounded once to the
 * dtype it is kept in.
 */
async function loadModelFileWeights(built, store, file, strict) {
    try {
        const entries = new Map(file.header.variables.map((entry) => [`${entry.role}:${entry.name}`, entry]));
        const own = [...weightVariables(built).values()];
        const sources = new Map(own.map((variable) => [variable.name, sourceOf(entries, variable)]).filter(([, keys]) => keys !== null));
        // The file's weights (a checkpoint holds a scaled weight by its master alone), but codes
        // and scales that stand for one of the model's.
        const taken = new Set([...own.map((variable) => variable.name), ...[...sources.values()].flat().map((key) => entries.get(key).name)]);
        const fileNames = new Set(file.header.variables.filter((entry) => entry.role === "weight" || entry.role === "master").map((entry) => entry.name));
        const missing = own.filter((variable) => !sources.has(variable.name)).map((variable) => variable.name);
        const extra = [...fileNames].filter((name) => !taken.has(name));
        if (strict && (missing.length > 0 || extra.length > 0)) {
            const lists = [missing.length > 0 ? ` Not in the file: ${missing.join(", ")}.` : "", extra.length > 0 ? ` Not in this model: ${extra.join(", ")}.` : ""].join("");
            throw new Error(`loadWeights(): the weights of the file and of this model differ.${lists} Pass { strict: false } to copy those that match.`);
        }
        const matched = own.filter((variable) => sources.has(variable.name));
        for (const variable of matched) {
            const [{ shape }, scale] = sources.get(variable.name).map((key) => entries.get(key));
            requireWeightShape(variable, shape, "loadWeights()", "in the file");
            if (scale !== undefined && !sameShape(scale.shape, [shape.at(-1)])) {
                throw damaged(`the scale "${scale.name}" has shape ${formatShape(scale.shape)}, not one value per channel of its codes' last axis`);
            }
        }
        const values = await file.read();
        for (const variable of matched) {
            const [key, scale] = sources.get(variable.name);
            store.set(variable.name, scale === undefined
                ? keptValues(values.get(key), entries.get(key).dtype, variable.masterDType)
                : keptValues(dequantizeValues(values.get(key), values.get(scale), "float64"), "float64", variable.masterDType));
        }
    } catch (error) {
        file.close();
        throw error;
    }
}
