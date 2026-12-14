// Reading a GradWeaver model file (.gw): readModel() rebuilds a saved model and gives it the
// reading of its variables' values (for model.import()), and importModelFileWeights() copies a
// model file's weights into a model that exists (Model.importWeights()); import-model.js chooses
// them by the file's bytes. The file format is in file/. Values are placed one variable at a time,
// as they are read. What they share with setWeights() is in weights.js.

import { isScaledWeight } from "../core/dtype/index.js";
import { formatShape, sameShape } from "../core/graph/shape.js";
import { optimizerFromSettings } from "../optimizers/index.js";
import { checkImportOptions, rebuildModel, saveParts } from "./build/index.js";
import { damaged, openModelFile } from "./file/index.js";
import { grouped } from "./import/groups.js";
import { dequantizeValues, quantizedNames } from "./quantize.js";
import { keptValues, requireWeightShape, weightVariables } from "./weights.js";

/**
 * Reads a model file for model.import(): checks it, and rebuilds its model with the training
 * options of import() (`options`). Resolves to what buildModel() returns, with `incoming` (see
 * incomingValues()) and `training` (the counters of a checkpoint, or null). The source is given
 * up when anything fails, and by incoming.close().
 */
export async function readModel(source, options, { parallel = false, accumulate } = {}) {
    const file = await openModelFile(source);
    try {
        const { header } = file;
        const outputs = header.model?.outputs?.training;
        if (!Array.isArray(outputs)) {
            throw damaged("it does not say what the model's outputs are");
        }
        const training = checkImportOptions(options, outputs.length);
        // A model with phases trains with its file's optimizers, one per phase (build/phases.js).
        const saved = header.model.phases === undefined ? header.optimizer : header.optimizers;
        const built = rebuildModel(header, { ...training, "optimizer": training.optimizer ?? optimizerFromSettings(saved) }, { parallel, accumulate });
        const kept = checkSavedVariables(header.variables, built);
        const fills = new Map();
        for (const { name, role, dtype } of header.variables) {
            const variable = kept.get(`${role}:${name}`);
            // A master replaces the weight it was saved with, wherever the file lists the two.
            if (variable && !(role === "weight" && kept.has(`master:${name}`))) {
                fills.set(`${role}:${name}`, { name, dtype, variable });
            }
        }
        built.incoming = incomingValues(file, fills);
        // An optimizer that replaces the file's has the learning rate it was given, not scaled.
        built.training = training.optimizer && header.optimizer && header.training ? { ...header.training, "rateScale": 1 } : header.training ?? null;
        return built;
    } catch (error) {
        file.close();
        throw error;
    }
}

/**
 * The values a model file holds for a model's variables, read once its variables exist (the
 * runner's ready()): incoming(place) reads the file and calls place(name, values) for each
 * variable as its values are read, in the dtype it is kept in; `names` are the variables it
 * fills, close() gives the file up unread. `fills`: `${role}:${name}` of the file -> { name,
 * dtype, variable }.
 */
function incomingValues(file, fills) {
    const incoming = (place) => file.read((key, values) => {
        const { name, dtype, variable } = fills.get(key);
        return place(name, keptValues(values, dtype, variable.masterDType));
    }, (key) => fills.has(key));
    return Object.assign(incoming, { "names": new Set([...fills.values()].map(({ name }) => name)), "close": () => file.close() });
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
 * Copies the weights of an open model file into a model. A weight the file holds as codes and a
 * scale gets the values they stand for, each code times its channel's scale, rounded once to the
 * dtype it is kept in.
 */
export async function importModelFileWeights(built, store, file, strict) {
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
            throw new Error(`importWeights(): the weights of the file and of this model differ.${lists} Pass { strict: false } to copy those that match.`);
        }
        const matched = own.filter((variable) => sources.has(variable.name));
        for (const variable of matched) {
            const [{ shape }, scale] = sources.get(variable.name).map((key) => entries.get(key));
            requireWeightShape(variable, shape, "importWeights()", "in the file");
            if (scale !== undefined && !sameShape(scale.shape, [shape.at(-1)])) {
                throw damaged(`the scale "${scale.name}" has shape ${formatShape(scale.shape)}, not one value per channel of its codes' last axis`);
            }
        }
        const groups = new Map(matched.map((variable) => [variable.name, sources.get(variable.name)]));
        const variables = new Map(matched.map((variable) => [variable.name, variable]));
        const wanted = new Set([...groups.values()].flat());
        await file.read(grouped(groups, (name, [values, scales]) => {
            const { masterDType } = variables.get(name);
            const [key] = groups.get(name);
            store.place(name, scales === undefined
                ? keptValues(values, entries.get(key).dtype, masterDType)
                : keptValues(dequantizeValues(values, scales, "float64"), "float64", masterDType));
        }), (key) => wanted.has(key));
    } catch (error) {
        file.close();
        throw error;
    }
}
