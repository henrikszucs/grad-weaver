// Loading from a model file: readModel() rebuilds a saved model with the values of its
// variables (for model.load() in index.js), and loadWeights() copies the weights of a file into
// a model that exists (Model.loadWeights()). The file format is in file/.

import { getDType, isScaledWeight, valuesFrom } from "../core/dtype/index.js";
import { formatShape, sameShape } from "../core/graph/shape.js";
import { optimizerFromSettings } from "../optimizers/index.js";
import { checkLoadOptions, rebuildModel, saveParts } from "./build/index.js";
import { requireOptions } from "../core/options.js";
import { damaged, openModelFile } from "./file/index.js";

/**
 * A file's values (as file.read() gives them, in the typed array of the entry's `dtype`) as a
 * variable keeps them, in `masterDType`: as they are where the file holds them in that dtype, a
 * native one (the reader gave them a buffer of their own, so nothing else changes them); else
 * converted.
 */
function keptValues(values, dtype, masterDType) {
    const { array, packed, kind } = getDType(masterDType);
    return dtype === masterDType && !packed && kind !== "bool" && values.constructor === array ? values : valuesFrom(values, masterDType);
}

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
        built.training = header.training ?? null;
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
 * Copies the weights of a model file into a model (see Model.loadWeights()): `built` is what
 * model/build made of the model, `store` the store of its variables, and `options` those of
 * loadWeights().
 */
export async function loadWeights(built, store, source, options) {
    const { strict = true } = requireOptions(options, ["strict"], "The options of loadWeights()");
    if (typeof strict !== "boolean") {
        throw new TypeError("loadWeights(): \"strict\" must be true or false.");
    }
    const file = await openModelFile(source);
    try {
        const entries = new Map(file.header.variables.map((entry) => [`${entry.role}:${entry.name}`, entry]));
        const metricVariables = new Set(built.metricVariables);
        const own = saveParts(built).graph.variables
            .filter(({ name }) => !metricVariables.has(name))
            .map(({ name }) => built.graph.getVariable(name));
        const ownNames = new Set(own.map((variable) => variable.name));
        // The file's weights: a checkpoint holds a scaled weight by its master alone.
        const fileNames = new Set(file.header.variables.filter((entry) => entry.role === "weight" || entry.role === "master").map((entry) => entry.name));
        const missing = own.filter((variable) => !fileNames.has(variable.name)).map((variable) => variable.name);
        const extra = [...fileNames].filter((name) => !ownNames.has(name));
        if (strict && (missing.length > 0 || extra.length > 0)) {
            const lists = [missing.length > 0 ? ` Not in the file: ${missing.join(", ")}.` : "", extra.length > 0 ? ` Not in this model: ${extra.join(", ")}.` : ""].join("");
            throw new Error(`loadWeights(): the weights of the file and of this model differ.${lists} Pass { strict: false } to copy those that match.`);
        }
        const matched = own.filter((variable) => fileNames.has(variable.name));
        // A master where it is kept in the variable's own master dtype, or is all there is.
        const roleOf = (variable) => {
            const master = entries.get(`master:${variable.name}`);
            return master !== undefined && (master.dtype === variable.masterDType || !entries.has(`weight:${variable.name}`)) ? "master" : "weight";
        };
        for (const variable of matched) {
            const { shape } = entries.get(`${roleOf(variable)}:${variable.name}`);
            if (!sameShape(shape, variable.shape)) {
                throw new RangeError(`loadWeights(): variable "${variable.name}" has shape ${formatShape(shape)} in the file, but ${formatShape(variable.shape)} in this model.`);
            }
        }
        const values = await file.read();
        for (const variable of matched) {
            const key = `${roleOf(variable)}:${variable.name}`;
            store.set(variable.name, keptValues(values.get(key), entries.get(key).dtype, variable.masterDType));
        }
    } catch (error) {
        file.close();
        throw error;
    }
}
