// Small checks of what gw.model's functions and a Model's methods are given, shared by the
// modules of model/: options objects, datasets, resource ids, and which weights an evaluation or
// a prediction uses, or getWeights() gives.

import { getResource } from "../backend/registry.js";
import { Dataset } from "../data/dataset.js";
import { requireOptions } from "../core/options.js";

export function requireDataset(dataset, what) {
    if (!(dataset instanceof Dataset)) {
        throw new TypeError(`${what} needs a gw.data.Dataset.`);
    }
}

// plan() and diagnostics() take the id of a resource or nothing; an options object would
// otherwise end in a message about the resource "[object Object]".
export function requireResourceId(resourceId, method, note) {
    if (resourceId !== undefined && typeof resourceId !== "string") {
        const given = resourceId === null ? "null" : `${typeof resourceId === "object" ? "an" : "a"} ${typeof resourceId}`;
        throw new TypeError(`${method}() takes the id of a resource (a string) or nothing, not ${given}.${note}`);
    }
}

// options.weights of evaluate(), predict() and getWeights() (named by `what`): "declared", the
// default, "master", or "average" (averages.js). `known` are the options that the method has.
export function weightsOf(options, what, known = ["weights"]) {
    const { weights = "declared" } = requireOptions(options, known, `The options of ${what}`);
    if (weights !== "declared" && weights !== "master" && weights !== "average") {
        throw new TypeError(`${what}: "weights" must be "declared", "master" or "average".`);
    }
    return weights;
}

/**
 * Throws where a model has no losses (`built`: what model/build made of it): one created or
 * imported to predict, which `method` ("fit()", "evaluate()") cannot run.
 */
export function requireLosses(built, method) {
    if (built.parts.losses.length === 0) {
        throw new Error(`${method}: this model has no losses: it only predicts. To train or evaluate it, create it with "losses" and an "optimizer", or import it with them: gw.model.import(source, { losses, optimizer }).`);
    }
}

/** Throws where a model cannot train (`built`: what model/build made of it), saying why. */
export function requireTraining(built) {
    requireLosses(built, "fit()");
    if (!built.train && !built.split && !built.phases) {
        throw new Error("This model cannot train: it was loaded without an optimizer, and its file holds none (an optimizer class of your own, or a learning rate given as a function, cannot be saved). Pass one: gw.model.import(source, { optimizer }).");
    }
}

/**
 * Throws where a model with phases (`phases`: create()'s option, or undefined) is given more than
 * one resource of this instance, or a distribution: its phases run in turn on one resource for now.
 */
export function requireOneResource(phases, resources, distribution, method) {
    if (phases !== undefined && (resources.length > 1 || distribution !== undefined || getResource(resources[0]).backend === "remote")) {
        throw new TypeError(`${method}: a model with "phases" runs on one resource of this instance for now: give it one resource, not a "remote" one, and no "distribution".`);
    }
}
