// Small checks of what gw.model's functions and a Model's methods are given, shared by the
// modules of model/: options objects, datasets, resource ids, and the weights that an
// evaluation or a prediction uses.

import { Dataset } from "../data/dataset.js";
import { requireOptions } from "../core/options.js";

export function requireObject(value, what) {
    if (value === null || typeof value !== "object") {
        throw new TypeError(`${what} must be an object.`);
    }
    return value;
}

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

// options.weights of evaluate() and predict() (named by `what`): "declared", the default, or
// "master".
export function weightsOf(options, what) {
    const { weights = "declared" } = requireOptions(options, ["weights"], `The options of ${what}`);
    if (weights !== "declared" && weights !== "master") {
        throw new TypeError(`${what}: "weights" must be "declared" or "master".`);
    }
    return weights;
}
