// The weights of a Nested layer (index.js): a variable of the model that holds the layer for each
// weight that the passes it copies read, named "<layer>/<name>" after the held model's name for
// it, of the same shape and dtype, and trained as the layer's `trainable` says. Their values come
// from the held model when the model that holds the layer is created (model/build/nested.js).

import { getDType } from "../../core/dtype/index.js";
import { masterOf } from "../layer.js";

/**
 * Declares the variables of a Nested layer's weights in the graph of `building` (the layer's
 * build, model/build/forward.js), under `prefix`: per weight of `plan` (model/nested-side.js
 * planOf()), trained where it could train and `rule` says so (true, false, or a function of the
 * weight's name in the held model). A narrow weight that trains is kept in a master as
 * Layer.addVariable() keeps one; one the held model keeps in a master stays so. A weight that could
 * train and does not is noted in `building.frozen`, so that a model that holds this one may train
 * it again. Returns the held model's names -> the variables.
 */
export function declareWeights(layer, building, plan, prefix, rule) {
    const weights = new Map();
    for (const { variable, couldTrain } of plan.weights) {
        const trains = couldTrain && trainsBy(layer, rule, variable.name);
        const declared = building.graph.addVariable(`${prefix}/${variable.name}`, variable.shape, {
            "dtype": variable.dtype,
            "masterDType": variable.masterDType !== variable.dtype ? variable.masterDType : masterOf(getDType(variable.dtype), trains),
            "trainable": trains,
            "seedName": `${building.seedName}/${variable.name}`
        });
        if (couldTrain && !trains) {
            building.frozen.add(declared.name);
        }
        weights.set(variable.name, declared);
    }
    return weights;
}

// Whether `rule` trains the weight `name`: true, false, or what a function of its name returns.
function trainsBy(layer, rule, name) {
    if (typeof rule !== "function") {
        return rule;
    }
    const chosen = rule(name);
    if (typeof chosen !== "boolean") {
        throw new TypeError(`Layer "${layer.name}": its "trainable" function returned ${typeof chosen === "string" ? `"${chosen}"` : String(chosen)} for the weight "${name}", but it must return true or false.`);
    }
    return chosen;
}
