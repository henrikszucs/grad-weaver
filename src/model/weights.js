// A model's weights, read and set by name: Model.getWeights() and Model.setWeights(), and what
// importWeights() (import-model.js, load.js) shares with them: which variables are the model's weights, the check of
// a shape, and how given values become those a variable is kept in. And the copy of all of them
// that early stopping keeps (monitor.js).

import { castValues, getDType, isScaledWeight, valuesFrom } from "../core/dtype/index.js";
import { formatShape, sameShape } from "../core/graph/shape.js";
import { requireOptions } from "../core/options.js";
import { Tensor } from "../core/tensor/index.js";
import { saveParts } from "./build/index.js";
import { weightsOf } from "./checks.js";
import { scaledValues } from "./quantize.js";
import { copiesOf, giveTo, groupsOf } from "./values.js";

/**
 * The weights of a model (`built`: what model/build made of it), name -> variable: the variables a
 * model file holds, which are the layers' (BatchNormalization's averages included), without the
 * metrics' accumulators and the optimizer's state.
 */
export function weightVariables(built) {
    const metricVariables = new Set(built.metricVariables);
    return new Map(saveParts(built).graph.variables
        .filter(({ name }) => !metricVariables.has(name))
        .map(({ name }) => [name, built.graph.getVariable(name)]));
}

/** Checks the shape of values for a weight; `what` is the call, `where` says where they are. */
export function requireWeightShape(variable, shape, what, where) {
    if (!sameShape(shape, variable.shape)) {
        throw new RangeError(`${what}: variable "${variable.name}" has shape ${formatShape(shape)} ${where}, but ${formatShape(variable.shape)} in this model.`);
    }
}

/**
 * Values in the typed array of `dtype`, which nothing else changes, as a variable keeps them, in
 * `masterDType`: as they are where that is the same native dtype; else converted.
 */
export function keptValues(values, dtype, masterDType) {
    const { array, packed, kind } = getDType(masterDType);
    return dtype === masterDType && !packed && kind !== "bool" && values.constructor === array ? values : valuesFrom(values, masterDType);
}

/**
 * Copies of all weights of a model, on the host, each as it is kept (masters unrounded), for
 * putBack(): [{ names, values }], in the groups they travel in.
 */
export async function keptWeights(built, store) {
    const kept = [];
    for (const names of groupsOf(built.graph, weightVariables(built).keys())) {
        kept.push({ names, "values": await copiesOf(store, names) });
    }
    return kept;
}

/** Gives a model's store the weights that keptWeights() read from it: exactly those. */
export function putBack(store, kept) {
    kept.forEach(({ names, values }) => giveTo(store, names, values));
}

// The `strict` of importWeights() and setWeights() (`what`), checked.
export function strictOf(options, what, fallback) {
    const { strict = fallback } = requireOptions(options, ["strict"], `The options of ${what}`);
    if (typeof strict !== "boolean") {
        throw new TypeError(`${what}: "strict" must be true or false.`);
    }
    return strict;
}

// Throws for the first of `names` that is no weight of the model.
function requireWeights(own, names, what) {
    const unknown = names.filter((name) => !own.has(name));
    if (unknown.length > 0) {
        throw new Error(`${what}: this model has no weight ${unknown.map((name) => `"${name}"`).join(", ")}. Its weights: ${[...own.keys()].join(", ") || "none"}.`);
    }
}

// A weight's values as every forward pass uses them, from those it is kept in: { values, dtype }.
// A scaled weight's are the values its codes stand for, in the float it is kept in.
function declaredValues(values, { shape, dtype, masterDType }) {
    if (dtype === masterDType) {
        return { values, dtype };
    }
    return isScaledWeight({ dtype, masterDType })
        ? { "values": scaledValues(values, shape, masterDType, dtype), "dtype": masterDType }
        : { "values": castValues(values, dtype), dtype };
}

/**
 * Copies of a model's weights as tensors on the host, by name (see Model.getWeights()). `store` is
 * the store of its variables, `options` those of getWeights(), { names, weights }, and
 * `averaged(what)` resolves to the view of a store for the weights' averages (Runner.viewFor()).
 */
export async function getWeights(built, given, options, averaged) {
    const weights = weightsOf(options, "getWeights()", ["names", "weights"]);
    // "average": each weight's running average, as kept (averages.js).
    const store = weights === "average" ? (await averaged("getWeights()"))(given) : given;
    const own = weightVariables(built);
    const { names = [...own.keys()] } = options;
    if (!Array.isArray(names) || !names.every((name) => typeof name === "string")) {
        throw new TypeError("getWeights(): \"names\" must be an array of weight names.");
    }
    requireWeights(own, names, "getWeights()");
    const read = [];
    for (const group of groupsOf(built.graph, new Set(names))) {
        const copies = await copiesOf(store, group);
        group.forEach((name, index) => {
            const variable = own.get(name);
            const made = weights === "declared" ? declaredValues(copies[index], variable) : { "values": copies[index], "dtype": variable.masterDType };
            read.push({ variable, ...made });
        });
    }
    // Made once all are read, so that a read that fails leaves no tensor behind.
    return Object.fromEntries(read.map(({ variable, values, dtype }) => [variable.name, new Tensor(values, [...variable.shape], { dtype })]));
}

/**
 * Copies the values of tensors into a model's weights, by name (see Model.setWeights()). Nothing
 * is set unless everything given fits.
 */
export async function setWeights(built, store, given, options) {
    const strict = strictOf(options, "setWeights()", false);
    if (given === null || typeof given !== "object" || Array.isArray(given) || given instanceof Map || given instanceof Tensor) {
        throw new TypeError("setWeights() needs an object of tensors by weight name, as getWeights() gives it.");
    }
    const own = weightVariables(built);
    const entries = Object.entries(given);
    requireWeights(own, entries.map(([name]) => name), "setWeights()");
    const missing = [...own.keys()].filter((name) => !Object.hasOwn(given, name));
    if (strict && missing.length > 0) {
        throw new Error(`setWeights(): with { strict: true }, every weight must be given. Missing: ${missing.join(", ")}.`);
    }
    for (const [name, tensor] of entries) {
        if (!(tensor instanceof Tensor)) {
            throw new TypeError(`setWeights(): the value of "${name}" must be a gw.data.Tensor.`);
        }
        if (tensor.disposed) {
            throw new Error(`setWeights(): the tensor of "${name}" has been disposed.`);
        }
        requireWeightShape(own.get(name), tensor.shape, "setWeights()", "as given");
    }
    // data() copies, so the tensors stay the caller's; those on a GPU are read back.
    const values = await Promise.all(entries.map(([, tensor]) => tensor.data()));
    entries.forEach(([name, tensor], index) => store.set(name, keptValues(values[index], tensor.dtype, own.get(name).masterDType)));
}
