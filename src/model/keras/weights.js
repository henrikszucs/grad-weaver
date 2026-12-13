// The weights of a Keras 3 file (model.weights.h5 of a .keras, or a .weights.h5): each layer's
// "vars" group, its datasets 0, 1, ... in the layer's order, found by the layer's name (the group's
// attribute "name"; the groups themselves are named after the classes, "dense_1"), a nested model's
// under its own "layers", by the path of names ("inner/dense"); and their values placed into a
// model's variables by the order of each layer's (layers/: our variables in Keras's order).

import { castValues } from "../../core/dtype/index.js";

/** The "vars" of every layer of a Keras weights file (an HDF5 root group): path -> [datasets]. */
export async function kerasVars(root) {
    const found = new Map();
    const walk = async (group, prefix) => {
        const layers = await group.get("layers");
        if (layers === null) {
            return;
        }
        for (const [key] of await layers.members()) {
            const layer = await layers.get(key);
            const vars = await layer.get("vars");
            const name = vars === null ? key : (await vars.attributes()).name?.values[0] ?? key;
            const path = prefix ? `${prefix}/${name}` : name;
            if (vars !== null) {
                const datasets = [...(await vars.members()).keys()].sort((a, b) => Number(a) - Number(b));
                found.set(path, await Promise.all(datasets.map((index) => vars.get(index))));
            }
            await walk(layer, path);
        }
    };
    await walk(root, "");
    return found;
}

/**
 * The values of a Keras file's layers for our variables: [{ variable, dataset }] of each layer of
 * `layers` (path -> { layer, weights }: our variable names in Keras's order), checked against the
 * file: every layer with weights is there, with as many as it has.
 */
export function kerasPlan(layers, vars) {
    const plan = [];
    const missing = [];
    for (const [path, { layer, weights }] of layers) {
        if (weights === null || weights.length === 0) {
            continue;
        }
        const datasets = vars.get(path);
        if (datasets === undefined || datasets.length !== weights.length) {
            missing.push(datasets === undefined ? `layer "${path}" (none in the file)` : `layer "${path}" (${datasets.length} in the file, ${weights.length} here)`);
            continue;
        }
        weights.forEach((name, index) => plan.push({ "variable": `${layer.name}/${name}`, "dataset": datasets[index] }));
    }
    if (missing.length > 0) {
        throw new Error(`Importing a Keras model: the file has no weights, or not as many, for ${missing.join(", ")}.`);
    }
    return plan;
}

/**
 * What the runner reads once the variables exist (as readModel() gives): incoming(place) reads each
 * dataset of `plan` and places it in its variable, of the graph's shape (Keras's depthwise kernel
 * is ours reshaped: the count must agree), in the dtype it is kept in.
 */
export function incomingKeras(plan, graph) {
    const incoming = async (place) => {
        for (const { variable, dataset } of plan) {
            const { values } = await dataset.read();
            const target = graph.getVariable(variable);
            const count = target.shape.reduce((product, size) => product * size, 1);
            if (values.length !== count) {
                throw new RangeError(`Importing a Keras model: weight "${variable}" has ${count} values here, and ${values.length} in the file (shape ${JSON.stringify(dataset.shape)}).`);
            }
            await place(variable, castValues(values instanceof BigInt64Array || values instanceof BigUint64Array ? Float64Array.from(values, Number) : values, target.masterDType));
        }
    };
    return Object.assign(incoming, { "names": new Set(plan.map(({ variable }) => variable)), "close": () => {} });
}
