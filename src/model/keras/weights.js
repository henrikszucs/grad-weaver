// The weights of a Keras 3 file (model.weights.h5 of a .keras, or a .weights.h5): each layer's
// group, named after its class ("dense_1", structure.js), its "vars" (datasets 0, 1, ... in the
// layer's order) or those of its parts below it ("cell/vars", "query_dense/vars"), a nested
// model's layers under its own "layers"; and their values placed into a model's variables (layers/:
// our variables in Keras's order). kerasVars() gives them by the layers' names, for readTensors().

import { castValues } from "../../core/dtype/index.js";

/**
 * The "vars" of every layer of a Keras weights file (an HDF5 root group): path -> [datasets], the
 * path a layer's name where its own "vars" says it (else its group's key), its parts' below it
 * ("gru/cell", "mha/query_dense"), a nested model's layers below the model's.
 */
export async function kerasVars(root) {
    const found = new Map();
    const parts = async (group, path) => {
        for (const [key] of await group.members()) {
            const member = await group.get(key);
            if (member.kind !== "group" || key === "layers") {
                continue;
            }
            if (key === "vars") {
                const datasets = [...(await member.members()).keys()].sort((a, b) => Number(a) - Number(b));
                found.set(path, await Promise.all(datasets.map((index) => member.get(index))));
            } else {
                await parts(member, `${path}/${key}`);
            }
        }
    };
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
            await parts(layer, path);
            await walk(layer, path);
        }
    };
    await walk(root, "");
    return found;
}

// A layer's weights as groups of its entry (layers/): an array of our names is one group, the
// layer's own "vars"; else [{ at, names }], `at` the path below the layer's group ("cell",
// "forward_layer/cell", "query_dense").
const groupsOf = (weights) => (weights.length === 0 || typeof weights[0] === "string" ? [{ "at": "", "names": weights }] : weights);

/**
 * Our variable of a name of an entry, below its layer (`layer/...`), where a "*" stands for an
 * inner layer's name we count ourselves ("forward_lstm_1"): the one variable that matches, or null.
 */
export function variableOf(names, prefix, name) {
    const parts = [...prefix.split("/"), ...name.split("/")];
    const found = names.filter((each) => {
        const segments = each.split("/");
        // A part ending in "*" stands for a segment that starts so ("forward_*": "forward_lstm_1").
        return segments.length === parts.length && parts.every((part, index) => (part.endsWith("*") ? segments[index].startsWith(part.slice(0, -1)) : part === segments[index]));
    });
    return found.length === 1 ? found[0] : null;
}

/**
 * The values of a Keras weights file (`root`, its HDF5 root group) for our variables: [{ variable,
 * dataset }] of each layer of `layers` (path -> { layer, key, weights }), its datasets at
 * layers/<key>/<at>/vars in Keras's order; checked: every layer with weights is there, with as many
 * as it has. `names` are the graph's variables.
 */
export async function kerasPlan(layers, root, names) {
    const plan = [];
    const missing = [];
    for (const [path, { layer, key, weights }] of layers) {
        for (const { at, names: ours } of groupsOf(weights ?? [])) {
            if (ours.length === 0) {
                continue;
            }
            const group = await root.get(`layers/${key}${at ? `/${at}` : ""}/vars`);
            const members = group === null ? [] : [...(await group.members()).keys()].sort((a, b) => Number(a) - Number(b));
            if (members.length !== ours.length) {
                missing.push(`layer "${path}"${at ? ` (${at})` : ""} (${group === null ? "none in the file" : `${members.length} in the file, ${ours.length} here`})`);
                continue;
            }
            for (const [index, name] of ours.entries()) {
                const variable = variableOf(names, layer.name, name);
                if (variable === null) {
                    missing.push(`layer "${path}": its weight "${name}"`);
                    continue;
                }
                plan.push({ variable, "dataset": await group.get(members[index]) });
            }
        }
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
