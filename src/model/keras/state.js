// The weights and optimizer state of a Keras file, as a plan of what goes into which variable: of
// a .keras (or a .weights.h5) by Keras's keys (weights.js); of a legacy .h5 by its layers' groups
// under model_weights, each listing its weights' names in Keras's order (weight_names). Adam's and
// AdamW's state too, where the model trains with the optimizer of the file's compile settings:
// the step (Keras's iteration), and each trainable variable's momentum and velocity, in the order
// of the model's trainable variables (Keras's: its layers' in the order of the configuration).

import { kerasPlan, variableOf } from "./weights.js";

// A layer's weights in our names, as one list in Keras's order (its groups one after another).
const flat = (weights) => (weights.length === 0 || typeof weights[0] === "string" ? weights : weights.flatMap(({ names }) => names));

// The weight names of a legacy .h5's group that are a layer's: all of them for a layer of the
// model itself; for one inside a nested model (`inner`, its path below that model), whose group
// lists the weights of all its layers, those in a folder of that path ("inner/dense/kernel:0",
// or "dense/kernel:0" as older files have them).
function namesOf(listed, inner) {
    if (inner === "") {
        return listed;
    }
    return listed.filter((name) => {
        const folder = name.slice(0, Math.max(name.lastIndexOf("/"), 0));
        return folder === inner || folder.endsWith(`/${inner}`);
    });
}

// The plan of a legacy .h5: each layer's group of model_weights, its weight_names in order.
async function legacyPlan(layers, root, names) {
    const weights = await root.get("model_weights");
    const plan = [];
    const missing = [];
    for (const [path, { layer, weights: ours }] of layers) {
        const list = flat(ours ?? []);
        if (list.length === 0) {
            continue;
        }
        // A nested model's layers are in the group of the model, the first name of their path.
        const [top, ...inner] = path.split("/");
        const group = await weights.get(top);
        const listed = group === null ? [] : namesOf((await group.attributes()).weight_names?.values ?? [], inner.join("/"));
        if (listed.length !== list.length) {
            missing.push(`layer "${path}" (${group === null ? "none in the file" : `${listed.length} in the file, ${list.length} here`})`);
            continue;
        }
        for (const [index, name] of list.entries()) {
            plan.push({ "variable": variableOf(names, layer.name, name), "dataset": await group.get(listed[index]), "keras": listed[index].replace(/:0$/, "") });
        }
    }
    if (missing.length > 0) {
        throw new Error(`Importing a Keras model: the file has no weights, or not as many, for ${missing.join(", ")}.`);
    }
    return plan;
}

// The plan of a TensorFlow.js model: its manifest's weights by the name of their layer (the part
// of their names before the first "/"), in order.
function tfjsPlan(layers, weights, names) {
    const plan = [];
    const missing = [];
    for (const [path, { layer, weights: ours }] of layers) {
        const list = flat(ours ?? []);
        const listed = weights.filter(({ name }) => name.startsWith(`${path}/`));
        if (list.length === 0) {
            continue;
        }
        if (listed.length !== list.length) {
            missing.push(`layer "${path}" (${listed.length} in the file, ${list.length} here)`);
            continue;
        }
        list.forEach((name, index) => plan.push({ "variable": variableOf(names, layer.name, name), "dataset": listed[index] }));
    }
    if (missing.length > 0) {
        throw new Error(`Importing a TensorFlow.js model: the file has no weights, or not as many, for ${missing.join(", ")}.`);
    }
    return plan;
}

/**
 * The plan of a Keras file's weights: [{ variable, dataset }] of `source`: of `kind` "keras" a .keras's
 * HDF5 root, "legacy" a legacy .h5's, "tfjs" a TensorFlow.js model's weights (read.js).
 */
export const weightsPlan = (layers, source, names, kind) => (kind === "legacy" ? legacyPlan(layers, source, names) : kind === "tfjs" ? tfjsPlan(layers, source, names) : kerasPlan(layers, source, names));

/**
 * Adam's or AdamW's state of a Keras file for the model's variables: { plan (more entries), step },
 * or null where the file holds none that fits. `plan` is the weights' plan, `order` the layers'
 * paths in the configuration's order, `graph` the model's.
 */
export async function adamState(root, plan, order, layers, graph, legacy) {
    const pathOf = new Map([...layers].map(([path, { layer }]) => [layer.name, path]));
    const rank = (entry) => order.indexOf(pathOf.get(entry.variable.split("/")[0]));
    const trainable = plan.filter((entry) => graph.getVariable(entry.variable).trainable).map((entry, index) => ({ ...entry, index })).sort((a, b) => rank(a) - rank(b) || a.index - b.index);
    const slots = (variable) => [`optimizer/${variable}/m`, `optimizer/${variable}/v`];
    if (!trainable.every(({ variable }) => slots(variable).every((name) => graph.variables.has(name)))) {
        return null;
    }
    if (legacy) {
        // optimizer_weights/<the optimizer's name>/<variable>_momentum, ..._velocity, iteration.
        const all = await root.get("optimizer_weights");
        const [first] = all === null ? [] : [...(await all.members()).keys()];
        const group = first === undefined ? null : await all.get(first);
        const iteration = group === null ? null : await group.get("iteration");
        if (!iteration) {
            return null;
        }
        const state = [];
        for (const { variable, keras } of trainable) {
            const [m, v] = await Promise.all(["momentum", "velocity"].map((part) => group.get(`${keras.replaceAll("/", "_")}_${part}`)));
            if (!m || !v) {
                return null;
            }
            state.push({ "variable": slots(variable)[0], "dataset": m }, { "variable": slots(variable)[1], "dataset": v });
        }
        return { "plan": state, "step": Number((await iteration.read()).values[0]) };
    }
    const vars = await root.get("optimizer/vars");
    const members = vars === null ? [] : [...(await vars.members()).keys()].sort((a, b) => Number(a) - Number(b));
    if (members.length !== 2 + 2 * trainable.length) {
        return null;
    }
    const datasets = await Promise.all(members.map((index) => vars.get(index)));
    const state = trainable.flatMap(({ variable }, index) => slots(variable).map((name, part) => ({ "variable": name, "dataset": datasets[2 + 2 * index + part] })));
    return { "plan": state, "step": Number((await datasets[0].read()).values[0]) };
}
