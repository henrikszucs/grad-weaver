// Model.importWeights() of a Keras 3 file (.keras) into a model of one's own, in Keras's layout: each
// of the model's layers takes the weights of the Keras layer of its name (its path of names, or
// its last name where that is unique), in the order Keras keeps them (layers/), our layer's class
// telling which; with `strict`, every layer with weights must be in the file and every layer of the
// file in the model.

import { keptValues } from "../weights.js";
import * as layerClasses from "../../layers/index.js";
import { openKeras } from "./index.js";
import { LAYERS } from "./layers/index.js";
import { kerasVars } from "./weights.js";

// Our layers' type names -> their Keras class names.
const CLASSES = new Map(Object.values(layerClasses).filter((type) => type?.typeName && type.className).map((type) => [type.typeName, type.className]));

/** Copies a .keras file's weights into a model: `built` what model/build made of it, `store` its variables. */
export async function importKerasWeights(built, store, source, { strict }) {
    const { weights } = await openKeras(source);
    const vars = await kerasVars(weights);
    const byLast = new Map();
    for (const path of vars.keys()) {
        const last = path.split("/").at(-1);
        byLast.set(last, byLast.has(last) ? null : path);
    }
    const plan = [];
    const missing = [];
    const used = new Set();
    for (const { prefix, type } of built.layers ?? []) {
        const names = [...built.graph.variables.keys()].filter((name) => name.startsWith(`${prefix}/`));
        if (names.length === 0) {
            continue;
        }
        const table = LAYERS[CLASSES.get(type)];
        const path = vars.has(prefix) ? prefix : byLast.get(prefix);
        if (table === undefined || !path) {
            missing.push(`${prefix} (${table === undefined ? `a ${CLASSES.get(type) ?? type} layer, which this layout does not know` : "not in the file"})`);
            continue;
        }
        const order = table.weights({}).filter((name) => names.includes(`${prefix}/${name}`));
        const datasets = vars.get(path);
        if (datasets.length !== order.length) {
            missing.push(`${prefix} (${datasets.length} weights in the file, ${order.length} here)`);
            continue;
        }
        used.add(path);
        order.forEach((name, index) => plan.push({ "variable": `${prefix}/${name}`, "dataset": datasets[index] }));
    }
    const extra = [...vars.keys()].filter((path) => !used.has(path) && vars.get(path).length > 0);
    if (strict && (missing.length > 0 || extra.length > 0)) {
        throw new Error(`importWeights(): the weights of the file and of this model differ.${missing.length ? ` Not in the file: ${missing.join(", ")}.` : ""}${extra.length ? ` Not in this model: ${extra.join(", ")}.` : ""} Pass { strict: false } to copy those that match.`);
    }
    for (const { variable, dataset } of plan) {
        const { values } = await dataset.read();
        const target = built.graph.getVariable(variable);
        if (values.length !== target.shape.reduce((product, size) => product * size, 1)) {
            throw new RangeError(`importWeights(): variable "${variable}" has shape ${JSON.stringify(target.shape)} in this model, but ${JSON.stringify(dataset.shape)} in the file.`);
        }
        store.place(variable, keptValues(values, "float32", target.masterDType));
    }
}

/** The tensors of a .keras file for readTensors(): its layers' weights at "<layer path>/<index>". */
export async function kerasTensors(source) {
    const { weights } = await openKeras(source);
    const vars = await kerasVars(weights);
    const entries = [...vars].flatMap(([path, datasets]) => datasets.map((dataset, index) => ({ "key": `${path}/${index}`, dataset })));
    return {
        "keys": entries.map(({ key }) => key),
        "read": async (wanted, take) => {
            for (const { key, dataset } of entries.filter((entry) => wanted(entry.key))) {
                const { values, shape, dtype } = await dataset.read();
                await take(key, { "dtype": dtype === "float16" ? "float32" : dtype, shape, values });
            }
        },
        "metadata": {},
        "close": () => {}
    };
}
