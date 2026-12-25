// Model.importWeights() of Keras 3's weights (a .keras file's, or a .weights.h5) into a model of
// one's own, in Keras's layout: each of the model's layers takes the weights of the Keras layer of
// its name (the "vars" group's attribute), or, for a layer whose weights are in its parts' groups
// (recurrent cells, attention's projections), of the group Keras keys as it counts layers (the
// class in snake case, counted in the model's order of layers); in the order Keras keeps them
// (layers/). With `strict`, every layer with weights must be found. And readTensors() of Keras's
// files: a .keras's or .weights.h5's layers at "<layer path>/<index>", a legacy .h5's weights
// by their names ("dense/kernel").

import { keptValues } from "../weights.js";
import * as layerClasses from "../../layers/index.js";
import { openKeras } from "./index.js";
import { LAYERS } from "./layers/index.js";
import { snakeCase } from "./structure.js";
import { kerasPlan, kerasVars, variableOf } from "./weights.js";

// Our layers' type names -> their Keras class names.
const CLASSES = new Map(Object.values(layerClasses).filter((type) => type?.typeName && type.className).map((type) => [type.typeName, type.className]));

/** The weights' root group of a Keras file: a .keras's model.weights.h5, or the HDF5 file itself. */
async function weightsRoot(source, format, openHdf5) {
    return format === "keras" ? (await openKeras(source)).weights : openHdf5(source, "Keras weights file");
}

/** Copies Keras 3 weights (`format` "keras" or "hdf5") into a model: `built` what model/build made of it, `store` its variables. */
export async function importKerasWeights(built, store, source, { strict, format, openHdf5 }) {
    const root = await weightsRoot(source, format, openHdf5);
    if (format === "hdf5" && (await root.get("layers")) === null) {
        throw new TypeError("importWeights(): this HDF5 file is not Keras 3's weights (it has no group \"layers\"); a legacy .h5 is read with gw.data.readTensors().");
    }
    const vars = await kerasVars(root);
    // A layer of a nested model ("inner/conv") is found by its last name too, where no other has it.
    const byLast = new Map();
    for (const path of vars.keys()) {
        const last = path.split("/").at(-1);
        byLast.set(last, byLast.has(last) ? null : path);
    }
    const names = [...built.graph.variables.keys()];
    const counts = new Map();
    const layers = new Map();
    const missing = [];
    for (const { prefix, type } of built.layers ?? []) {
        const className = CLASSES.get(type) ?? type;
        const base = snakeCase(className);
        const count = counts.get(base) ?? 0;
        counts.set(base, count + 1);
        const table = Object.hasOwn(LAYERS, className) ? LAYERS[className] : undefined;
        const own = names.filter((name) => name.startsWith(`${prefix}/`));
        if (own.length === 0) {
            continue;
        }
        if (table === undefined) {
            missing.push(`${prefix} (a ${className} layer, which this layout does not know)`);
            continue;
        }
        // Our variables in Keras's order, those the layer has; its group by its name, else by its key.
        const groups = table.weights({});
        const shaped = typeof groups[0] === "string" || groups.length === 0 ? [{ "at": "", "names": groups }] : groups;
        const kept = shaped.map(({ at, names: list }) => ({ at, "names": list.filter((name) => variableOf(names, prefix, name) !== null) }));
        const path = vars.has(prefix) ? prefix : byLast.get(prefix);
        const named = Boolean(path) && kept.length === 1 && kept[0].at === "";
        layers.set(prefix, { "layer": { "name": prefix }, "key": named ? null : count === 0 ? base : `${base}_${count}`, "weights": kept, named, path });
    }
    if (strict && missing.length > 0) {
        throw new Error(`importWeights(): the weights of the file and of this model differ. Not in the file: ${missing.join(", ")}. Pass { strict: false } to copy those that match.`);
    }
    const plan = [];
    for (const [prefix, entry] of layers) {
        if (entry.named) {
            const datasets = vars.get(entry.path);
            if (datasets.length !== entry.weights[0].names.length) {
                throw new Error(`importWeights(): layer "${prefix}" has ${entry.weights[0].names.length} weights here and ${datasets.length} in the file.`);
            }
            entry.weights[0].names.forEach((name, index) => plan.push({ "variable": variableOf(names, prefix, name), "dataset": datasets[index] }));
        } else {
            plan.push(...await kerasPlan(new Map([[prefix, entry]]), root, names));
        }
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

// A legacy .h5's weights: model_weights/<layer>/<weight name>, by the names its attributes list.
async function legacyEntries(root) {
    const weights = await root.get("model_weights") ?? root;
    const entries = [];
    for (const layer of (await weights.attributes()).layer_names?.values ?? [...(await weights.members()).keys()]) {
        const group = await weights.get(layer);
        for (const name of (await group?.attributes())?.weight_names?.values ?? []) {
            entries.push({ "key": name.replace(/:0$/, ""), "dataset": await group.get(name) });
        }
    }
    return entries;
}

/** The tensors of a Keras file for readTensors(): `format` "keras" or "hdf5" (a .weights.h5 or a legacy .h5). */
export async function kerasTensors(source, format, openHdf5) {
    const root = await weightsRoot(source, format, openHdf5);
    const isLegacy = format === "hdf5" && (await root.get("layers")) === null;
    const entries = isLegacy ? await legacyEntries(root)
        : [...await kerasVars(root)].flatMap(([path, datasets]) => datasets.map((dataset, index) => ({ "key": `${path}/${index}`, dataset })));
    return {
        "keys": entries.map(({ key }) => key),
        "read": async (wanted, take) => {
            for (const { key, dataset } of entries.filter((entry) => wanted(entry.key))) {
                if (dataset === null) {
                    throw new TypeError(`The Keras file is damaged: it names weight "${key}", which it does not hold.`);
                }
                const { values, shape, dtype } = await dataset.read();
                await take(key, { "dtype": dtype === "float16" ? "float32" : dtype, shape, values });
            }
        },
        "metadata": {},
        "close": () => {}
    };
}
