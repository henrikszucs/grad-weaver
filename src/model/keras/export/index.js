// Export to Keras 3 (Model.export(callback, { format: "keras" })): model.keras, a zip of
// metadata.json, config.json (the model's layers as Keras's configuration, config.js) and
// model.weights.h5 (each layer's weights at layers/<its key>/<part>/vars/<index>, the key its class
// in snake case counted in the configuration's order, as Keras keys them; in Keras's shapes: a
// depthwise kernel [..., channels, multiplier], attention's projections [features, heads, size]),
// written by the HDF5 writer. Keras's load_model() reads it. It needs the model's layers, which a
// model imported from a .gw or an ONNX file does not have; it writes no compile settings.

import { formats } from "../../../formats/load.js";
import { LAYERS } from "../layers/index.js";
import { snakeCase } from "../structure.js";
import { variableOf } from "../weights.js";
import { layerConfig, modelConfig } from "./config.js";

const encoder = new TextEncoder();

/** A weight of ours in the shape Keras gives it. */
export function kerasShape(className, name, shape, layer) {
    if ((className.startsWith("DepthwiseConv") && name === "kernel") || (className.startsWith("SeparableConv") && name === "depthwiseKernel")) {
        return [...shape.slice(0, -2), shape.at(-1) / layer.depthMultiplier, layer.depthMultiplier];
    }
    if (className === "MultiHeadAttention") {
        const [part, kind] = name.split("/");
        const size = part === "value" ? layer.valueDim ?? layer.keyDim : layer.keyDim;
        if (part === "output") {
            return kind === "kernel" ? [layer.heads, shape[0] / layer.heads, shape[1]] : shape;
        }
        return kind === "kernel" ? [shape[0], layer.heads, size] : [layer.heads, size];
    }
    return shape;
}

// The groups of a layer's weights (its table's), as the HDF5 tree's: { at, names }.
const groupsOf = (weights) => (weights.length === 0 || typeof weights[0] === "string" ? [{ "at": "", "names": weights }] : weights);

/**
 * The files of a model exported to Keras, an async generator of { file, chunk }: model.keras.
 * `built` is what model/build made of the model, `entries` its weights (savedModel()'s).
 */
export async function* writeKeras(built, entries) {
    if (!built.layers?.every(({ layer }) => layer !== undefined)) {
        throw new TypeError("Exporting to Keras: the model has no layers (it was imported from a GradWeaver file or an ONNX file); Keras's configuration is made of them.");
    }
    // The layers of a model that a Nested layer holds are the outer model's, named under it ("nested").
    const nested = built.layers.find((row) => row.nested !== undefined);
    if (nested !== undefined) {
        throw new TypeError(`Exporting to Keras: layer "${nested.nested}" holds a model (gw.layers.Nested), which this export does not write. Export the model in GradWeaver's format, ONNX or PyTorch's.`);
    }
    const { config, layers } = modelConfig(built.layers, built.outputLayers);
    const byName = new Map(entries.map((entry) => [entry.name, entry]));
    const names = [...byName.keys()];
    const counts = new Map();
    const tree = { "children": {} };
    for (const { object, className } of layers) {
        const base = snakeCase(className);
        const count = counts.get(base) ?? 0;
        counts.set(base, count + 1);
        const key = count === 0 ? base : `${base}_${count}`;
        const group = { "children": {} };
        tree.children[key] = group;
        if (className === "InputLayer") {
            continue;
        }
        for (const { at, "names": ours } of groupsOf(LAYERS[className].weights(layerConfig(object, className)))) {
            const vars = { "attributes": { "name": at ? `${object.name}_${at.split("/").at(-1)}` : object.name }, "children": {} };
            for (const [index, name] of ours.entries()) {
                const variable = variableOf(names, object.name, name);
                if (variable === null) {
                    throw new TypeError(`Exporting to Keras: layer "${object.name}" has no weight "${name}", which Keras's ${className} has.`);
                }
                const entry = byName.get(variable);
                vars.children[String(index)] = { "dtype": entry.dtype === "float32" || entry.dtype === "float64" || entry.dtype === "float16" ? entry.dtype : "float32", "shape": kerasShape(className, name, entry.shape, object), "values": entry.dtype === "bfloat16" ? Float32Array.from(await entry.values()) : await entry.values() };
            }
            // A part's vars below its path ("cell", "forward_layer/cell"), the layer's own at its group.
            let place = group;
            for (const part of at ? at.split("/") : []) {
                place.children[part] ??= { "children": {} };
                place = place.children[part];
            }
            place.children.vars = vars;
        }
    }
    const { writeHdf5, writeZip } = await formats();
    const weights = writeHdf5({ "children": { "layers": tree, "vars": { "attributes": { "name": "functional" }, "children": {} } } });
    const metadata = { "keras_version": "3.0.0", "date_saved": new Date().toISOString().replace("T", "@").slice(0, 19) };
    for await (const chunk of writeZip([
        { "name": "metadata.json", "bytes": encoder.encode(JSON.stringify(metadata)) },
        { "name": "config.json", "bytes": encoder.encode(JSON.stringify(config)) },
        { "name": "model.weights.h5", "bytes": weights }
    ])) {
        yield { "file": "model.keras", chunk };
    }
}
