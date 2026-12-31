// Export to TensorFlow.js's layers format (Model.export(callback, { format: "tfjs" })): model.json,
// its modelTopology the model's Keras configuration (../keras/export/config.js) in Keras 2's
// dialect, which TensorFlow.js reads (batch_input_shape, inbound nodes as lists, dtypes as
// strings), and its weightsManifest; and group1-shard1of1.bin, the weights one after another,
// named as TensorFlow.js names a layer's ("conv/kernel", "norm/moving_mean") and in Keras's shapes.
// tf.loadLayersModel() reads it. A layer whose weights TensorFlow.js keeps in parts (Bidirectional,
// TimeDistributed, MultiHeadAttention) is refused by name.

import { kerasShape } from "../keras/export/index.js";
import { layerConfig, modelConfig } from "../keras/export/config.js";
import { LAYERS } from "../keras/layers/index.js";
import { variableOf } from "../keras/weights.js";
import { VERSION } from "../../version.js";

// Our weights' names -> Keras's (a depthwise convolution's kernel is its depthwise_kernel).
const NAMES = { "kernel": "kernel", "bias": "bias", "recurrentKernel": "recurrent_kernel", "gamma": "gamma", "beta": "beta", "movingMean": "moving_mean", "movingVariance": "moving_variance", "depthwiseKernel": "depthwise_kernel", "pointwiseKernel": "pointwise_kernel", "embeddings": "embeddings", "alpha": "alpha", "scale": "scale" };
const PARTS = new Set(["Bidirectional", "TimeDistributed", "MultiHeadAttention"]);
const encoder = new TextEncoder();

// A Keras 3 layer entry in Keras 2's dialect.
function dialect2({ class_name: className, config, name, inbound_nodes: nodes }) {
    const own = { ...config };
    if (className === "InputLayer") {
        own.batch_input_shape = own.batch_shape;
        delete own.batch_shape;
    }
    const history = (value) => (Array.isArray(value) ? value.flatMap(history) : [[...value.config.keras_history, {}]]);
    return { "class_name": className, "config": own, name, "inbound_nodes": nodes.map((node) => history(node.args)) };
}

/**
 * The files of a model exported to TensorFlow.js, an async generator of { file, chunk }: model.json,
 * then group1-shard1of1.bin. `built` is what model/build made of the model, `entries` its weights.
 */
export async function* writeTfjs(built, entries) {
    if (!built.layers?.every(({ layer }) => layer !== undefined)) {
        throw new TypeError("Exporting to TensorFlow.js: the model has no layers (it was imported from a GradWeaver file or an ONNX file); TensorFlow.js's configuration is made of them.");
    }
    const nested = built.layers.find((row) => row.nested !== undefined);
    if (nested !== undefined) {
        throw new TypeError(`Exporting to TensorFlow.js: layer "${nested.nested}" holds a model (gw.layers.Nested), which this export does not write. Export the model in GradWeaver's format, ONNX or PyTorch's.`);
    }
    const { config, layers } = modelConfig(built.layers, built.outputLayers);
    const byName = new Map(entries.map((entry) => [entry.name, entry]));
    const names = [...byName.keys()];
    const specs = [];
    const parts = [];
    for (const { object, className } of layers.filter((layer) => layer.className !== "InputLayer")) {
        if (PARTS.has(className)) {
            throw new TypeError(`Exporting to TensorFlow.js: layer "${object.name}" is a ${className}, whose weights this export does not write.`);
        }
        // A recurrent layer's weights are its cell's group, named after the layer in TensorFlow.js.
        const groups = LAYERS[className].weights(layerConfig(object, className));
        const weights = groups.length === 0 || typeof groups[0] === "string" ? groups : groups.flatMap(({ "names": list }) => list);
        for (const name of weights) {
            const variable = variableOf(names, object.name, name);
            const entry = byName.get(variable);
            const kerasName = className.startsWith("DepthwiseConv") && name === "kernel" ? "depthwise_kernel" : NAMES[name];
            const values = Float32Array.from(await entry.values());
            specs.push({ "name": `${object.name}/${kerasName}`, "shape": kerasShape(className, name, entry.shape, object), "dtype": "float32" });
            parts.push(new Uint8Array(values.buffer));
        }
    }
    const topology = { ...config, "config": { ...config.config, "layers": config.config.layers.map(dialect2) }, "keras_version": "2.15.0", "backend": "tensorflow" };
    delete topology.module;
    delete topology.registered_name;
    const json = {
        "format": "layers-model", "generatedBy": `GradWeaver ${VERSION}`, "convertedBy": null,
        "modelTopology": topology, "weightsManifest": [{ "paths": ["group1-shard1of1.bin"], "weights": specs }]
    };
    yield { "file": "model.json", "chunk": encoder.encode(JSON.stringify(json)) };
    for (const part of parts) {
        yield { "file": "group1-shard1of1.bin", "chunk": part };
    }
}
