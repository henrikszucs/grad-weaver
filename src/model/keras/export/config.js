// A model's layers as a Keras 3 configuration (config.json of a .keras): a Functional model of
// InputLayers and each layer of ours under its Keras class (its static className), its options
// read back through the import's tables (../layers/: our option -> its Keras key; an activation
// by its Keras name, a regularizer as { class_name, config }; initializers left to Keras's
// defaults, since the weights are written), its inbound nodes from its sources (a shared layer
// once, a node per use); the outputs predict() gives (an output's prediction where it has one).
// What Keras has no counterpart for (a layer, an activation) is refused by name.

import { nameOf } from "../../../activations/index.js";
import { layerState, TIED } from "../../../layers/layer.js";
import { L1, L1L2, L2 } from "../../../regularizers/index.js";
import { LAYERS } from "../layers/index.js";

// Ours -> Keras's activations (the tanh GELU has no name in Keras).
const ACTIVATIONS = {
    "linear": "linear", "relu": "relu", "sigmoid": "sigmoid", "softmax": "softmax", "tanh": "tanh", "geluExact": "gelu", "silu": "silu",
    "leakyRelu": "leaky_relu", "elu": "elu", "selu": "selu", "softplus": "softplus", "softsign": "softsign", "hardSigmoid": "hard_sigmoid",
    "hardSilu": "hard_silu", "mish": "mish", "exp": "exponential"
};
// Keras layers whose padding or cropping is of one axis.
const ONE_AXIS = new Set(["ZeroPadding1D", "Cropping1D"]);
// The layers that take their inputs as one list.
const LISTS = new Set(["Add", "Subtract", "Multiply", "Average", "Maximum", "Minimum", "Concatenate", "Dot", "Attention", "AdditiveAttention"]);
// Options of ours that are PyTorch's, which Keras's layers lack: the option, the value that is
// Keras's, and the property the layer keeps it in where that is not the option's name.
const PYTORCH_ONLY = [["paddingMode", "zeros"], ["ceilMode", false], ["countPadding", false], ["recurrentBias", false],
    ["movingVariance", "batch", "averagedVariance"]];

const fail = (what) => new TypeError(`Exporting to Keras: ${what}.`);

// A value of ours as Keras writes it, of the option `ours`.
function kerasValue(value, ours, layer) {
    if (typeof value === "function") {
        const name = ACTIVATIONS[nameOf(value)];
        if (name === undefined) {
            throw fail(`layer "${layer}" has an activation that Keras has no name for (${nameOf(value) ?? "a function of its own"})`);
        }
        return name;
    }
    if (value instanceof L1L2) {
        return { "module": "keras.regularizers", "class_name": "L1L2", "config": { "l1": value.l1, "l2": value.l2 }, "registered_name": null };
    }
    if (value instanceof L1 || value instanceof L2) {
        const key = value instanceof L1 ? "l1" : "l2";
        return { "module": "keras.regularizers", "class_name": key.toUpperCase(), "config": { [key]: value[key] }, "registered_name": null };
    }
    return ours.endsWith("Initializer") ? undefined : value;
}

/** A layer's Keras configuration, from its table (its options read back), and `extra` of the class's own. */
export function layerConfig(layer, className) {
    const table = LAYERS[className];
    if (table === undefined) {
        throw fail(`layer "${layer.name}" is a ${className}, which this export does not write`);
    }
    // What Keras's layer of the class cannot do.
    if (layer[TIED]) {
        throw fail(`layer "${layer.name}" is tied to the table of layer "${layer[TIED].name}" ("tiedTo"), which Keras's ${className} has no option for`);
    }
    if (layer.rotary) {
        throw fail(`layer "${layer.name}" has rotary positions ("rotary"), which Keras's ${className} has not`);
    }
    for (const [option, plain, property = option] of PYTORCH_ONLY) {
        if (layer[property] !== undefined && layer[property] !== plain) {
            throw fail(`layer "${layer.name}" has "${option}" ${JSON.stringify(layer[property])}, which Keras's ${className} has no option for`);
        }
    }
    // A convolution's or a pooling's padding of numbers (ZeroPadding's padding is its own). Zeros
    // padded before a convolution are its own; before a pool, they would be among its values.
    if (Array.isArray(layer.padding) && ("kernelSize" in layer || "poolSize" in layer)) {
        const instead = "kernelSize" in layer ? ": a ZeroPadding layer before it, with padding \"valid\", does what it does" : "";
        throw fail(`layer "${layer.name}" pads by numbers ("padding"), which Keras's ${className} cannot${instead}`);
    }
    const config = { "name": layer.name, "trainable": layer.trainable ?? true, "dtype": "float32" };
    const written = new Set();
    for (const [key, rule] of Object.entries(table.spec)) {
        if (!Array.isArray(rule) || rule[0] === null || written.has(rule[0])) {
            continue;
        }
        const value = kerasValue(layer[rule[0]], rule[0], layer.name);
        if (value !== undefined && value !== null) {
            // Keras's layers of one axis take the axis's pair alone, not a pair per axis.
            config[key] = ONE_AXIS.has(className) && Array.isArray(value) && Array.isArray(value[0]) ? value[0] : value;
            written.add(rule[0]);
        }
    }
    // The inner layer of a wrapper, as its own configuration.
    if (className === "Bidirectional" || className === "TimeDistributed") {
        const inner = layer.layer ?? layer.forwardLayer;
        config.layer = { "module": "keras.layers", "class_name": inner.constructor.className, "config": layerConfig(inner, inner.constructor.className), "registered_name": null };
    }
    return config;
}

/**
 * The uses of a model's layers (built.layers' objects) in the order Keras gives a Functional
 * model's layers when it loads one (map_graph() of keras/src/ops/function.py), which its weights
 * file is keyed by: each node found depth first from the outputs, its depth the longest way to an
 * output, the layers by depth from the inputs, and of one depth in the order first found.
 */
function kerasOrder(described, outputs) {
    const original = (layer) => layerState(layer).original;
    const sources = (layer) => (layerState(layer).input ? [] : layerState(layer).sources.map((reference) => reference.layer));
    const found = new Map();
    const finished = new Set();
    const decreasing = [];
    const visit = (layer) => {
        if (finished.has(layer)) {
            return;
        }
        if (!found.has(original(layer))) {
            found.set(original(layer), found.size);
        }
        sources(layer).forEach(visit);
        finished.add(layer);
        decreasing.push(layer);
    };
    outputs.forEach((output) => visit(output.layer ?? output));
    const nodeDepths = new Map();
    const depths = new Map();
    for (const node of [...decreasing].reverse()) {
        const depth = Math.max(nodeDepths.get(node) ?? 0, depths.get(original(node)) ?? 0);
        depths.set(original(node), depth);
        nodeDepths.set(node, depth);
        for (const parent of sources(node)) {
            nodeDepths.set(parent, Math.max(depth + 1, nodeDepths.get(parent) ?? 0));
        }
    }
    const rank = (layer) => [-(depths.get(original(layer)) ?? 0), found.get(original(layer)) ?? Infinity];
    return [...described].sort((a, b) => {
        const [x, y] = [rank(a.layer), rank(b.layer)];
        return x[0] - y[0] || x[1] - y[1];
    });
}

/**
 * The Keras configuration of a model's layers: { config (config.json's model), layers: [{ object,
 * className, name }] in the configuration's order (the originals of shared layers once) }.
 * `described` is built.layers, `outputs` the layers or layer outputs predict() gives.
 */
export function modelConfig(described, outputs) {
    const order = [];
    const uses = new Map();
    const nodes = new Map();
    const shapes = new Map(described.map(({ layer, shapes }) => [layer, shapes]));
    // [original's name, its node of this use, the tensor] of a layer or layer.output(index).
    const history = (reference) => {
        const { layer, index = 0 } = reference.layer ? reference : { "layer": reference };
        const original = layerState(layer).original;
        return [original.name, uses.get(layer), index];
    };
    const tensor = (reference) => ({ "class_name": "__keras_tensor__", "config": { "shape": [null, ...(shapes.get(reference.layer ?? reference)?.[reference.index ?? 0] ?? []).slice(1)], "dtype": "float32", "keras_history": history(reference) } });
    // Uses in our order (a node's number is its use's), the layers then written in Keras's.
    for (const { layer } of described) {
        const state = layerState(layer);
        const original = state.original;
        uses.set(layer, nodes.get(original)?.length ?? 0);
        if (state.input) {
            order.push({ "object": layer, "className": "InputLayer", "name": layer.name });
            nodes.set(original, []);
            continue;
        }
        const className = original.constructor.className;
        if (!nodes.has(original)) {
            order.push({ "object": original, className, "name": original.name });
            nodes.set(original, []);
        }
        const inputs = state.sources.map(tensor);
        const kwargs = className === "MultiHeadAttention" && original.causal ? { "use_causal_mask": true } : {};
        nodes.get(original).push({ "args": LISTS.has(className) ? [inputs] : inputs, kwargs });
    }
    const keras = kerasOrder(described, outputs).map(({ layer }) => (layerState(layer).input ? layer : layerState(layer).original));
    order.sort((a, b) => keras.indexOf(a.object) - keras.indexOf(b.object));
    const entry = ({ object, className, name }) => (className === "InputLayer"
        ? { "module": "keras.layers", "class_name": "InputLayer", "config": { "batch_shape": [null, ...layerState(object).input.shape], "dtype": layerState(object).input.dtype, "name": name }, "registered_name": null, name, "inbound_nodes": [] }
        : { "module": "keras.layers", "class_name": className, "config": layerConfig(object, className), "registered_name": null, name, "inbound_nodes": nodes.get(object) });
    const inputs = order.filter(({ className }) => className === "InputLayer").map(({ name }) => [name, 0, 0]);
    return {
        "config": {
            "module": "keras.src.models.functional", "class_name": "Functional", "registered_name": "Functional",
            "config": { "name": "functional", "trainable": true, "layers": order.map(entry), "input_layers": inputs, "output_layers": outputs.map(history) }
        },
        "layers": order
    };
}
