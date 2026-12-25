// A Keras model's structure as our layers: a Functional model's layers connected as its inbound
// nodes say (each node's inputs by [layer, node, tensor] of the layers before it), a Sequential
// one's in order, a nested model (a Functional or Sequential layer of another) inlined with its
// inputs those its node is given, a layer called again (a shared one) connected again through
// share(). Each Keras layer is made once (layers/, by class), named as in Keras (a nested model's
// layer whose name is taken prefixed with its model's), and kept by its path of names ("inner/dense")
// with the key of its group in Keras's weights file (`key`: its class in snake case, counted within
// its model, "dense_1"; a nested model's layers below its own, "functional/layers/dense"). What we cannot make goes into `problems`, every one, and is passed over.

import { resolve as resolveActivation } from "../../activations/index.js";
import { Activation, Input } from "../../layers/index.js";
import { dtypeOf, layerEntry, optionsOf, shapeOf } from "./config.js";
import { LAYERS } from "./layers/index.js";

const MODELS = new Set(["Functional", "Sequential", "Model"]);

/** A class name in snake case, as Keras names the groups of its weights file ("MultiHeadAttention" -> "multi_head_attention"). */
export const snakeCase = (name) => name.replace(/\W+/g, "").replace(/(.)([A-Z][a-z]+)/g, "$1_$2").replace(/([a-z])([A-Z])/g, "$1_$2").toLowerCase();

// The keys of a model's layers in Keras's weights file, by name: each class's snake case, counted.
function keysOf(entries) {
    const counts = new Map();
    return new Map(entries.map(({ className, name }) => {
        const base = snakeCase(className);
        const count = counts.get(base) ?? 0;
        counts.set(base, count + 1);
        return [name, count === 0 ? base : `${base}_${count}`];
    }));
}

/**
 * Builds a Keras model configuration ({ class_name, config }): { inputs (our Input layers),
 * outputs (layers or layer outputs), layers (path -> { layer, entry, weights: our variable names
 * in Keras's order }) }. `problems` collects what is not made; `custom` maps a registered name to
 * (config) => a layer of the user's.
 */
export function buildStructure(model, problems, custom = {}) {
    const made = new Map();
    // Each connected layer's Keras entry and sources (for scoresFor()).
    const connected = new Map();
    const taken = new Set();
    const uses = new Map();
    const inputs = [];

    // The layer of a path, made the first time; a twin of it (share()) each time after.
    const layerOf = (entry, path, key) => {
        if (!made.has(path)) {
            const { className, name, config, registeredName } = entry;
            // Own entries only: a class named "toString" is none of the caller's.
            const own = [registeredName, className].filter((key) => typeof key === "string" && Object.hasOwn(custom, key)).map((key) => custom[key])[0];
            const table = Object.hasOwn(LAYERS, className) ? LAYERS[className] : undefined;
            if (own === undefined && table === undefined) {
                problems.push(`${className} "${name}"${className === "Lambda" ? " (Python code, which is never run)" : ""}`);
                made.set(path, null);
            } else {
                const unique = taken.has(name) ? path.replaceAll("/", "_") : name;
                taken.add(unique);
                // A call's own arguments (attention's use_causal_mask), which the entry may take as options.
                const called = table?.kwargs?.(entry.inbound[0]?.kwargs ?? {}, problems, `${className} "${name}"`) ?? {};
                if (own === undefined && table.kwargs === undefined) {
                    // No other layer's call takes arguments here: one that is set (training=True) is not read.
                    const set = entry.inbound.flatMap((node) => Object.entries(node.kwargs ?? {}).filter(([, value]) => value !== null && value !== false).map(([key]) => key));
                    [...new Set(set)].forEach((key) => problems.push(`${className} "${name}": its call's argument ${key}`));
                }
                const inner = (layerConfig) => innerLayer(layerConfig, problems);
                const layer = own ? own(config) : table.make({ ...optionsOf(className, unique, config, table.spec, problems), ...called }, config, inner);
                made.set(path, { layer, entry, key, "weights": own ? null : table.weights(config) });
            }
        }
        const found = made.get(path);
        if (found === null) {
            return null;
        }
        const count = uses.get(path) ?? 0;
        uses.set(path, count + 1);
        return count === 0 ? found.layer : found.layer.share();
    };

    // The outputs of a model's configuration on `given` inputs (null at the top: made of its
    // InputLayers); `prefix` its path of names, `keyPrefix` its key in the weights file.
    const run = (modelEntry, given, prefix, keyPrefix = "") => {
        const { config } = modelEntry;
        const outputs = new Map();
        const pathOf = (name) => (prefix ? `${prefix}/${name}` : name);
        const entries = (config.layers ?? []).map(layerEntry);
        const keys = keysOf(entries);
        const keyOf = (name) => (keyPrefix ? `${keyPrefix}/layers/${keys.get(name)}` : keys.get(name));
        // A layer made even where its sources failed, so that its own problems are listed too.
        const call = (entry, sources) => {
            if (MODELS.has(entry.className)) {
                return sources.some((source) => source === null) ? [null] : run({ "class_name": entry.className, "config": entry.config }, sources, pathOf(entry.name), keyOf(entry.name));
            }
            const layer = layerOf(entry, pathOf(entry.name), keyOf(entry.name));
            if (layer === null || sources.some((source) => source === null)) {
                return [null];
            }
            connected.set(layer, { entry, sources });
            return [layer.connect(...sources)];
        };
        if (modelEntry.class_name === "Sequential") {
            let x = given?.[0] ?? null;
            for (const entry of entries) {
                if (entry.className === "InputLayer") {
                    x ??= inputOf(entry, inputs);
                    continue;
                }
                x ??= inputOf({ "name": `${entry.name}_input`, "config": entry.config, "className": "InputLayer" }, inputs);
                [x] = call(entry, [x]);
            }
            return [x];
        }
        // Each node computed when asked for, its inputs first: Keras 2 lists a shared layer before
        // the layers its later nodes read.
        const inputNames = listOf(config.input_layers).map(([name]) => name);
        const byName = new Map(entries.map((entry) => [entry.name, entry]));
        for (const name of inputNames) {
            const entry = byName.get(name);
            if (entry !== undefined) {
                outputs.set(`${name}:0`, [given ? given[inputNames.indexOf(name)] ?? null : inputOf(entry, inputs)]);
            }
        }
        const resolving = new Set();
        const outputOf = ([name, at, tensor]) => {
            const key = `${name}:${at}`;
            if (!outputs.has(key)) {
                const entry = byName.get(name);
                if (entry === undefined || resolving.has(key) || entry.inbound[at] === undefined) {
                    return null;
                }
                resolving.add(key);
                outputs.set(key, call(entry, entry.inbound[at].tensors.map(outputOf)));
            }
            return outputs.get(key)[tensor] ?? null;
        };
        return listOf(config.output_layers).map(outputOf);
    };

    const outputs = run(model, null, "");
    return { inputs, outputs, connected, "layers": new Map([...made].filter(([, value]) => value !== null)) };
}

/**
 * Where a loss wants the scores of an output that ends in softmax or sigmoid (`needs`, per output,
 * compile.js; decisions 10 and 12 of the model formats plan): { outputs, predictions }, the
 * activation's input the output and its result the prediction, a Dense's or a convolution's own
 * activation moved into an Activation layer after it; null predictions where nothing moves. An
 * output that does not end in what its loss needs goes into `problems` (and nothing moves), unless
 * `lenient` (losses of the user's, which take whatever the output is).
 */
export function scoresFor({ outputs, connected }, needs, problems, lenient = false) {
    // What each output's end is: "own" (a layer's activation), "layer" (an activation layer), or null.
    const ends = outputs.map((output, index) => {
        const activation = needs[index];
        const found = connected.get(output);
        if (!activation || output === null || found === undefined) {
            return null;
        }
        const { entry } = found;
        if (entry.config.activation === activation && entry.className !== "Activation") {
            // The activation cannot move after a layer that others read too: they would get scores.
            if ([...connected.values()].some(({ sources }) => sources.includes(output))) {
                if (!lenient) {
                    problems.push(`the loss of output ${index} takes probabilities, and the output's layer, which gives them, is read by another layer too`);
                }
                return null;
            }
            return "own";
        }
        if ((entry.className === "Activation" && entry.config.activation === activation) || (entry.className === "Softmax" && activation === "softmax" && [-1, undefined].includes(entry.config.axis))) {
            return "layer";
        }
        if (!lenient) {
            problems.push(`the loss of output ${index} takes probabilities, which the output does not give as a ${activation} at its end`);
        }
        return null;
    });
    const predictions = outputs.map(() => null);
    if (problems.length > 0) {
        return { outputs, predictions };
    }
    const scores = outputs.map((output, index) => {
        if (ends[index] === "own") {
            output.activation = resolveActivation("linear");
            predictions[index] = new Activation({ "activation": needs[index], "name": `${output.name}_${needs[index]}` }).connect(output);
        } else if (ends[index] === "layer") {
            predictions[index] = output;
            return connected.get(output).sources[0];
        }
        return output;
    });
    return { "outputs": scores, predictions };
}

// A layer inside another (Bidirectional's, TimeDistributed's), of its { class_name, config }.
function innerLayer({ class_name: className, config }, problems) {
    const table = Object.hasOwn(LAYERS, className) ? LAYERS[className] : undefined;
    if (table === undefined) {
        problems.push(`${className} "${config?.name}" (inside another layer)`);
        return null;
    }
    const options = optionsOf(className, undefined, config, table.spec, problems);
    delete options.name;
    return table.make(options, config, (inner) => innerLayer(inner, problems));
}

// [layer, node, tensor] references: one, or a list of them (Keras writes one alone unwrapped).
const listOf = (value) => (Array.isArray(value?.[0]) ? value : value ? [value] : []);

// An Input of an InputLayer's configuration (or of a first layer's batch_input_shape), added to `inputs`.
function inputOf(entry, inputs) {
    const shape = shapeOf(entry.config) ?? entry.config.build_config?.input_shape?.slice(1);
    if (!shape || shape.some((size) => size === null)) {
        throw new TypeError(`Importing a Keras model: input "${entry.name}" has ${shape ? `a size that is not fixed (${JSON.stringify([null, ...shape])})` : "no shape"}; GradWeaver's inputs have fixed sizes but for the batch.`);
    }
    const input = new Input({ "shape": shape, "name": entry.name, "dtype": dtypeOf(entry.config.dtype) });
    inputs.push(input);
    return input;
}
