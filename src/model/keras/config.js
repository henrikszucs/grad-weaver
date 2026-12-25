// Keras's configuration of a layer, read in either dialect (decision 8 of the model formats plan):
// Keras 3 (.keras: batch_shape, dtype as a DTypePolicy, "module" and "registered_name" beside a
// class, inbound nodes of { args, kwargs } with keras tensors) and Keras 2 (legacy .h5 and
// TensorFlow.js: batch_input_shape, dtype as a string, initializers and regularizers as
// { class_name, config }, inbound nodes of [layer, node, tensor, kwargs] lists), told from the
// configuration itself. And what every layer's options share: the activations, initializers and
// regularizers by their Keras names, shapes, and options held to what is known, every unknown
// option or value collected (`problems`) so that one error lists them all.

import { L1, L1L2, L2 } from "../../regularizers/index.js";
import * as initializers from "../../initializers/index.js";

// Keras's activations by name -> ours (Keras's gelu is the exact one, its default).
const ACTIVATIONS = {
    // Without a prototype: a name of a file ("constructor") is no entry.
    "__proto__": null,
    "linear": "linear", "relu": "relu", "sigmoid": "sigmoid", "softmax": "softmax", "tanh": "tanh", "gelu": "geluExact",
    "silu": "silu", "swish": "silu", "leaky_relu": "leakyRelu", "elu": "elu", "selu": "selu", "softplus": "softplus",
    "softsign": "softsign", "hard_sigmoid": "hardSigmoid", "hard_silu": "hardSilu", "hard_swish": "hardSilu", "mish": "mish",
    "exponential": "exp"
};

const INITIALIZERS = {
    "Zeros": "Zeros", "Ones": "Ones", "GlorotUniform": "GlorotUniform", "GlorotNormal": "GlorotNormal", "HeNormal": "HeNormal",
    "HeUniform": "HeUniform", "LecunNormal": "LecunNormal", "LecunUniform": "LecunUniform", "Orthogonal": "Orthogonal",
    "zeros": "Zeros", "ones": "Ones", "glorot_uniform": "GlorotUniform", "glorot_normal": "GlorotNormal", "he_normal": "HeNormal",
    "he_uniform": "HeUniform", "lecun_normal": "LecunNormal", "lecun_uniform": "LecunUniform", "orthogonal": "Orthogonal"
};

/**
 * The layer entries of a model's configuration, in either dialect: { className, name, config,
 * inbound, registeredName }, inbound [{ tensors: [layer, node, tensor] references, kwargs: the
 * node's other arguments }].
 */
export function layerEntry(entry) {
    const { class_name: className, config = {} } = entry;
    const name = entry.name ?? config.name;
    // Keras 3: [{ args, kwargs }], each arg a keras tensor (or a list of them), keras tensors among
    // the kwargs too (attention's key); Keras 2: [[[layer, node, tensor, kwargs], ...]].
    const inbound = (entry.inbound_nodes ?? []).map((node) => {
        if (Array.isArray(node)) {
            return { "tensors": node.map(([layer, at, tensor]) => [layer, at, tensor]), "kwargs": node[0]?.[3] ?? {} };
        }
        const tensors = [];
        const kwargs = {};
        const collect = (value) => {
            if (Array.isArray(value)) {
                value.forEach(collect);
            } else if (value?.class_name === "__keras_tensor__") {
                tensors.push(value.config.keras_history);
            }
        };
        collect(node.args);
        for (const [key, value] of Object.entries(node.kwargs ?? {})) {
            if (value?.class_name === "__keras_tensor__") {
                collect(value);
            } else {
                kwargs[key] = value;
            }
        }
        return { tensors, kwargs };
    });
    return { className, name, config, inbound, "registeredName": entry.registered_name ?? null };
}

/** A configuration's batch shape (Keras 3's batch_shape, Keras 2's batch_input_shape), without the batch. */
export const shapeOf = (config) => (config.batch_shape ?? config.batch_input_shape ?? null)?.slice(1) ?? null;

/** A dtype of either dialect: a string, or a DTypePolicy's name (mixed policies by their variables' dtype). */
export function dtypeOf(value) {
    if (value === undefined || value === null) {
        return "float32";
    }
    const name = typeof value === "string" ? value : value.config?.name ?? "float32";
    return name.startsWith("mixed_") ? "float32" : name;
}

/**
 * The options of a layer from its Keras configuration: `spec` gives, per Keras key, the option it
 * becomes ([ours, convert]), "ignore" (any value, nothing to carry: names, initializers already
 * replaced by the weights read), or { "default": value } (only that value is read). A key not in
 * `spec`, or a value refused by its convert (which returns undefined), goes into `problems`.
 */
export function optionsOf(className, name, config, spec, problems) {
    const options = { name };
    for (const [key, value] of Object.entries(config)) {
        const rule = spec[key] ?? COMMON[key];
        if (rule === undefined) {
            problems.push(`${className} "${name}": its option "${key}"`);
        } else if (rule === "ignore") {
            continue;
        } else if (!Array.isArray(rule)) {
            if (JSON.stringify(value) !== JSON.stringify(rule.default) && !(rule.default === null && value === undefined)) {
                problems.push(`${className} "${name}": ${key} ${JSON.stringify(value)}`);
            }
        } else {
            const [ours, convert = (given) => given] = rule;
            const converted = convert(value);
            if (converted === undefined) {
                problems.push(`${className} "${name}": ${key} ${JSON.stringify(value)}`);
            } else if (ours !== null && converted !== DEFAULT) {
                options[ours] = converted;
            }
        }
    }
    return options;
}

/** An activation by its Keras name, or undefined for one we lack. */
export function activationOf(value) {
    // Own entries only: an activation named "constructor" is none.
    const name = typeof value === "string" ? value : value?.config;
    return typeof name === "string" && Object.hasOwn(ACTIVATIONS, name) ? ACTIVATIONS[name] : undefined;
}

/** An initializer of either dialect as ours; one we lack (its weights are read from the file anyway) as null. */
function initializerOf(value) {
    const className = typeof value === "string" ? value : value?.class_name;
    const ours = INITIALIZERS[className];
    return ours === undefined ? null : new initializers[ours]();
}

/** A regularizer of either dialect (L1, L2, L1L2), null for none, undefined for one we lack. */
function regularizerOf(value) {
    if (value === null || value === undefined) {
        return null;
    }
    const { class_name: className, config = {} } = value;
    if (className === "L1" || className === "l1") {
        return new L1({ "l1": config.l1 });
    }
    if (className === "L2" || className === "l2") {
        return new L2({ "l2": config.l2 });
    }
    return className === "L1L2" ? new L1L2({ "l1": config.l1 ?? 0, "l2": config.l2 ?? 0 }) : undefined;
}

// What every layer may say: its name and trainability (carried), dtype (float32 read), and the
// bookkeeping of Keras's own (constraints none, no quantization).
const COMMON = {
    "name": "ignore",
    // A Sequential's first layer's input shape (Keras 2), which structure.js makes an input of.
    "batch_input_shape": "ignore",
    "batch_shape": "ignore",
    "trainable": ["trainable", (value) => (typeof value === "boolean" ? value : undefined)],
    "dtype": [null, (value) => (dtypeOf(value) === "float32" ? true : undefined)],
    "kernel_constraint": { "default": null },
    "bias_constraint": { "default": null },
    "quantization_config": { "default": null },
    "activity_regularizer": { "default": null },
    "data_format": [null, (value) => (value === "channels_last" ? true : undefined)]
};

// What a convert gives for an option left at our default.
const DEFAULT = Symbol("default");

/** An initializer option of a spec: made ours, or our default where we lack it (the file's weights replace it). */
export const initializer = (ours) => [ours, (value) => initializerOf(value) ?? DEFAULT];
/** A regularizer option of a spec. */
export const regularizer = (ours) => [ours, regularizerOf];
/** A number option that may be null (our default). */
export const optional = (ours) => [ours, (value) => (value === null ? DEFAULT : typeof value === "number" ? value : undefined)];
/** A number option. */
export const number = (ours) => [ours, (value) => (typeof value === "number" ? value : undefined)];
/** A numbers option (a size per axis, or one for all). */
export const sizes = (ours) => [ours, (value) => (Array.isArray(value) || Number.isInteger(value) ? value : undefined)];
