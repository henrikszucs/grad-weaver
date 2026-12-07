// Public gw.activations: activation functions by name.
// An activation is a function (x, ops) => value that emits ops, like everything else a layer does.

import { getDType } from "../core/dtype/index.js";

const registry = new Map();

// Registers an activation under a name, so layers can refer to it as a string.
export function define(name, activation) {
    if (typeof name !== "string" || name === "") {
        throw new TypeError("An activation needs a non-empty name.");
    }
    if (typeof activation !== "function") {
        throw new TypeError(`Activation "${name}" must be a function (x, ops) => value.`);
    }
    if (registry.has(name)) {
        throw new Error(`Activation "${name}" is already defined.`);
    }
    registry.set(name, activation);
}

// Turns what a layer was given (a name, a function, or nothing) into a function.
export function resolve(activation) {
    if (activation === undefined || activation === null) {
        return registry.get("linear");
    }
    if (typeof activation === "function") {
        return activation;
    }
    const found = registry.get(activation);
    if (!found) {
        throw new Error(`Unknown activation "${String(activation)}". Known activations: ${[...registry.keys()].join(", ")}.`);
    }
    return found;
}

// An activation made of several ops, which calculates on floats. An integer or bool input becomes
// float32 first, as it does for sigmoid and tanh. A float input keeps its dtype: where a constant
// promotes the result (a packed float times a plain number is float32), it is cast back, as
// Dropout does.
function onFloats(calculate) {
    return (x, ops) => {
        const input = getDType(x.dtype).kind === "float" ? x : ops.cast(x, "float32");
        const result = calculate(input, ops);
        return result.dtype === input.dtype ? result : ops.cast(result, input.dtype);
    };
}

define("linear", (x) => x);
define("relu", (x, ops) => ops.relu(x));
define("sigmoid", (x, ops) => ops.sigmoid(x));
// Along the last axis: the outputs of a sample become probabilities that add up to 1.
define("softmax", (x, ops) => ops.softmax(x));
define("tanh", (x, ops) => ops.tanh(x));
// GELU as GPT-2 and BERT's original code calculate it, the tanh approximation
// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) (PyTorch's gelu with approximate="tanh"),
// not the exact x Phi(x) with the normal distribution's Phi.
define("gelu", onFloats((x, ops) => {
    const inner = ops.mul(ops.add(x, ops.mul(ops.mul(ops.mul(x, x), x), 0.044715)), Math.sqrt(2 / Math.PI));
    return ops.mul(ops.mul(x, 0.5), ops.add(ops.tanh(inner), 1));
}));
// SiLU, also called swish: x times its sigmoid.
define("silu", onFloats((x, ops) => ops.mul(x, ops.sigmoid(x))));
// x where it is above 0, and 0.2 x elsewhere: the default slope of keras.activations.leaky_relu
// and tf.nn.leaky_relu (PyTorch's is 0.01). A select, so that the gradient is the incoming one or
// 0.2 times it.
define("leakyRelu", onFloats((x, ops) => ops.select(ops.greater(x, 0), x, ops.mul(x, 0.2))));
// The exact GELU, x Phi(x) with the normal distribution's Phi: 0.5 x (1 + erf(x / sqrt(2))), as
// PyTorch's gelu (approximate="none") and Keras's gelu (approximate=False) calculate it.
define("geluExact", onFloats((x, ops) => ops.mul(ops.mul(x, 0.5), ops.add(ops.erf(ops.mul(x, Math.SQRT1_2)), 1))));
// The composite ops of activations (ops/definitions/composite/activations.js), each in floats.
define("elu", (x, ops) => ops.elu(x));
define("selu", (x, ops) => ops.selu(x));
define("softplus", (x, ops) => ops.softplus(x));
define("softsign", (x, ops) => ops.softsign(x));
define("hardSigmoid", (x, ops) => ops.hardSigmoid(x));
define("hardSilu", (x, ops) => ops.hardSilu(x));
define("mish", (x, ops) => ops.mish(x));
define("exp", (x, ops) => ops.exp(x));
