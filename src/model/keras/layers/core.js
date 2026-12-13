// The core and activation layers of a Keras configuration as ours: Dense, Activation, Dropout,
// Flatten, ReLU, LeakyReLU (Keras 3's negative_slope, Keras 2's alpha), PReLU, ELU, Softmax.
// Each entry: { make(options), spec (Keras key -> ours, config.js), weights(config): our variables
// in the order of Keras's "vars" }.

import { Activation, Dense, Dropout, ELU, Flatten, LeakyReLU, PReLU, ReLU, Softmax } from "../../../layers/index.js";
import { activationOf, initializer, number, optional, regularizer } from "../config.js";

export const CORE = {
    "Dense": {
        "make": (options) => new Dense(options),
        "spec": {
            "units": number("units"), "activation": ["activation", activationOf], "use_bias": ["useBias"],
            "kernel_initializer": initializer("kernelInitializer"), "bias_initializer": initializer("biasInitializer"),
            "kernel_regularizer": regularizer("kernelRegularizer"), "bias_regularizer": regularizer("biasRegularizer"), "lora_rank": { "default": null }, "lora_alpha": "ignore"
        },
        "weights": (config) => (config.use_bias === false ? ["kernel"] : ["kernel", "bias"])
    },
    "Activation": {
        // ReLU6 and other activations we lack as layers of their own are not made here.
        "make": (options) => new Activation(options),
        "spec": { "activation": ["activation", activationOf] },
        "weights": () => []
    },
    "Dropout": {
        "make": (options) => new Dropout(options),
        "spec": { "rate": number("rate"), "noise_shape": { "default": null }, "seed": ["seed", (value) => (value === null ? 0 : value)] },
        "weights": () => []
    },
    "Flatten": { "make": (options) => new Flatten(options), "spec": {}, "weights": () => [] },
    "ReLU": {
        "make": (options) => new ReLU(options),
        "spec": { "max_value": optional("maxValue"), "negative_slope": number("negativeSlope"), "threshold": number("threshold") },
        "weights": () => []
    },
    "LeakyReLU": {
        "make": (options) => new LeakyReLU(options),
        "spec": { "negative_slope": number("negativeSlope"), "alpha": number("negativeSlope") },
        "weights": () => []
    },
    "PReLU": {
        "make": (options) => new PReLU(options),
        "spec": {
            "alpha_initializer": initializer("alphaInitializer"), "alpha_regularizer": regularizer("alphaRegularizer"),
            "alpha_constraint": { "default": null }, "shared_axes": ["sharedAxes", (value) => value ?? undefined]
        },
        "weights": () => ["alpha"]
    },
    "ELU": { "make": (options) => new ELU(options), "spec": { "alpha": number("alpha") }, "weights": () => [] },
    "Softmax": { "make": (options) => new Softmax(options), "spec": { "axis": number("axis") }, "weights": () => [] }
};
