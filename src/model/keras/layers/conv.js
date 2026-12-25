// The convolution, pooling and normalization layers of a Keras configuration as ours: Conv1D to
// Conv3D, their transposes, DepthwiseConv1D and 2D (Keras's depthwise kernel [..., in, multiplier]
// is ours [..., 1, in * multiplier], the same values in the same order), SeparableConv1D and 2D,
// the pools and global pools, BatchNormalization and LayerNormalization (Keras's axis counts the
// batch, as ours). Entries as core.js's.

import * as layers from "../../../layers/index.js";
import { activationOf, initializer, number, regularizer, sizes } from "../config.js";

const padding = ["padding", (value) => (["valid", "same", "causal"].includes(value) ? value : undefined)];
const biasWeights = (names) => (config) => (config.use_bias === false ? names : [...names, "bias"]);

// The options every convolution takes.
const CONVOLUTION = {
    "kernel_size": sizes("kernelSize"), "strides": sizes("strides"), "padding": padding, "dilation_rate": sizes("dilationRate"),
    "activation": ["activation", activationOf], "use_bias": ["useBias"], "bias_initializer": initializer("biasInitializer"),
    "bias_regularizer": regularizer("biasRegularizer")
};
const KERNEL = { "kernel_initializer": initializer("kernelInitializer"), "kernel_regularizer": regularizer("kernelRegularizer") };
const DEPTHWISE = {
    "depth_multiplier": number("depthMultiplier"), "depthwise_initializer": initializer("depthwiseInitializer"),
    "depthwise_regularizer": regularizer("depthwiseRegularizer"), "depthwise_constraint": { "default": null }
};

const entries = {};
for (const rank of ["1D", "2D", "3D"]) {
    entries[`Conv${rank}`] = { "make": (options) => new layers[`Conv${rank}`](options), "spec": { ...CONVOLUTION, ...KERNEL, "filters": number("filters"), "groups": number("groups") }, "weights": biasWeights(["kernel"]) };
    entries[`Conv${rank}Transpose`] = {
        "make": (options) => new layers[`Conv${rank}Transpose`](options),
        "spec": { ...CONVOLUTION, ...KERNEL, "filters": number("filters"), "output_padding": ["outputPadding", (value) => value] },
        "weights": biasWeights(["kernel"])
    };
    for (const kind of ["MaxPooling", "AveragePooling"]) {
        entries[`${kind}${rank}`] = { "make": (options) => new layers[`${kind}${rank}`](options), "spec": { "pool_size": sizes("poolSize"), "strides": ["strides", (value) => value], "padding": padding }, "weights": () => [] };
        entries[`Global${kind}${rank}`] = { "make": (options) => new layers[`Global${kind}${rank}`](options), "spec": { "keepdims": ["keepDims"] }, "weights": () => [] };
    }
}
for (const rank of ["1D", "2D"]) {
    entries[`DepthwiseConv${rank}`] = { "make": (options) => new layers[`DepthwiseConv${rank}`](options), "spec": { ...CONVOLUTION, ...DEPTHWISE }, "weights": biasWeights(["kernel"]) };
    entries[`SeparableConv${rank}`] = {
        "make": (options) => new layers[`SeparableConv${rank}`](options),
        "spec": {
            ...CONVOLUTION, ...DEPTHWISE, "filters": number("filters"), "pointwise_initializer": initializer("pointwiseInitializer"),
            "pointwise_regularizer": regularizer("pointwiseRegularizer"), "pointwise_constraint": { "default": null }
        },
        "weights": biasWeights(["depthwiseKernel", "pointwiseKernel"])
    };
}

// The options of the normalizations' scale and offset, and their initial values, which the weights read replace.
const AFFINE = {
    "epsilon": number("epsilon"), "center": ["center"], "scale": ["scale"], "beta_initializer": "ignore", "gamma_initializer": "ignore",
    "beta_regularizer": { "default": null }, "gamma_regularizer": { "default": null }, "beta_constraint": { "default": null }, "gamma_constraint": { "default": null }
};
const affineWeights = (config) => [...(config.scale === false ? [] : ["gamma"]), ...(config.center === false ? [] : ["beta"])];

export const CONV = {
    ...entries,
    "BatchNormalization": {
        "make": (options) => new layers.BatchNormalization(options),
        // tf.keras 2 writes the axis as a list of one.
        "spec": { ...AFFINE, "axis": ["axis", (value) => (Array.isArray(value) && value.length === 1 ? value[0] : typeof value === "number" ? value : undefined)], "momentum": number("momentum"), "moving_mean_initializer": "ignore", "moving_variance_initializer": "ignore", "synchronized": { "default": false }, "renorm": { "default": false }, "renorm_clipping": { "default": null }, "renorm_momentum": "ignore" },
        "weights": (config) => [...affineWeights(config), "movingMean", "movingVariance"]
    },
    "LayerNormalization": {
        "make": (options) => new layers.LayerNormalization(options),
        "spec": { ...AFFINE, "axis": ["axis", (value) => value], "rms_scaling": { "default": false } },
        "weights": affineWeights
    }
};
