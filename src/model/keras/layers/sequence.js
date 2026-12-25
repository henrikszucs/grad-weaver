// The sequence layers of a Keras configuration as ours: SimpleRNN, LSTM and GRU (their weights in
// the cell's "vars", the gates in the same order as ours), Bidirectional and TimeDistributed (the
// layer inside made through the same tables; its weights below "forward_layer/cell",
// "backward_layer/cell", "layer"), Embedding, MultiHeadAttention (its projections' weights below
// "query_dense" ..., Keras's [features, heads, size] ours [features, heads * size], the same
// values), Attention and AdditiveAttention. Entries as core.js's; kwargs(kwargs) takes a call's
// own arguments (use_causal_mask) as options.

import * as layers from "../../../layers/index.js";
import { activationOf, initializer, number, regularizer } from "../config.js";
import { CONV } from "./conv.js";
import { CORE } from "./core.js";

const zero = { "default": 0 };
const RECURRENT = {
    "units": number("units"), "activation": ["activation", activationOf], "recurrent_activation": ["recurrentActivation", activationOf],
    "use_bias": ["useBias"], "kernel_initializer": initializer("kernelInitializer"), "recurrent_initializer": initializer("recurrentInitializer"),
    "bias_initializer": initializer("biasInitializer"), "kernel_regularizer": regularizer("kernelRegularizer"),
    "recurrent_regularizer": regularizer("recurrentRegularizer"), "bias_regularizer": regularizer("biasRegularizer"),
    "recurrent_constraint": { "default": null }, "dropout": zero, "recurrent_dropout": zero, "seed": "ignore",
    "return_sequences": ["returnSequences"], "return_state": ["returnState"], "go_backwards": ["goBackwards"],
    "stateful": { "default": false }, "unroll": "ignore", "zero_output_for_mask": "ignore", "use_cudnn": "ignore", "time_major": { "default": false },
    // Keras 2's choice between two ways to calculate the same.
    "implementation": "ignore"
};
const cellWeights = (config, prefix = "") => ["kernel", "recurrentKernel", ...(config.use_bias === false ? [] : ["bias"])].map((name) => `${prefix}${name}`);

// The weights of a layer made by the tables (inside another), below `prefix`. Without its
// configuration (importWeights() into a model of one's own), the names of every kind of layer in
// Keras's order, which those the layer has are taken from.
const ANY = ["kernel", "depthwiseKernel", "pointwiseKernel", "bias", "gamma", "beta", "movingMean", "movingVariance", "embeddings"];
const innerWeights = (inner, prefix) => {
    const { class_name: className, config } = inner ?? {};
    const weights = inner === undefined ? ANY : LATER[className]?.weights(config) ?? CORE[className]?.weights(config) ?? CONV[className]?.weights(config) ?? [];
    return weights.map((name) => `${prefix}${name}`);
};

const LATER = {
    "SimpleRNN": { "make": (options) => new layers.SimpleRNN(options), "spec": RECURRENT, "weights": (config) => [{ "at": "cell", "names": cellWeights(config) }] },
    "LSTM": { "make": (options) => new layers.LSTM(options), "spec": { ...RECURRENT, "unit_forget_bias": ["unitForgetBias"] }, "weights": (config) => [{ "at": "cell", "names": cellWeights(config) }] },
    "GRU": { "make": (options) => new layers.GRU(options), "spec": { ...RECURRENT, "reset_after": ["resetAfter"] }, "weights": (config) => [{ "at": "cell", "names": cellWeights(config) }] }
};

export const SEQUENCE = {
    ...LATER,
    "Bidirectional": {
        "make": (options, config, inner) => new layers.Bidirectional({ ...options, "layer": inner(config.layer), ...(config.backward_layer ? { "backwardLayer": inner(config.backward_layer) } : {}) }),
        "spec": { "layer": "ignore", "backward_layer": "ignore", "merge_mode": ["mergeMode", (value) => (["concat", "sum", "mul", "ave", null].includes(value) ? value : undefined)] },
        "weights": (config) => [
            { "at": "forward_layer/cell", "names": cellWeights(config.layer?.config ?? {}, "forward_*/") },
            { "at": "backward_layer/cell", "names": cellWeights((config.backward_layer ?? config.layer)?.config ?? {}, "backward_*/") }
        ]
    },
    "TimeDistributed": {
        "make": (options, config, inner) => new layers.TimeDistributed({ ...options, "layer": inner(config.layer) }),
        "spec": { "layer": "ignore" },
        "weights": (config) => [{ "at": "layer", "names": innerWeights(config.layer, "*/") }]
    },
    "Embedding": {
        "make": (options) => new layers.Embedding(options),
        "spec": {
            "input_dim": number("inputDim"), "output_dim": number("outputDim"), "embeddings_initializer": initializer("embeddingsInitializer"),
            "embeddings_regularizer": regularizer("embeddingsRegularizer"), "embeddings_constraint": { "default": null }, "mask_zero": { "default": false },
            "input_length": "ignore", "sparse": { "default": false }, "lora_rank": { "default": null }, "lora_alpha": "ignore", "weights": "ignore"
        },
        "weights": () => ["embeddings"]
    },
    "MultiHeadAttention": {
        "make": (options) => new layers.MultiHeadAttention(options),
        "spec": {
            "num_heads": number("heads"), "key_dim": number("keyDim"), "value_dim": ["valueDim", (value) => value ?? undefined], "dropout": number("dropout"),
            "use_bias": ["useBias"], "output_shape": { "default": null }, "attention_axes": [null, (value) => (value === null || JSON.stringify(value) === "[1]" ? true : undefined)],
            "kernel_initializer": initializer("kernelInitializer"), "bias_initializer": initializer("biasInitializer"),
            "kernel_regularizer": regularizer("kernelRegularizer"), "bias_regularizer": regularizer("biasRegularizer"),
            "use_gate": { "default": false }, "sliding_window": { "default": null }, "flash_attention": "ignore", "seed": "ignore"
        },
        "kwargs": attentionKwargs,
        "weights": (config) => ["query", "key", "value", "output"].map((part) => ({ "at": `${part}_dense`, "names": [`${part}/kernel`, ...(config.use_bias === false ? [] : [`${part}/bias`])] }))
    },
    "Attention": {
        "make": (options) => new layers.Attention(options),
        "spec": { "use_scale": ["useScale"], "score_mode": ["scoreMode", (value) => (["dot", "concat"].includes(value) ? value : undefined)], "dropout": number("dropout"), "seed": "ignore" },
        "kwargs": attentionKwargs,
        // Keras writes both keys; without them (a model of one's own) the layer's variables decide.
        "weights": (config) => [...(config.use_scale === false ? [] : ["scale"]), ...(config.score_mode === "dot" ? [] : ["concatScoreWeight"])]
    },
    "AdditiveAttention": {
        "make": (options) => new layers.AdditiveAttention(options),
        "spec": { "use_scale": ["useScale"], "dropout": number("dropout"), "seed": "ignore" },
        "kwargs": attentionKwargs,
        "weights": (config) => (config.use_scale === false ? [] : ["scale"])
    }
};

// Attention's call arguments: use_causal_mask as our causal option; returning the scores refused.
function attentionKwargs(kwargs, problems, what) {
    const options = {};
    for (const [key, value] of Object.entries(kwargs)) {
        if (key === "use_causal_mask") {
            options.causal = Boolean(value);
        } else if (!(key === "training" || (key === "return_attention_scores" && !value))) {
            problems.push(`${what}: its call's ${key} ${JSON.stringify(value)}`);
        }
    }
    return options;
}
