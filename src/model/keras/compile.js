// A Keras model's compile settings (.keras's compile_config, a legacy .h5's training_config) as
// ours: the losses by name or class (one for every output, a list, or a dict by output name), the
// metrics ("accuracy" by the loss of its output), the loss weights, the optimizer (Adam, AdamW,
// SGD, RMSprop, Adagrad, Adadelta, Adamax, Nadam, Lion, with what they share: clipping, weight
// decay, gradient accumulation). A cross-entropy on probabilities (Keras's from_logits false, its
// default) is ours on scores, which `needs` asks of its output: "softmax" or "sigmoid", the
// activation whose input becomes the output and whose result its prediction (decisions 10 and 12
// of the model formats plan); a BinaryAccuracy's threshold moves to the scores with it (0).

import * as losses from "../../losses/index.js";
import * as metrics from "../../metrics/index.js";
import * as optimizers from "../../optimizers/index.js";

// Keras's losses by name or class -> [our class, the activation its probabilities come from].
const LOSSES = {
    "mean_squared_error": ["MeanSquaredError"], "mse": ["MeanSquaredError"], "MeanSquaredError": ["MeanSquaredError"],
    "mean_absolute_error": ["MeanAbsoluteError"], "mae": ["MeanAbsoluteError"], "MeanAbsoluteError": ["MeanAbsoluteError"],
    "huber": ["Huber"], "Huber": ["Huber"], "log_cosh": ["LogCosh"], "LogCosh": ["LogCosh"],
    "categorical_crossentropy": ["SoftmaxCrossEntropy", "softmax"], "CategoricalCrossentropy": ["SoftmaxCrossEntropy", "softmax"],
    "sparse_categorical_crossentropy": ["SparseSoftmaxCrossEntropy", "softmax"], "SparseCategoricalCrossentropy": ["SparseSoftmaxCrossEntropy", "softmax"],
    "binary_crossentropy": ["BinaryCrossEntropy", "sigmoid"], "BinaryCrossentropy": ["BinaryCrossEntropy", "sigmoid"]
};

// Keras's optimizers -> ours, with their own options (Keras key -> ours).
const OPTIMIZERS = {
    "Adam": ["Adam", { "beta_1": "beta1", "beta_2": "beta2", "epsilon": "epsilon", "amsgrad": "amsgrad" }],
    "AdamW": ["AdamW", { "beta_1": "beta1", "beta_2": "beta2", "epsilon": "epsilon", "amsgrad": "amsgrad" }],
    "SGD": ["SGD", { "momentum": "momentum", "nesterov": "nesterov" }],
    "RMSprop": ["RMSprop", { "rho": "rho", "momentum": "momentum", "epsilon": "epsilon", "centered": "centered" }],
    "Adagrad": ["Adagrad", { "initial_accumulator_value": "initialAccumulatorValue", "epsilon": "epsilon" }],
    "Adadelta": ["Adadelta", { "rho": "rho", "epsilon": "epsilon" }],
    "Adamax": ["Adamax", { "beta_1": "beta1", "beta_2": "beta2", "epsilon": "epsilon" }],
    "Nadam": ["Nadam", { "beta_1": "beta1", "beta_2": "beta2", "epsilon": "epsilon" }],
    "Lion": ["Lion", { "beta_1": "beta1", "beta_2": "beta2" }]
};
const SHARED = { "learning_rate": "learningRate", "clipnorm": "clipNorm", "clipvalue": "clipValue", "weight_decay": "weightDecay", "gradient_accumulation_steps": "accumulationSteps" };
const UNUSED = { "name": true, "global_clipnorm": null, "use_ema": false, "ema_momentum": true, "ema_overwrite_frequency": true, "loss_scale_factor": null, "is_legacy_optimizer": true, "decay": 0, "jit_compile": true };

// One loss: { loss, needs } of a Keras name or { class_name, config }; null where we lack it.
function lossOf(value, problems, output) {
    const className = typeof value === "string" ? value : value?.class_name;
    const config = typeof value === "string" ? {} : value?.config ?? {};
    const found = LOSSES[className];
    const known = ["name", "reduction", "from_logits", "dtype", "axis", "delta", "label_smoothing", "ignore_class"];
    const odd = Object.keys(config).filter((key) => !known.includes(key) || (key === "label_smoothing" && config[key] !== 0) || (key === "ignore_class" && config[key] !== null));
    if (found === undefined || odd.length > 0 || (config.reduction && !["sum_over_batch_size", "auto"].includes(config.reduction))) {
        problems.push(`the loss of output ${output}: ${JSON.stringify(value)}`);
        return null;
    }
    const [ours, activation] = found;
    return { "loss": new losses[ours](ours === "Huber" && config.delta !== undefined ? { "delta": config.delta } : {}), "kind": ours, "needs": config.from_logits ? null : activation ?? null };
}

// One metric of an output whose loss is `kind` (our class).
function metricOf(value, kind, output, problems) {
    const name = typeof value === "string" ? value : value?.class_name;
    if (["accuracy", "acc"].includes(name)) {
        const ours = { "SoftmaxCrossEntropy": "CategoricalAccuracy", "SparseSoftmaxCrossEntropy": "SparseCategoricalAccuracy", "BinaryCrossEntropy": "BinaryAccuracy" }[kind];
        if (ours) {
            return new metrics[ours]({ output });
        }
    }
    const direct = { "CategoricalAccuracy": "CategoricalAccuracy", "SparseCategoricalAccuracy": "SparseCategoricalAccuracy", "BinaryAccuracy": "BinaryAccuracy", "mae": "MeanAbsoluteError", "mean_absolute_error": "MeanAbsoluteError", "MeanAbsoluteError": "MeanAbsoluteError" }[name];
    if (direct) {
        return new metrics[direct]({ output });
    }
    problems.push(`the metric ${JSON.stringify(value)} of output ${output}`);
    return null;
}

/** The optimizer of Keras's { class_name, config }, ours; null (with a problem) where we lack it. */
export function optimizerOf(value, problems) {
    const [ours, own] = OPTIMIZERS[value?.class_name] ?? [];
    if (ours === undefined) {
        problems.push(`the optimizer ${value?.class_name ?? JSON.stringify(value)}`);
        return null;
    }
    const options = {};
    for (const [key, given] of Object.entries(value.config ?? {})) {
        const name = own[key] ?? SHARED[key];
        if (name !== undefined) {
            if (given !== null) {
                options[name] = given;
            }
        } else if (!(key in UNUSED) || (UNUSED[key] !== true && JSON.stringify(UNUSED[key]) !== JSON.stringify(given))) {
            problems.push(`the optimizer's ${key} ${JSON.stringify(given)}`);
        }
    }
    if (typeof options.learningRate !== "number") {
        problems.push("the optimizer's learning rate, a schedule");
        return null;
    }
    return new optimizers[ours](options);
}

/**
 * Our compile settings of Keras's (`settings`: loss, metrics, loss_weights, optimizer) for a model
 * of `outputNames`: { losses, metrics, lossWeights, optimizer, needs } (needs: per output, the
 * activation its loss wants the scores of, or null); what we lack goes into `problems`.
 */
export function compileOf(settings, outputNames, problems) {
    const perOutput = (value) => (Array.isArray(value) ? value : value !== null && typeof value === "object" && !value.class_name ? outputNames.map((name) => value[name]) : outputNames.map(() => value));
    const found = perOutput(settings.loss).map((value, index) => lossOf(value, problems, index));
    const weights = settings.loss_weights ? perOutput(settings.loss_weights) : null;
    const given = settings.metrics ?? [];
    const metricLists = Array.isArray(given) && !given.some(Array.isArray) ? outputNames.map(() => given) : perOutput(given).map((list) => list ?? []);
    const metricsOf = metricLists.flatMap((list, output) => (Array.isArray(list) ? list : [list]).map((value) => metricOf(value, found[output]?.kind, output, problems)));
    return {
        "losses": found.map((each) => each?.loss ?? null),
        "metrics": metricsOf.filter(Boolean),
        "lossWeights": weights,
        "optimizer": optimizerOf(settings.optimizer ?? settings.optimizer_config, problems),
        "needs": found.map((each) => each?.needs ?? null)
    };
}
