// The checks of a model's description: the options of model.create() (inputs, outputs,
// losses, metrics, loss weights and optimizer), and the training options of model.load(),
// which replace what the file holds.

import { Layer, layerState, sourceReference } from "../../layers/layer.js";
import { Loss } from "../../losses/index.js";
import { Metric } from "../../metrics/index.js";
import { Optimizer } from "../../optimizers/index.js";

function requireArray(value, name, { allowEmpty = false } = {}) {
    if (!Array.isArray(value) || (!allowEmpty && value.length === 0)) {
        throw new TypeError(`model.create(): "${name}" must be ${allowEmpty ? "an" : "a non-empty"} array.`);
    }
    return value;
}

// An output given as a layer or as layer.output(index).
function outputReference(output) {
    const reference = sourceReference(output);
    if (!reference) {
        throw new TypeError("model.create(): every output must be a layer or layer.output(index).");
    }
    return reference;
}

// Checks the options of model.create() that describe the model, and returns them with their
// defaults: { inputs, outputs (as references), losses, metrics, lossWeights, optimizer }.
export function checkOptions(options) {
    if (options === null || typeof options !== "object") {
        throw new TypeError("model.create() needs an options object.");
    }
    const inputs = requireArray(options.inputs, "inputs");
    const outputs = requireArray(options.outputs, "outputs").map(outputReference);
    const losses = requireArray(options.losses, "losses");
    const metrics = requireArray(options.metrics ?? [], "metrics", { "allowEmpty": true });
    const lossWeights = options.lossWeights ?? losses.map(() => 1);

    if (!inputs.every((input) => input instanceof Layer)) {
        throw new TypeError("model.create(): every input must be a layer.");
    }
    if (new Set(inputs).size !== inputs.length) {
        throw new Error("model.create(): \"inputs\" lists the same layer twice.");
    }
    for (const input of inputs) {
        if (!layerState(input).input) {
            throw new Error(`Layer "${input.name}" is listed in "inputs" but has no "shape". Use gw.layers.Input, or give the layer a "shape".`);
        }
    }
    if (losses.length !== outputs.length) {
        throw new TypeError(`model.create(): "losses" needs one loss per output (${outputs.length}), but got ${losses.length}.`);
    }
    if (!losses.every((loss) => loss instanceof Loss)) {
        throw new TypeError("model.create(): every loss must be a gw.losses.Loss, e.g. new gw.losses.MeanSquaredError().");
    }
    if (!Array.isArray(lossWeights) || lossWeights.length !== losses.length || !lossWeights.every(Number.isFinite)) {
        throw new TypeError(`model.create(): "lossWeights" needs one number per loss (${losses.length}).`);
    }
    for (const metric of metrics) {
        if (!(metric instanceof Metric)) {
            throw new TypeError("model.create(): every metric must be a gw.metrics.Metric.");
        }
        if (metric.output >= outputs.length) {
            throw new RangeError(`Metric "${metric.name}" measures output ${metric.output}, but the model has ${outputs.length} output(s).`);
        }
    }
    if (new Set(metrics).size !== metrics.length) {
        throw new Error("model.create(): \"metrics\" lists the same metric twice. Create one object per use.");
    }
    if (!(options.optimizer instanceof Optimizer)) {
        throw new TypeError("model.create(): \"optimizer\" must be an optimizer, e.g. new gw.optimizers.Adam().");
    }
    return { inputs, outputs, losses, metrics, lossWeights, "optimizer": options.optimizer };
}

/**
 * Checks the training options of model.load(), which replace what the file holds; the
 * counterpart of checkOptions() for a model of `outputCount` outputs.
 */
export function checkLoadOptions(options, outputCount) {
    const { losses, metrics, lossWeights, optimizer } = options;
    if (losses !== undefined) {
        if (!Array.isArray(losses) || losses.length !== outputCount || !losses.every((loss) => loss instanceof Loss)) {
            throw new TypeError(`model.load(): "losses" needs one gw.losses.Loss per output (${outputCount}).`);
        }
    }
    const lossCount = losses?.length ?? outputCount;
    if (lossWeights !== undefined && (!Array.isArray(lossWeights) || lossWeights.length !== lossCount || !lossWeights.every(Number.isFinite))) {
        throw new TypeError(`model.load(): "lossWeights" needs one number per loss (${lossCount}).`);
    }
    if (metrics !== undefined) {
        if (!Array.isArray(metrics) || !metrics.every((metric) => metric instanceof Metric) || new Set(metrics).size !== metrics.length) {
            throw new TypeError("model.load(): \"metrics\" must be an array of different gw.metrics.Metric objects.");
        }
        for (const metric of metrics) {
            if (metric.output >= outputCount) {
                throw new RangeError(`Metric "${metric.name}" measures output ${metric.output}, but the model has ${outputCount} output(s).`);
            }
        }
    }
    if (optimizer !== undefined && !(optimizer instanceof Optimizer)) {
        throw new TypeError("model.load(): \"optimizer\" must be an optimizer, e.g. new gw.optimizers.Adam().");
    }
    return { losses, metrics, lossWeights, optimizer };
}
