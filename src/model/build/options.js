// The checks of a model's description: the options of model.create() (inputs, outputs,
// losses, metrics, loss weights and optimizer), and the training options of model.import(),
// which replace what the file holds.

import { requireOptions } from "../../core/options.js";
import { Layer, layerState, sourceReference } from "../../layers/layer.js";
import { Loss } from "../../losses/index.js";
import { Metric } from "../../metrics/index.js";
import { Optimizer } from "../../optimizers/index.js";
import { writtenInput } from "./decoding.js";
import { checkPhases } from "./phases.js";

// Loss weights, as model.create() and import() (`method`) take them: one finite number per loss.
function checkLossWeights(lossWeights, count, method) {
    if (!Array.isArray(lossWeights) || lossWeights.length !== count || !lossWeights.every(Number.isFinite)) {
        throw new TypeError(`${method}: "lossWeights" needs one number per loss (${count}).`);
    }
}

// Metrics, as model.create() and import() (`method`) take them: an array of different
// gw.metrics.Metric objects, each measuring one of the model's outputs.
function checkMetrics(metrics, outputCount, method) {
    if (!Array.isArray(metrics) || !metrics.every((metric) => metric instanceof Metric) || new Set(metrics).size !== metrics.length) {
        throw new TypeError(`${method}: "metrics" must be an array of different gw.metrics.Metric objects (one object per use).`);
    }
    for (const metric of metrics) {
        if (metric.output >= outputCount) {
            throw new RangeError(`Metric "${metric.name}" measures output ${metric.output}, but the model has ${outputCount} output(s).`);
        }
    }
}

/** Throws unless `optimizer` is an optimizer, for the function `method` that takes it. */
export function requireOptimizer(optimizer, method) {
    if (!(optimizer instanceof Optimizer)) {
        throw new TypeError(`${method}: "optimizer" must be an optimizer, e.g. new gw.optimizers.Adam().`);
    }
}

function requireArray(value, name, { allowEmpty = false } = {}) {
    if (!Array.isArray(value) || (!allowEmpty && value.length === 0)) {
        throw new TypeError(`model.create(): "${name}" must be ${allowEmpty ? "an" : "a non-empty"} array.`);
    }
    return value;
}

// The option "generation": false, true (the model writes its one input), or { input }, the input
// it writes, a layer of `inputs` or its name. Returns null without generation, else { input }: the
// layer written, or null for true (build() finds it: of a model with phases, the one input its
// outputs depend on).
function generationOption(generation, inputs) {
    if (typeof generation === "boolean") {
        return generation ? { "input": null } : null;
    }
    if (generation === null || typeof generation !== "object" || Array.isArray(generation)) {
        throw new TypeError("model.create(): \"generation\" must be true or false, or { input }: the model input it writes, a layer of \"inputs\" or its name.");
    }
    requireOptions(generation, ["input"], "The options of \"generation\"");
    const { input } = generation;
    const layer = typeof input === "string" ? inputs.find((each) => each.name === input) : input;
    if (!inputs.includes(layer)) {
        throw new TypeError(`model.create(): "generation": { input } is the model input written, a layer of "inputs" or its name, but ${typeof input === "string" ? `no input is named "${input}"` : "it is not one of them"}.`);
    }
    return { "input": layer };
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
// defaults: { inputs, outputs (as references), losses, metrics, lossWeights, sampleWeights,
// generation, optimizer, phases }. With `predictsOnly` (an importer's, buildModel()), no losses,
// metrics or loss weights, and an optimizer only if one is given; without "losses", create()'s
// model only predicts too, and takes none of them. With `phases` (phases.js: null without),
// which bring their own objectives and optimizers, of the other training options only `metrics`.
export function checkOptions(options, { predictsOnly = false } = {}) {
    if (options === null || typeof options !== "object") {
        throw new TypeError("model.create() needs an options object.");
    }
    const inputs = requireArray(options.inputs, "inputs");
    const outputs = requireArray(options.outputs, "outputs").map(outputReference);
    // An importer's model that predicts (buildModel()'s `predictsOnly`) has no losses or metrics.
    if (predictsOnly && (options.losses !== undefined || options.metrics !== undefined || options.lossWeights !== undefined)) {
        throw new TypeError("A model that only predicts has no losses, metrics or loss weights.");
    }
    const phases = options.phases === undefined ? null : checkPhases(options.phases);
    if (phases !== null) {
        const given = ["losses", "lossWeights", "optimizer"].filter((name) => options[name] !== undefined);
        if (given.length > 0 || predictsOnly) {
            throw new TypeError(`model.create(): a model with "phases" takes no ${given.map((name) => `"${name}"`).join(", ") || "importer's options"}: each phase has its objectives and its optimizer.`);
        }
        predictsOnly = true;
    }
    // Without "losses", create() makes a model that only predicts, as the importers do.
    if (!predictsOnly && options.losses === undefined) {
        const given = ["metrics", "lossWeights", "sampleWeights", "optimizer"].filter((name) => options[name] !== undefined);
        if (given.length > 0) {
            throw new TypeError(`model.create(): a model without "losses" only predicts, and takes no ${given.map((name) => `"${name}"`).join(", ")}. To train it, give it "losses" (one per output) and an "optimizer".`);
        }
        predictsOnly = true;
    }
    const losses = predictsOnly ? [] : requireArray(options.losses, "losses");
    // (A model with phases keeps its metrics: `predictsOnly` above only stands for "no losses".)
    const metrics = options.metrics ?? [];
    const lossWeights = options.lossWeights ?? losses.map(() => 1);
    const { sampleWeights = false } = options;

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
    if (losses.length !== outputs.length && !predictsOnly) {
        throw new TypeError(`model.create(): "losses" needs one loss per output (${outputs.length}), but got ${losses.length}.`);
    }
    if (!losses.every((loss) => loss instanceof Loss)) {
        throw new TypeError("model.create(): every loss must be a gw.losses.Loss, e.g. new gw.losses.MeanSquaredError().");
    }
    checkLossWeights(lossWeights, losses.length, "model.create()");
    checkMetrics(metrics, outputs.length, "model.create()");
    if (typeof sampleWeights !== "boolean") {
        throw new TypeError("model.create(): \"sampleWeights\" must be true or false. The weights themselves come with the samples: the dataset's loader returns { x, y, weight }.");
    }
    const generation = generationOption(options.generation ?? false, inputs);
    // Of a model with phases, the decoding pass is of its outputs' layers: build() checks their inputs.
    if (generation !== null && phases === null) {
        writtenInput(inputs, generation.input);
    }
    if (!predictsOnly || options.optimizer !== undefined) {
        requireOptimizer(options.optimizer, "model.create()");
    }
    return { inputs, outputs, losses, metrics, lossWeights, sampleWeights, generation, "optimizer": options.optimizer, phases };
}

/**
 * Checks the training options of model.import(), which replace what the file holds; the
 * counterpart of checkOptions() for a model of `outputCount` outputs.
 */
export function checkImportOptions(options, outputCount) {
    const { losses, metrics, lossWeights, optimizer } = options;
    if (losses !== undefined) {
        if (!Array.isArray(losses) || losses.length !== outputCount || !losses.every((loss) => loss instanceof Loss)) {
            throw new TypeError(`model.import(): "losses" needs one gw.losses.Loss per output (${outputCount}).`);
        }
    }
    if (lossWeights !== undefined) {
        checkLossWeights(lossWeights, losses?.length ?? outputCount, "model.import()");
    }
    if (metrics !== undefined) {
        checkMetrics(metrics, outputCount, "model.import()");
    }
    if (optimizer !== undefined) {
        requireOptimizer(optimizer, "model.import()");
    }
    return { losses, metrics, lossWeights, optimizer };
}
