// Turns layers, losses, metrics and an optimizer into one graph that holds every kind of
// step: training, evaluation and prediction. See "Compilation pipeline" in
// docs/plans/core-architecture.md; this is its step 1 and 4 for the reference backend.
//
// The plan speaks of a training graph and an inference graph. Here both live in one Graph
// object and share its variables and inputs; a run only executes the nodes its fetches and
// assignments depend on, so they behave as two graphs.

import { gradients } from "../core/compiler/autodiff.js";
import { getDType } from "../core/dtype.js";
import { BATCH } from "../core/graph/batch.js";
import { createBuilder } from "../core/graph/builder.js";
import { Graph, SymbolicTensor } from "../core/graph/graph.js";
import { formatShape, sameShape } from "../core/graph/shape.js";
import { Layer, layerState, sourceReference } from "../layers/layer.js";
import { Loss } from "../losses/index.js";
import { Metric, metricState } from "../metrics/index.js";
import { Optimizer } from "../optimizers/index.js";

export const LEARNING_RATE = "optimizer:learningRate";

// Runs `emit` and returns the "assign" nodes it added to the graph.
function assignsOf(graph, emit) {
    const start = graph.nodes.length;
    const result = emit();
    return { result, "assigns": graph.nodes.slice(start).filter((node) => node.op === "assign") };
}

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

/**
 * The layer nodes that the outputs depend on, each after the nodes that feed it.
 * Rejects cycles and nodes that are neither connected nor an input.
 */
function orderLayers(outputs) {
    const order = [];
    const done = new Set();
    const onPath = new Set();
    const visit = (layer) => {
        if (done.has(layer)) {
            return;
        }
        if (onPath.has(layer)) {
            throw new Error(`The layers form a cycle through "${layer.name}".`);
        }
        const state = layerState(layer);
        if (state.sources.length === 0 && !state.input) {
            throw new Error(`Layer "${layer.name}" is not connected to anything. Connect it, or give it a "shape" to make it a model input.`);
        }
        onPath.add(layer);
        state.sources.forEach((source) => visit(source.layer));
        onPath.delete(layer);
        done.add(layer);
        order.push(layer);
    };
    outputs.forEach((output) => visit(output.layer));
    return order;
}

/**
 * The number of inputs a layer takes, if its class says (`static inputCount`), or undefined.
 * The count belongs to the call() it describes: it is declared by the class whose call() runs,
 * or by a subclass of it. A subclass that overrides call() is not held to the count of the
 * class it extends (static fields are inherited, so this is not simply `inputCount`).
 */
function declaredInputCount(layer) {
    for (let type = layer.constructor; typeof type === "function" && type !== Layer; type = Object.getPrototypeOf(type)) {
        if (Object.hasOwn(type, "inputCount")) {
            return type.inputCount;
        }
        if (Object.hasOwn(type.prototype ?? {}, "call")) {
            return undefined;
        }
    }
    return undefined;
}

function checkOptions(options) {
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
 * Builds the graph of a model. Returns everything the model needs to run its steps:
 * { graph, optimizer, inputNames, targetNames, train, evaluate, predict, metricResults,
 *   metricVariables, release }.
 *
 * A layer object belongs to one model at a time: its variables live in that model's graph.
 * `release()` gives the layers back, so that they can be used for another model; the model
 * calls it when it is disposed. If building fails, the layers are given back at once.
 */
export function buildModel(options) {
    const checked = checkOptions(options);
    // The layers this call has taken.
    const taken = [];
    const release = () => {
        taken.forEach((state) => {
            state.built = false;
        });
        taken.length = 0;
    };
    try {
        return { ...build(checked, taken), release };
    } catch (error) {
        release();
        throw error;
    }
}

function build({ inputs, outputs, losses, metrics, lossWeights, optimizer }, taken) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    // Nodes made by `emit` record `scope` as where they come from (model.plan(), diagnostics).
    const scoped = (scope, emit) => {
        graph.scope = scope;
        try {
            return emit();
        } finally {
            graph.scope = null;
        }
    };

    const order = orderLayers(outputs);
    const names = new Set();
    for (const layer of order) {
        if (names.has(layer.name)) {
            throw new Error(`Two layers are named "${layer.name}". Layer names must be unique within a model.`);
        }
        names.add(layer.name);
        if (layerState(layer).input && !inputs.includes(layer)) {
            throw new Error(`Layer "${layer.name}" is a model input, but it is not listed in "inputs".`);
        }
    }
    for (const input of inputs) {
        if (!order.includes(input)) {
            throw new Error(`Input "${input.name}" is not used by any output.`);
        }
    }

    // The name of the random streams that each layer's initializers draw from. A layer that
    // was given a name uses it. A generated name ("dense_3") depends on how many layers the
    // program created before, so a layer without a name uses its position in the model
    // instead: the same model with the same seeds then starts with the same weights. That
    // name starts with "/", which a layer name cannot contain, so that a layer named
    // "layer#2" does not draw the same numbers as the unnamed layer at position 2.
    const seedNames = new Map();
    order.forEach((layer, position) => {
        const { original } = layerState(layer);
        if (!seedNames.has(original)) {
            seedNames.set(original, layerState(original).named ? original.name : `/layer#${position}`);
        }
    });

    // One graph input per model input, shared by the training and the inference pass.
    const inputNames = inputs.map((input) => `input:${input.name}`);
    const placeholders = new Map(inputs.map((input, index) => {
        const { shape, dtype } = layerState(input).input;
        return [input, ops.input(inputNames[index], [BATCH, ...shape], dtype)];
    }));

    // Emits the ops of every layer, in order. Returns the model outputs and the extra loss
    // terms that layers added.
    const forward = (training) => {
        const extraLosses = [];
        const context = Object.freeze({
            training,
            "addLoss": (value) => {
                if (!(value instanceof SymbolicTensor) || value.shape.length !== 0 || getDType(value.dtype).kind !== "float") {
                    throw new TypeError("addLoss() takes a scalar float value of the graph.");
                }
                extraLosses.push(value);
            }
        });
        const results = new Map();
        for (const layer of order) {
            const state = layerState(layer);
            const layerInputs = state.input
                ? [placeholders.get(layer)]
                : state.sources.map(({ "layer": source, index }) => {
                    const produced = results.get(source);
                    if (index >= produced.length) {
                        throw new RangeError(`Layer "${layer.name}" uses output ${index} of "${source.name}", which has ${produced.length} output(s).`);
                    }
                    return produced[index];
                });

            // Layers that declare how many inputs they take are held to it, so that a source
            // that would be ignored is reported instead.
            const expected = declaredInputCount(state.original);
            if (expected !== undefined && layerInputs.length !== expected) {
                throw new RangeError(`Layer "${layer.name}" takes ${expected} input(s), but ${layerInputs.length} are connected to it.`);
            }

            // Variables are declared once, by the layer that owns them, when its input shapes
            // are first known. Shapes are passed without the batch dimension.
            const originalState = layerState(state.original);
            if (!originalState.built) {
                originalState.building = { graph, "seedName": seedNames.get(state.original) };
                // Taken before build() runs: if it fails, the layer is given back.
                originalState.built = true;
                taken.push(originalState);
                try {
                    state.original.build(layerInputs.map((input) => input.shape.filter((dimension) => dimension !== BATCH)));
                } finally {
                    originalState.building = null;
                }
            }

            graph.scope = layer.name;
            let produced;
            try {
                produced = layer.call(layerInputs, ops, context);
            } finally {
                graph.scope = null;
            }
            const list = Array.isArray(produced) ? produced : [produced];
            if (list.length === 0 || !list.every((value) => value instanceof SymbolicTensor && value.graph === graph)) {
                throw new TypeError(`Layer "${layer.name}": call() must return a value made with the op builder, or an array of them.`);
            }
            results.set(layer, list);
        }
        const values = outputs.map(({ layer, index }) => {
            const produced = results.get(layer);
            if (index >= produced.length) {
                throw new RangeError(`Output ${index} of layer "${layer.name}" does not exist; it has ${produced.length} output(s).`);
            }
            return produced[index];
        });
        return { values, extraLosses };
    };

    // A layer object belongs to one model at a time: its variables live in that model's graph.
    for (const layer of order) {
        if (layerState(layerState(layer).original).built) {
            throw new Error(`Layer "${layerState(layer).original.name}" is already part of another model. Create new layers for each model, or dispose the other model first.`);
        }
    }

    const trainingPass = assignsOf(graph, () => forward(true));
    const inferencePass = forward(false);

    for (const value of trainingPass.result.values) {
        if (value.shape[0] !== BATCH) {
            throw new RangeError(`A model output must keep the batch dimension first, but one has shape ${formatShape(value.shape)}.`);
        }
    }

    // One graph input per model output, for the values the output should have.
    const targetNames = outputs.map((_, index) => `target:${index}`);
    const targets = trainingPass.result.values.map((value, index) => ops.input(targetNames[index], [...value.shape], value.dtype));

    // Per output: the loss of every sample, shape [batch].
    const lossesOf = (values) => values.map((value, index) => {
        graph.scope = `loss:${losses[index].name}`;
        let perSample;
        try {
            perSample = losses[index].call(targets[index], value, ops);
        } finally {
            graph.scope = null;
        }
        if (!(perSample instanceof SymbolicTensor) || !sameShape(perSample.shape, [BATCH])) {
            throw new RangeError(`Loss "${losses[index].name}" must return one value per sample (shape [batch]).`);
        }
        return perSample;
    });
    const trainingLosses = lossesOf(trainingPass.result.values);
    const inferenceLosses = lossesOf(inferencePass.values);
    // Fetched as sums, so that the host can average over all samples of an epoch.
    const sumsOf = (perSample) => perSample.map((values, index) => scoped(`loss:${losses[index].name}`, () => ops.reduceSum(ops.cast(values, "float64"))));

    // Metrics: accumulators are declared once; each pass gets its own update ops.
    const metricVariables = [];
    metrics.forEach((metric, index) => {
        const state = metricState(metric);
        const before = new Set(graph.variables.keys());
        state.building = { graph, "prefix": `metric:${index}:${metric.name}` };
        try {
            metric.build();
        } finally {
            state.building = null;
        }
        metricVariables.push(...[...graph.variables.keys()].filter((name) => !before.has(name)));
    });
    const updatesOf = (values) => assignsOf(graph, () => {
        metrics.forEach((metric) => scoped(`metric:${metric.name}`, () => metric.update(targets[metric.output], values[metric.output], ops)));
    }).assigns;
    const trainingMetricUpdates = updatesOf(trainingPass.result.values);
    const inferenceMetricUpdates = updatesOf(inferencePass.values);
    const metricResults = metrics.map((metric) => {
        const result = scoped(`metric:${metric.name}`, () => metric.result(ops));
        if (!(result instanceof SymbolicTensor) || result.shape.length !== 0) {
            throw new RangeError(`Metric "${metric.name}": result() must return a scalar.`);
        }
        return result;
    });

    // The value that training minimises: the weighted mean losses, plus terms from layers.
    let objective = null;
    trainingLosses.forEach((perSample, index) => {
        const term = ops.mul(ops.reduceMean(perSample), lossWeights[index]);
        objective = objective ? ops.add(objective, term) : term;
    });
    for (const extra of trainingPass.result.extraLosses) {
        objective = ops.add(objective, extra);
    }
    if (getDType(objective.dtype).kind !== "float") {
        throw new TypeError("The losses must be float values.");
    }

    // Gradients with respect to every read of a trainable variable. A variable that is read
    // in several places (a shared layer) gets the sum.
    const reads = graph.nodes.filter((node) => node.op === "read" && node.id < objective.node.id && graph.getVariable(node.attrs.variable).trainable);
    const readGradients = gradients(graph, ops, objective, reads.map((node) => node.outputs[0]));
    const byVariable = new Map();
    reads.forEach((node, index) => {
        const gradient = readGradients[index];
        if (gradient) {
            const previous = byVariable.get(node.attrs.variable);
            byVariable.set(node.attrs.variable, previous ? ops.add(previous, gradient) : gradient);
        }
    });
    const trained = [...byVariable.keys()];
    const clipped = optimizer.clip(ops, trained.map((name) => byVariable.get(name)));
    const updates = trained.map((name, index) => ({ "variable": graph.getVariable(name), "gradient": clipped[index] }));

    // Fed in float64, so that an optimizer can use it at the precision of its variables.
    const learningRate = ops.input(LEARNING_RATE, [], "float64");
    // An optimizer reads and updates what is kept: the masters of narrow variables.
    const withMasters = (emit) => {
        graph.masterReads = true;
        try {
            return emit();
        } finally {
            graph.masterReads = false;
        }
    };
    const optimizerAssigns = withMasters(() => scoped("optimizer", () => assignsOf(graph, () => optimizer.apply(graph, ops, updates, learningRate)).assigns));

    // For evaluate() and predict() with { weights: "master" }: an inference pass that reads the
    // masters themselves, not rounded to their variables' dtypes. Only where there are masters.
    const masterVariables = [...graph.variables.values()].filter((variable) => variable.masterDType !== variable.dtype);
    let master = null;
    if (masterVariables.length > 0) {
        const masterPass = withMasters(() => forward(false));
        master = {
            "evaluate": { "fetches": sumsOf(lossesOf(masterPass.values)), "assigns": updatesOf(masterPass.values) },
            "predict": { "fetches": masterPass.values }
        };
    }

    return {
        graph,
        optimizer,
        inputNames,
        targetNames,
        "train": {
            "fetches": sumsOf(trainingLosses),
            "assigns": [...trainingPass.assigns, ...trainingMetricUpdates, ...optimizerAssigns]
        },
        "evaluate": {
            "fetches": sumsOf(inferenceLosses),
            "assigns": inferenceMetricUpdates
        },
        "predict": { "fetches": inferencePass.values },
        master,
        masterVariables,
        metricResults,
        metricVariables
    };
}
