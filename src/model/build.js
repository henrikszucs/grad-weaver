// Turns layers, losses, metrics and an optimizer into one graph that holds every kind of
// step: training, evaluation and prediction. See "Compilation pipeline" in
// docs/plans/core-architecture.md; this is its step 1 and 4 for the reference backend.
//
// The plan speaks of a training graph and an inference graph. Here both live in one Graph
// object and share its variables and inputs; a run only executes the nodes its fetches and
// assignments depend on, so they behave as two graphs.
//
// A model's graph has two parts:
// - What only the layers, losses and metrics can make, which a saved model holds: the inputs;
//   the training, inference and (with master weights) master passes through the layers; the
//   targets; the losses of each pass; the metrics' accumulators, updates and results. `parts`
//   says which node is what:
//   { inputNames, targetNames,
//     outputs:         { training, inference, master }: the model outputs of each pass
//                      (master: null without master weights)
//     extraLosses:     what layers added with context.addLoss(), in the training pass
//     trainingAssigns: the "assign" nodes that layers emitted in the training pass
//     lossWeights:     one number per loss
//     losses:          [{ name, training, inference, master }]: each loss per sample, per pass
//     metrics:         { names, variables, updates: { training, inference, master }, results } }
// - What follows from those and an optimizer: the loss sums that steps fetch, the objective,
//   its gradients and the optimizer's update. finishModel() emits it for a new model and for a
//   loaded one alike, so that a loaded model trains as the saved one did, and can be given
//   another optimizer. Its losses and metrics can be replaced as well.

import { gradients } from "../core/compiler/autodiff.js";
import { getDType } from "../core/dtype.js";
import { BATCH } from "../core/graph/batch.js";
import { createBuilder } from "../core/graph/builder.js";
import { Graph, SymbolicTensor } from "../core/graph/graph.js";
import { deserializeGraph, pruneGraphData, serializeGraph } from "../core/graph/serialize.js";
import { formatShape, sameShape, validateShape } from "../core/graph/shape.js";
import { requireSeed } from "../core/random.js";
import { Layer, layerState, sourceReference } from "../layers/layer.js";
import { Loss } from "../losses/index.js";
import { Metric, metricState } from "../metrics/index.js";
import { Optimizer } from "../optimizers/index.js";

export const LEARNING_RATE = "optimizer:learningRate";
// The graph input that random numbers are drawn for (context.randomUniform): a uint32 scalar,
// which the model feeds with the number of training steps so far. Created by the first draw.
export const RANDOM_STEP = "random:step";

// Runs `emit` and returns the "assign" nodes it added to the graph.
function assignsOf(graph, emit) {
    const start = graph.nodes.length;
    const result = emit();
    return { result, "assigns": graph.nodes.slice(start).filter((node) => node.op === "assign") };
}

// Runs `emit` with `scope` recorded on the nodes it adds (model.plan(), diagnostics).
function withScope(graph, scope, emit) {
    graph.scope = scope;
    try {
        return emit();
    } finally {
        graph.scope = null;
    }
}

// Runs `emit` with reads that give the masters of narrow variables, not their rounded values.
function withMasterReads(graph, emit) {
    graph.masterReads = true;
    try {
        return emit();
    } finally {
        graph.masterReads = false;
    }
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
 * Builds the graph of a model. Returns everything the model needs to run its steps (see
 * finishModel()), and `release`.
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

    // The name of each layer node's random streams (context.randomUniform): its own name if it
    // was given one, its position in the model otherwise, as for the initializers. A node made
    // by share() draws numbers of its own.
    const streamNames = new Map(order.map((layer, position) => [layer, layerState(layer).named ? layer.name : `/layer#${position}`]));
    const randomStep = () => {
        if (!graph.inputs.has(RANDOM_STEP)) {
            // An input of the model, not of the layer that happens to draw first.
            const scope = graph.scope;
            graph.scope = null;
            try {
                ops.input(RANDOM_STEP, [], "uint32");
            } finally {
                graph.scope = scope;
            }
        }
        return graph.inputs.get(RANDOM_STEP);
    };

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
        const addLoss = (value) => {
            if (!(value instanceof SymbolicTensor) || value.shape.length !== 0 || getDType(value.dtype).kind !== "float") {
                throw new TypeError("addLoss() takes a scalar float value of the graph.");
            }
            extraLosses.push(value);
        };
        // What a layer's call() gets besides its inputs. Each draw of a layer node is a stream
        // of its own: "<node>:random0", "<node>:random1", ... in the order of its draws.
        const contextOf = (layer) => {
            let draws = 0;
            return Object.freeze({
                training,
                addLoss,
                "randomUniform": (shape, options = {}) => {
                    if (options === null || typeof options !== "object") {
                        throw new TypeError("randomUniform() options must be an object.");
                    }
                    const resolved = validateShape(shape, { "allowBatch": true });
                    const seed = requireSeed(options.seed ?? 0, "The \"seed\" of randomUniform()");
                    return ops.randomUniform(randomStep(), [...resolved], seed, `${streamNames.get(layer)}:random${draws++}`);
                }
            });
        };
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
                produced = layer.call(layerInputs, ops, contextOf(layer));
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

    // For evaluate() and predict() with { weights: "master" }: an inference pass that reads the
    // masters themselves, not rounded to their variables' dtypes. Only where there are masters.
    const hasMasters = [...graph.variables.values()].some((variable) => variable.masterDType !== variable.dtype);
    const masterPass = hasMasters ? withMasterReads(graph, () => forward(false)) : null;

    // One graph input per model output, for the values the output should have.
    const targetNames = outputs.map((_, index) => `target:${index}`);
    const targets = trainingPass.result.values.map((value, index) => ops.input(targetNames[index], [...value.shape], value.dtype));

    const passes = { "training": trainingPass.result.values, "inference": inferencePass.values, "master": masterPass?.values ?? null };
    const parts = {
        inputNames,
        targetNames,
        "outputs": passes,
        "extraLosses": trainingPass.result.extraLosses,
        "trainingAssigns": trainingPass.assigns,
        lossWeights,
        "losses": emitLosses(graph, ops, losses, targets, passes),
        "metrics": emitMetrics(graph, ops, metrics, targets, passes)
    };
    return finishModel(graph, ops, parts, optimizer);
}

// The loss of every sample (shape [batch]) for each loss and each pass that exists:
// [{ name, training, inference, master }].
function emitLosses(graph, ops, losses, targets, passes) {
    const perPass = (values) => (values === null ? null : losses.map((loss, index) => {
        const perSample = withScope(graph, `loss:${loss.name}`, () => loss.call(targets[index], values[index], ops));
        if (!(perSample instanceof SymbolicTensor) || perSample.graph !== graph || !sameShape(perSample.shape, [BATCH])) {
            throw new RangeError(`Loss "${loss.name}" must return one value per sample (shape [batch]).`);
        }
        return perSample;
    }));
    const training = perPass(passes.training);
    const inference = perPass(passes.inference);
    const master = perPass(passes.master);
    return losses.map((loss, index) => ({ "name": loss.name, "training": training[index], "inference": inference[index], "master": master?.[index] ?? null }));
}

// The metrics: their accumulators, declared once; their updates, per pass; their results.
function emitMetrics(graph, ops, metrics, targets, passes) {
    const variables = [];
    metrics.forEach((metric, index) => {
        const state = metricState(metric);
        const before = new Set(graph.variables.keys());
        state.building = { graph, "prefix": `metric:${index}:${metric.name}` };
        try {
            metric.build();
        } finally {
            state.building = null;
        }
        variables.push(...[...graph.variables.keys()].filter((name) => !before.has(name)));
    });
    const updatesOf = (values) => (values === null ? [] : assignsOf(graph, () => {
        metrics.forEach((metric) => withScope(graph, `metric:${metric.name}`, () => metric.update(targets[metric.output], values[metric.output], ops)));
    }).assigns);
    const updates = { "training": updatesOf(passes.training), "inference": updatesOf(passes.inference), "master": updatesOf(passes.master) };
    const results = metrics.map((metric) => {
        const result = withScope(graph, `metric:${metric.name}`, () => metric.result(ops));
        if (!(result instanceof SymbolicTensor) || result.graph !== graph || result.shape.length !== 0) {
            throw new RangeError(`Metric "${metric.name}": result() must return a scalar.`);
        }
        return result;
    });
    return { "names": metrics.map((metric) => metric.name), variables, updates, results };
}

/**
 * Emits the part of a model that follows from `parts` and an optimizer (see the top of the
 * file), and returns what the model runs: { graph, parts, optimizer, inputNames, targetNames,
 * train, evaluate, predict, master, masterVariables, metricResults, metricVariables }.
 * Without an optimizer the model has no training step: `train` is null.
 */
function finishModel(graph, ops, parts, optimizer) {
    const { losses, metrics, outputs } = parts;
    // Fetched as sums, so that the host can average over all samples of an epoch.
    const sumsOf = (pass) => losses.map((loss) => withScope(graph, `loss:${loss.name}`, () => ops.reduceSum(ops.cast(loss[pass], "float64"))));

    let train = null;
    if (optimizer) {
        // The value that training minimises: the weighted mean losses, plus terms from layers.
        let objective = null;
        losses.forEach((loss, index) => {
            const term = ops.mul(ops.reduceMean(loss.training), parts.lossWeights[index]);
            objective = objective ? ops.add(objective, term) : term;
        });
        for (const extra of parts.extraLosses) {
            objective = ops.add(objective, extra);
        }
        if (getDType(objective.dtype).kind !== "float") {
            throw new TypeError("The losses must be float values.");
        }

        // Gradients with respect to every read of a trainable variable. A variable that is
        // read in several places (a shared layer) gets the sum.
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
        const optimizerAssigns = withMasterReads(graph, () => withScope(graph, "optimizer", () => assignsOf(graph, () => optimizer.apply(graph, ops, updates, learningRate)).assigns));
        train = {
            "fetches": sumsOf("training"),
            "assigns": [...parts.trainingAssigns, ...metrics.updates.training, ...optimizerAssigns]
        };
    }

    const masterVariables = [...graph.variables.values()].filter((variable) => variable.masterDType !== variable.dtype);
    return {
        graph,
        parts,
        optimizer,
        "inputNames": parts.inputNames,
        "targetNames": parts.targetNames,
        train,
        "evaluate": { "fetches": sumsOf("inference"), "assigns": metrics.updates.inference },
        "predict": { "fetches": outputs.inference },
        "master": outputs.master === null ? null : {
            "evaluate": { "fetches": sumsOf("master"), "assigns": metrics.updates.master },
            "predict": { "fetches": outputs.master }
        },
        masterVariables,
        "metricResults": metrics.results,
        "metricVariables": metrics.variables
    };
}

// --- Saving and loading -----------------------------------------------------------------------

const PASSES = ["training", "inference", "master"];

/**
 * What a saved model holds of a model's graph (see model/file.js): `graph`, the serialized
 * nodes that `parts` needs and nothing of what finishModel() emitted, and `model`, which says
 * what those nodes are: values as [node, output] and "assign" nodes as positions in
 * `graph.nodes`. The variables that the graph keeps are the ones a saved model has values for.
 */
export function saveParts({ graph, parts }) {
    const inputNodes = [...parts.inputNames, ...parts.targetNames].map((name) => graph.inputs.get(name).node);
    const values = [
        ...PASSES.flatMap((pass) => parts.outputs[pass] ?? []),
        ...parts.extraLosses,
        ...parts.losses.flatMap((loss) => PASSES.map((pass) => loss[pass]).filter(Boolean)),
        ...parts.metrics.results
    ];
    const assigns = [...parts.trainingAssigns, ...PASSES.flatMap((pass) => parts.metrics.updates[pass])];
    const { data, indexOf } = pruneGraphData(serializeGraph(graph), [...values.map((value) => value.node.id), ...assigns.map((node) => node.id), ...inputNodes.map((node) => node.id)]);
    const value = (tensor) => [indexOf.get(tensor.node.id), tensor.index];
    const node = (assign) => indexOf.get(assign.id);
    return {
        "graph": data,
        "model": {
            "inputs": [...parts.inputNames],
            "targets": [...parts.targetNames],
            "outputs": Object.fromEntries(PASSES.map((pass) => [pass, parts.outputs[pass]?.map(value) ?? null])),
            "extraLosses": parts.extraLosses.map(value),
            "trainingAssigns": parts.trainingAssigns.map(node),
            "lossWeights": [...parts.lossWeights],
            "losses": parts.losses.map((loss) => ({ "name": loss.name, ...Object.fromEntries(PASSES.map((pass) => [pass, loss[pass] ? value(loss[pass]) : null])) })),
            "metrics": {
                "names": [...parts.metrics.names],
                "variables": [...parts.metrics.variables],
                "updates": Object.fromEntries(PASSES.map((pass) => [pass, parts.metrics.updates[pass].map(node)])),
                "results": parts.metrics.results.map(value)
            }
        }
    };
}

/**
 * Builds a model again from what saveParts() made (read from a file, so it is checked), and
 * returns what buildModel() returns.
 * - losses, lossWeights, metrics: replace the saved ones (checked already, see checkLoadOptions)
 * - optimizer: the optimizer to train with, or null for a model that only predicts and evaluates
 */
export function rebuildModel({ graph: data, model }, { losses, lossWeights, metrics, optimizer = null } = {}) {
    const damaged = (what) => new TypeError(`The model file is damaged: ${what}.`);
    const isIndex = (item) => Number.isInteger(item) && item >= 0;
    const isRef = (item) => Array.isArray(item) && item.length === 2 && isIndex(item[0]) && isIndex(item[1]);
    const list = (items, test, what) => {
        if (!Array.isArray(items) || !items.every(test)) {
            throw damaged(what);
        }
        return items;
    };
    if (model === null || typeof model !== "object" || data === null || typeof data !== "object") {
        throw damaged("it has no graph or no model description");
    }
    const inputNames = list(model.inputs, (name) => typeof name === "string", "the model inputs");
    const targetNames = list(model.targets, (name) => typeof name === "string", "the targets");
    const outputs = model.outputs ?? {};
    const outputCount = list(outputs.training, isRef, "the outputs").length;
    for (const pass of ["inference", "master"]) {
        if (!(pass === "master" && outputs.master === null) && list(outputs[pass], isRef, "the outputs").length !== outputCount) {
            throw damaged("the passes have different numbers of outputs");
        }
    }
    list(model.extraLosses, isRef, "the extra losses");
    list(model.trainingAssigns, isIndex, "the assignments of the training pass");
    const savedLosses = list(model.losses, (loss) => typeof loss?.name === "string" && isRef(loss.training) && isRef(loss.inference) && (loss.master === null || isRef(loss.master)), "the losses");
    list(model.lossWeights, Number.isFinite, "the loss weights");
    const savedMetrics = model.metrics ?? {};
    list(savedMetrics.names, (name) => typeof name === "string", "the metric names");
    list(savedMetrics.variables, (name) => typeof name === "string", "the metric variables");
    list(savedMetrics.results, isRef, "the metric results");
    PASSES.forEach((pass) => list(savedMetrics.updates?.[pass], isIndex, "the metric updates"));
    if (targetNames.length !== outputCount || savedLosses.length !== outputCount || model.lossWeights.length !== outputCount
        || savedMetrics.results.length !== savedMetrics.names.length || savedLosses.some((loss) => (loss.master === null) !== (outputs.master === null))) {
        throw damaged("its outputs, targets, losses and metrics do not fit together");
    }

    // Only the nodes that are used: replaced losses and metrics are left out, together with
    // their variables, so that the new ones can take their names.
    const roots = [
        ...PASSES.flatMap((pass) => outputs[pass] ?? []).map(([index]) => index),
        ...model.extraLosses.map(([index]) => index),
        ...model.trainingAssigns,
        ...[...inputNames, ...targetNames].map((name) => {
            const index = Array.isArray(data.nodes) ? data.nodes.findIndex((node) => node?.op === "input" && node.attrs?.name === name) : -1;
            if (index < 0) {
                throw damaged(`it has no graph input "${name}"`);
            }
            return index;
        })
    ];
    if (losses === undefined) {
        roots.push(...savedLosses.flatMap((loss) => PASSES.map((pass) => loss[pass]).filter(Boolean)).map(([index]) => index));
    }
    if (metrics === undefined) {
        roots.push(...savedMetrics.results.map(([index]) => index), ...PASSES.flatMap((pass) => savedMetrics.updates[pass]));
    }
    const { "data": pruned, indexOf } = pruneGraphData(data, roots);
    const graph = deserializeGraph(pruned);
    const ops = createBuilder(graph);
    const value = ([index, output]) => {
        const found = graph.nodes[indexOf.get(index)]?.outputs[output];
        if (!found) {
            throw damaged(`it refers to output ${output} of node ${index}, which does not exist`);
        }
        return found;
    };
    const assign = (index) => {
        const found = graph.nodes[indexOf.get(index)];
        if (found?.op !== "assign") {
            throw damaged(`node ${index} is not an assignment`);
        }
        return found;
    };

    const passes = Object.fromEntries(PASSES.map((pass) => [pass, outputs[pass]?.map(value) ?? null]));
    const targets = targetNames.map((name) => graph.inputs.get(name));
    const parts = {
        inputNames,
        targetNames,
        "outputs": passes,
        "extraLosses": model.extraLosses.map(value),
        "trainingAssigns": model.trainingAssigns.map(assign),
        "lossWeights": lossWeights ?? (losses === undefined ? model.lossWeights : losses.map(() => 1)),
        "losses": losses === undefined
            ? savedLosses.map((loss) => ({ "name": loss.name, ...Object.fromEntries(PASSES.map((pass) => [pass, loss[pass] ? value(loss[pass]) : null])) }))
            : emitLosses(graph, ops, losses, targets, passes),
        "metrics": metrics === undefined
            ? {
                "names": savedMetrics.names,
                "variables": savedMetrics.variables.filter((name) => graph.variables.has(name)),
                "updates": Object.fromEntries(PASSES.map((pass) => [pass, savedMetrics.updates[pass].map(assign)])),
                "results": savedMetrics.results.map(value)
            }
            : emitMetrics(graph, ops, metrics, targets, passes)
    };
    // A loaded model has no layer objects to give back.
    return { ...finishModel(graph, ops, parts, optimizer), "release": () => {} };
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
