// The build of a model's graph: buildModel() turns layers, losses, metrics and an optimizer into
// one graph that holds every kind of step (training, evaluation and prediction), and rebuildModel()
// (saved.js) builds it again from a saved model. See "Compilation pipeline" in
// docs/plans/2026-11-27-core-architecture.md; this is its step 1 and 4 for the reference backend.
// This file is the folder's surface, and the orchestrator of a new model's build.

import { BATCH } from "../../core/graph/batch.js";
import { createBuilder } from "../../core/graph/builder.js";
import { Graph } from "../../core/graph/graph.js";
import { formatShape } from "../../core/graph/shape.js";
import { typeNameOf } from "../../core/naming.js";
import { layerState, sourceReference } from "../../layers/layer.js";
import { Nested } from "../../layers/nested/index.js";
import { finishModel } from "./finish.js";
import { emitPass } from "./forward.js";
import { checkLayers, orderLayers, randomStreamNames, requireUnowned } from "./layers.js";
import { emitLosses, emitMetrics, metricTargets, SAMPLE_WEIGHT, targetFormats } from "./losses-metrics.js";
import { emitDecodingPass, prefillCollector, writtenInput } from "./decoding.js";
import { nestedIncoming, nestedRows } from "./nested.js";
import { checkOptions } from "./options.js";
import { phaseParts } from "./phases.js";
import { assignsOf, withMasterReads } from "./scope.js";
import { chainedAssigns } from "./updates.js";

export { BATCH_WEIGHT } from "./accumulate.js";
export { DECODE_POSITION, modelInputOf } from "./decoding.js";
export { divisorOf, LEARNING_RATE, objectiveOf } from "./finish.js";
export { objectiveWeightInput } from "./phases.js";
export { RANDOM_STEP } from "./forward.js";
export { checkImportOptions, requireOptimizer } from "./options.js";
export { rebuildModel, saveParts } from "./saved.js";
export { optimizerUpdate } from "./scope.js";

// The plan speaks of a training graph and an inference graph. Here both live in one Graph
// object and share its variables and inputs; a run only executes the nodes its fetches and
// assignments depend on, so they behave as two graphs.
//
// A model's graph has two parts:
// - What only the layers, losses and metrics can make, which a saved model holds: the inputs;
//   the training, inference and (with master weights) master passes through the layers; the
//   targets; the losses of each pass; the metrics' accumulators, updates and results. `parts`
//   says which node is what:
//   { inputNames, targetNames (one per output; of a model with phases, one per output that a
//                      metric measures, "target:<output>"),
//     sampleWeight:    the graph input of the samples' weights, or null without `sampleWeights`
//     outputs:         { training, inference, master }: the model outputs of each pass
//                      (master: null without master weights)
//     predictions:     null, or { inference, master }: per output of those passes, what predict()
//                      gives in its place, or null for the output itself (decision 12 of the
//                      model formats plan: an import whose losses read scores and predict()
//                      probabilities; a saved form holds it as `predictions`, MODEL_FORMAT 2)
//     extraLosses:     what layers added with context.addLoss(), in the training pass
//     trainingAssigns: the "assign" nodes that layers emitted in the training pass, one per
//                      variable (a shared layer's updates chained: updates.js)
//     lossWeights:     one number per loss
//     losses:          [{ name, training, inference, master, weight }]: each loss per sample, per
//                      pass, and what the samples weigh in its mean (null: each alike)
//     metrics:         { names, variables, updates: { training, inference, master }, results }
//     decoding:        with `generation`, the decoding pass (decoding.js), else null
//     phases:          only of a model with phases (phases.js): [{ name, losses, variables }] }
//   build() below makes them for a new model, rebuildModel() (saved.js) for a loaded one.
// - What follows from those and an optimizer: the loss sums that steps fetch, the objective,
//   its gradients and the optimizer's update. finishModel() (finish.js) emits it for a new
//   model and for a loaded one alike, so that a loaded model trains as the saved one did, and
//   can be given another optimizer. Its losses and metrics can be replaced as well.

/**
 * Builds the graph of a model. Returns everything the model needs to run its steps (see
 * finishModel()), `layers` (for summary(): { name, type, shapes } of each layer node, in order;
 * a model built from a saved form has none), `frozen` (the names of the weights that freezing a
 * layer froze, which a Nested layer that holds the model may train again), `incoming` where Nested
 * layers' weights start from the models they hold (nested.js), and `release`. With `parallel`
 * (several resources), its training step is split into a gradient step and an update step (split.js).
 *
 * A layer object belongs to one model at a time: its variables live in that model's graph.
 * `release()` gives the layers back, so that they can be used for another model; the model
 * calls it when it is disposed. If building fails, the layers are given back at once.
 *
 * The importers' alone, not options of create(): `predictions`, per output a layer or
 * layer.output(index) that predict() gives in its place, or null for the output; `predictsOnly`,
 * a model without losses, which predicts (decision 15 of the model formats plan).
 */
export function buildModel(options, { parallel = false, accumulate, predictions = null, predictsOnly = false } = {}) {
    const checked = checkOptions(options, { predictsOnly });
    // The layers this call has taken.
    const taken = [];
    const release = () => {
        taken.forEach((state) => {
            state.built = false;
            state.wrapper = null;
            state.prefix = null;
        });
        taken.length = 0;
    };
    try {
        // rebuild() gives the layers back and builds the model again, its training step split or not
        // (distribution "auto").
        const rebuild = (next) => {
            release();
            return buildModel(options, { "parallel": next, accumulate, predictions, predictsOnly });
        };
        return { ...build(checked, predictionReferences(predictions, checked.outputs), taken, parallel, accumulate), release, rebuild };
    } catch (error) {
        release();
        throw error;
    }
}

// The references of buildModel()'s `predictions` (as model outputs are given), checked: null where
// none differs from its output.
function predictionReferences(predictions, outputs) {
    if (predictions === null) {
        return null;
    }
    if (!Array.isArray(predictions) || predictions.length !== outputs.length) {
        throw new TypeError("A model's predictions are one per output: a layer, layer.output(index), or null.");
    }
    const references = predictions.map((prediction, index) => {
        if (prediction === null) {
            return null;
        }
        const reference = sourceReference(prediction);
        if (!reference) {
            throw new TypeError("A model's prediction is a layer, layer.output(index), or null.");
        }
        const output = outputs[index];
        return reference.layer === output.layer && reference.index === output.index ? null : reference;
    });
    return references.some((reference) => reference !== null) ? references : null;
}

// What the decoding pass (decoding.js) goes through: the model's layers; of a model with phases
// those its outputs depend on, since the objectives' layers (a discriminator, a loss) need not
// work a step at a time, and generation does not read them. With the input written (`generation`:
// { input }, of which input is null for true), and the names of the other inputs the outputs
// depend on, which are held.
function decodingLayers(layers, inputs, outputs, phased, generation) {
    const order = phased ? orderLayers(outputs) : layers.order;
    const needed = inputs.filter((input) => order.includes(input));
    const written = writtenInput(needed, generation.input, phased);
    const heldInputs = needed.filter((input) => input !== written).map((input) => `input:${input.name}`);
    return { ...layers, order, "outputs": phased ? outputs : layers.outputs, written, heldInputs };
}

// Makes the parts of a new model (see above) from the checked options of model.create(), and
// finishes its graph (with its training step split for several resources: `parallel`). The layers
// it builds are added to `taken`.
function build({ inputs, outputs: modelOutputs, losses, metrics, lossWeights, sampleWeights, generation, optimizer, phases }, predictions, taken, parallel, accumulate) {
    const graph = new Graph();
    // The compile option `accumulate` (sums.js): every product of the graph sums so.
    graph.accumulate = accumulate === "float32" ? "float32" : null;
    const ops = createBuilder(graph);

    // The objectives of a model's phases (phases.js) are emitted as outputs after the model's own.
    const outputs = [...modelOutputs, ...(phases ?? []).flatMap((phase) => phase.objectives)];
    const own = (values) => values?.slice(0, modelOutputs.length) ?? null;
    const objectives = (values) => values?.slice(modelOutputs.length) ?? null;
    const order = orderLayers([...outputs, ...(predictions ?? []).filter((prediction) => prediction !== null)]);
    checkLayers(order, inputs);
    const { seedNames, streamNames } = randomStreamNames(order);

    // One graph input per model input, shared by the training and the inference pass.
    const inputNames = inputs.map((input) => `input:${input.name}`);
    const placeholders = new Map(inputs.map((input, index) => {
        const { shape, dtype } = layerState(input).input;
        return [input, ops.input(inputNames[index], [BATCH, ...shape], dtype)];
    }));

    // Emits the ops of every layer, in order. Returns the model outputs and the extra loss
    // terms that layers added. `frozen`: the variables that freezing a layer froze (forward.js).
    const frozen = new Set();
    const layers = { order, placeholders, outputs, predictions, seedNames, streamNames, taken, frozen };
    const forward = (training, prefill = null) => emitPass(graph, ops, layers, training, prefill);

    requireUnowned(order);

    const trainingPass = assignsOf(graph, () => forward(true));
    // With generation, the inference pass tells what each layer's decoding starts from.
    const collector = generation ? prefillCollector() : null;
    const inferencePass = forward(false, collector?.prefill ?? null);

    for (const value of [...own(trainingPass.result.values), ...(trainingPass.result.predicted ?? []).filter((each) => each !== null)]) {
        if (value.shape[0] !== BATCH) {
            throw new RangeError(`A model output must keep the batch dimension first, but one has shape ${formatShape(value.shape)}.`);
        }
    }

    // For evaluate() and predict() with { weights: "master" }: an inference pass that reads the
    // masters themselves, not rounded to their variables' dtypes. Only where there are masters.
    const hasMasters = [...graph.variables.values()].some((variable) => variable.masterDType !== variable.dtype);
    const masterPass = hasMasters ? withMasterReads(graph, () => forward(false)) : null;
    const decoding = generation ? emitDecodingPass(graph, ops, decodingLayers(layers, inputs, modelOutputs, phases !== null, generation), collector.values, inferencePass.results) : null;

    // One graph input per model output, for the values the output should have, in the format
    // that its loss asks for (by default the output's own shape and dtype).
    // A model with phases has no losses: it has targets for the outputs its metrics measure.
    const formats = losses.length === 0
        ? metricTargets(own(trainingPass.result.values), metrics)
        : targetFormats(trainingPass.result.values, losses, metrics).map((format, output) => ({ output, ...format }));
    const targetNames = formats.map(({ output }) => `target:${output}`);
    // By output.
    const targets = [];
    formats.forEach(({ output, shape, dtype }, index) => {
        targets[output] = ops.input(targetNames[index], shape, dtype);
    });
    const sampleWeight = sampleWeights ? ops.input(SAMPLE_WEIGHT, [BATCH], "float32") : null;

    const all = { "training": trainingPass.result.values, "inference": inferencePass.values, "master": masterPass?.values ?? null };
    const passes = { "training": own(all.training), "inference": own(all.inference), "master": own(all.master) };
    const phased = phases === null ? null : phaseParts(graph, ops, phases, { "training": objectives(all.training), "inference": objectives(all.inference), "master": objectives(all.master) }, sampleWeight);
    const parts = {
        inputNames,
        targetNames,
        "sampleWeight": sampleWeights ? SAMPLE_WEIGHT : null,
        "outputs": passes,
        "predictions": predictions === null ? null : { "inference": inferencePass.predicted, "master": masterPass?.predicted ?? null },
        "extraLosses": trainingPass.result.extraLosses,
        "trainingAssigns": chainedAssigns(graph, trainingPass.assigns, trainingPass.result.calls, phased),
        "lossWeights": phased?.lossWeights ?? lossWeights,
        "losses": phased?.losses ?? emitLosses(graph, ops, losses, targets, passes, sampleWeight),
        ...(phased ? { "phases": phased.phases } : {}),
        "metrics": emitMetrics(graph, ops, metrics, targets, passes),
        decoding
    };
    // For model.summary(): each layer node, in order, with its type and its outputs' shapes; and
    // for importWeights() with PyTorch's layout (model/import/), the layer whose variables it uses
    // (`prefix`: they are "<prefix>/<name>") and the layers inside it, each { prefix, type, inner,
    // layer }, `layer` the layer object (a custom layer's class may say its layout). A Nested
    // layer node is the layers of the model it holds, each with `nested`, the node's name (nested.js).
    const innerOf = (outer) => taken.filter((state) => state.wrapper === outer)
        .map((state) => ({ "prefix": state.prefix, "type": typeNameOf(state.original), "inner": innerOf(state.original), "layer": state.original }));
    const described = order.flatMap((layer, index) => {
        const { original } = layerState(layer);
        return original instanceof Nested ? nestedRows(layer)
            : [{ "name": layer.name, "type": typeNameOf(original), "shapes": trainingPass.result.shapes[index], "prefix": original.name, "inner": innerOf(original), layer }];
    });
    // What predict() reads, as layers or layer outputs (an output's prediction where it has one):
    // the outputs of an export that writes layers (Keras's).
    const outputLayers = modelOutputs.map((output, index) => predictions?.[index] ?? output);
    // The weights of Nested layers start from the models they hold (nested.js).
    const incoming = nestedIncoming(taken);
    return { ...finishModel(graph, ops, parts, phases?.map((phase) => phase.optimizer) ?? optimizer, { parallel }), "layers": described, outputLayers, frozen, ...(incoming === null ? {} : { incoming }) };
}
