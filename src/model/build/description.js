// A saved model's description (what saveParts() of saved.js makes as `model`, beside its graph):
// the passes it is given for, its losses' values, the description after its graph's nodes moved
// (moveDescription(), for upgrades, quantizing and precision plans), the checks of one read from a
// file (checkDescription()), and what predict() fetches of a pass (predictedOf()): an output's
// prediction where a model has one (decision 12 of the model formats plan), else the output.

import { damaged } from "../file/format.js";
import { checkDecoding, mapDecoding } from "./decoding.js";

// The passes through the layers that a model's parts are given for (see index.js).
export const PASSES = ["training", "inference", "master"];

// A loss of a model's parts or description with each value mapped: its passes', and its weight
// where it has one. A description without weights has no such key, as files had none before them.
export const mapLoss = ({ name, weight, ...values }, map) => ({
    name,
    ...Object.fromEntries(PASSES.map((pass) => [pass, values[pass] ? map(values[pass]) : null])),
    ...(weight ? { "weight": map(weight) } : {})
});

/**
 * What predict() fetches of a pass ("inference" or "master") of a model's parts or saved
 * description: each output's prediction where it has one, else the output. Null where the model
 * has no such pass.
 */
export function predictedOf(described, pass) {
    const outputs = described.outputs[pass];
    return outputs ? outputs.map((output, index) => described.predictions?.[pass]?.[index] ?? output) : null;
}

// The predictions of a model's parts or description with each value mapped, nulls kept: the
// inference pass's and the master pass's.
export const mapPredictions = (predictions, map) => Object.fromEntries(["inference", "master"]
    .map((pass) => [pass, predictions[pass]?.map((value) => (value === null ? null : map(value))) ?? null]));

// The values of a loss: its passes', and its weight.
export const valuesOf = (loss) => [...PASSES.map((pass) => loss[pass]), loss.weight].filter(Boolean);

/**
 * A saved model's description (what saveParts() makes as `model`) after its graph's nodes moved:
 * `value` gives a value's new [node, output], `position` an assignment's new position, and
 * `output` (default `value`) a model output's, where those read other values than the rest.
 */
export function moveDescription(model, { value, position, output = value }) {
    const perPass = (refs, map) => Object.fromEntries(PASSES.map((pass) => [pass, refs[pass]?.map(map) ?? null]));
    return {
        ...model,
        "outputs": perPass(model.outputs, output),
        "extraLosses": model.extraLosses.map(value),
        "trainingAssigns": model.trainingAssigns.map(position),
        "losses": model.losses.map((loss) => mapLoss(loss, value)),
        "metrics": { ...model.metrics, "updates": perPass(model.metrics.updates, position), "results": model.metrics.results.map(value) },
        ...(model.predictions === undefined ? {} : { "predictions": mapPredictions(model.predictions, output) }),
        ...(model.decoding === undefined ? {} : { "decoding": mapDecoding(model.decoding, { value, output }) })
    };
}

/**
 * Checks what saveParts() made, read from a file, before it is used: the serialized `data` and
 * the description `model`. Returns the lists that rebuildModel() uses: { inputNames,
 * targetNames, weightName (the samples' weights, in a list: none or one), outputs, savedLosses,
 * savedMetrics }.
 */
export function checkDescription(data, model) {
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
    const weightName = list(model.sampleWeight === undefined ? [] : [model.sampleWeight], (name) => typeof name === "string", "the samples' weights");
    const outputs = model.outputs ?? {};
    const outputCount = list(outputs.training, isRef, "the outputs").length;
    for (const pass of ["inference", "master"]) {
        if (!(pass === "master" && outputs.master === null) && list(outputs[pass], isRef, "the outputs").length !== outputCount) {
            throw damaged("the passes have different numbers of outputs");
        }
    }
    list(model.extraLosses, isRef, "the extra losses");
    list(model.trainingAssigns, isIndex, "the assignments of the training pass");
    const savedLosses = list(model.losses, (loss) => typeof loss?.name === "string" && isRef(loss.training) && isRef(loss.inference) && (loss.master === null || isRef(loss.master)) && (loss.weight === undefined || isRef(loss.weight)), "the losses");
    list(model.lossWeights, Number.isFinite, "the loss weights");
    const savedMetrics = model.metrics ?? {};
    list(savedMetrics.names, (name) => typeof name === "string", "the metric names");
    list(savedMetrics.variables, (name) => typeof name === "string", "the metric variables");
    list(savedMetrics.results, isRef, "the metric results");
    PASSES.forEach((pass) => list(savedMetrics.updates?.[pass], isIndex, "the metric updates"));
    if (!checkDecoding(model.decoding, outputCount, inputNames, isRef)) {
        throw damaged("the decoding pass");
    }
    // A prediction per output of each pass that predicts, or null where it predicts the output.
    const { predictions } = model;
    if (predictions !== undefined) {
        const fits = (pass) => (outputs[pass] === null && pass === "master" ? predictions?.[pass] === null : Array.isArray(predictions?.[pass])
            && predictions[pass].length === outputCount && predictions[pass].every((item) => item === null || isRef(item)));
        if (!fits("inference") || !fits("master")) {
            throw damaged("its predictions");
        }
    }
    // How an import converted each weight (decision 9 of the model formats plan): variable ->
    // { name, permutation } of the file it came from.
    const { sources } = model;
    if (sources !== undefined && (sources === null || typeof sources !== "object" || !Object.values(sources).every((source) => typeof source?.name === "string"
        && Array.isArray(source.permutation) && source.permutation.every(isIndex)))) {
        throw damaged("the sources of its weights");
    }
    // A model that predicts has no targets, losses or metrics at all (decision 15 of the model
    // formats plan); any other has a target and a loss per output.
    const predicts = targetNames.length === 0 && savedLosses.length === 0 && model.lossWeights.length === 0 && savedMetrics.names.length === 0
        && PASSES.every((pass) => savedMetrics.updates[pass].length === 0);
    const trains = targetNames.length === outputCount && savedLosses.length === outputCount && model.lossWeights.length === outputCount;
    // One with phases (phases.js) has objectives for losses, as many as it likes, and targets only
    // for the outputs that its metrics measure.
    const { phases } = model;
    const isPhase = (phase) => typeof phase?.name === "string" && Array.isArray(phase.losses) && phase.losses.every((position) => isIndex(position) && position < savedLosses.length)
        && Array.isArray(phase.variables) && phase.variables.every((name) => typeof name === "string") && (phase.every === undefined || (Number.isInteger(phase.every) && phase.every > 1));
    const phased = phases !== undefined && Array.isArray(phases) && phases.length > 0 && phases.every(isPhase) && targetNames.length <= outputCount && savedLosses.length > 0
        && model.lossWeights.length === savedLosses.length && (targetNames.length === 0) === (savedMetrics.names.length === 0);
    if (phases !== undefined && !phased) {
        throw damaged("its phases");
    }
    if (!(predicts || trains || phased) || savedMetrics.results.length !== savedMetrics.names.length || savedLosses.some((loss) => (loss.master === null) !== (outputs.master === null))) {
        throw damaged("its outputs, targets, losses and metrics do not fit together");
    }
    return { inputNames, targetNames, weightName, outputs, savedLosses, savedMetrics };
}
