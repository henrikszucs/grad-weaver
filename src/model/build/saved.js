// The saving half of the build: saveParts() is what a saved model holds of a model's graph
// (see model/file/), and rebuildModel() builds the model again from it, with the losses,
// metrics and optimizer it is given.

import { createBuilder } from "../../core/graph/builder.js";
import { deserializeGraph, pruneGraphData, serializeGraph } from "../../core/graph/serialize.js";
import { damaged } from "../file/format.js";
import { checkDecoding, decodingNodes, mapDecoding } from "./decoding.js";
import { finishModel } from "./finish.js";
import { checkTargets, emitLosses, emitMetrics, targetFormats } from "./losses-metrics.js";
import { accumulateOf, withAccumulate } from "./sums.js";
import { upgradeGraph } from "./upgrade.js";

// The passes through the layers that a model's parts are given for (see index.js).
export const PASSES = ["training", "inference", "master"];

// A loss of a model's parts or description with each value mapped: its passes', and its weight
// where it has one. A description without weights has no such key, as files had none before them.
const mapLoss = ({ name, weight, ...values }, map) => ({
    name,
    ...Object.fromEntries(PASSES.map((pass) => [pass, values[pass] ? map(values[pass]) : null])),
    ...(weight ? { "weight": map(weight) } : {})
});

// The values of a loss: its passes', and its weight.
const valuesOf = (loss) => [...PASSES.map((pass) => loss[pass]), loss.weight].filter(Boolean);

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
        ...(model.decoding === undefined ? {} : { "decoding": mapDecoding(model.decoding, { value, output }) })
    };
}

/**
 * What a saved model holds of a model's graph (see model/file/): `graph`, the serialized
 * nodes that `parts` needs and nothing of what finishModel() emitted, and `model`, which says
 * what those nodes are: values as [node, output] and "assign" nodes as positions in
 * `graph.nodes`. The variables that the graph keeps are the ones a saved model has values for.
 */
export function saveParts({ graph, parts }) {
    const weightName = parts.sampleWeight === null ? [] : [parts.sampleWeight];
    const decoding = decodingNodes(parts.decoding);
    const inputNodes = [...parts.inputNames, ...parts.targetNames, ...weightName, ...decoding.inputs].map((name) => graph.inputs.get(name).node);
    const values = [
        ...decoding.values,
        ...PASSES.flatMap((pass) => parts.outputs[pass] ?? []),
        ...parts.extraLosses,
        ...parts.losses.flatMap(valuesOf),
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
            ...(parts.sampleWeight === null ? {} : { "sampleWeight": parts.sampleWeight }),
            "outputs": Object.fromEntries(PASSES.map((pass) => [pass, parts.outputs[pass]?.map(value) ?? null])),
            "extraLosses": parts.extraLosses.map(value),
            "trainingAssigns": parts.trainingAssigns.map(node),
            "lossWeights": [...parts.lossWeights],
            "losses": parts.losses.map((loss) => mapLoss(loss, value)),
            "metrics": {
                "names": [...parts.metrics.names],
                "variables": [...parts.metrics.variables],
                "updates": Object.fromEntries(PASSES.map((pass) => [pass, parts.metrics.updates[pass].map(node)])),
                "results": parts.metrics.results.map(value)
            },
            // Only in the files of models that generate.
            ...(parts.decoding ? { "decoding": mapDecoding(parts.decoding, { value }) } : {})
        }
    };
}


/**
 * Checks what saveParts() made, read from a file, before it is used: the serialized `data` and
 * the description `model`. Returns the lists that rebuildModel() uses: { inputNames,
 * targetNames, weightName (the samples' weights, in a list: none or one), outputs, savedLosses,
 * savedMetrics }.
 */
function checkDescription(data, model) {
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
    if (!checkDecoding(model.decoding, outputCount, isRef)) {
        throw damaged("the decoding pass");
    }
    if (targetNames.length !== outputCount || savedLosses.length !== outputCount || model.lossWeights.length !== outputCount
        || savedMetrics.results.length !== savedMetrics.names.length || savedLosses.some((loss) => (loss.master === null) !== (outputs.master === null))) {
        throw damaged("its outputs, targets, losses and metrics do not fit together");
    }
    return { inputNames, targetNames, weightName, outputs, savedLosses, savedMetrics };
}

/**
 * Builds a model again from what saveParts() made (read from a file, so it is checked), and
 * returns what buildModel() returns.
 * - losses, lossWeights, metrics: replace the saved ones (checked already, see checkImportOptions)
 * - optimizer: the optimizer to train with, or null for a model that only predicts and evaluates
 */
export function rebuildModel(saved, { losses, lossWeights, metrics, optimizer = null } = {}, { parallel = false, accumulate } = {}) {
    checkDescription(saved.graph, saved.model);
    // Nodes of older op versions are upgraded (upgrade.js) before anything is built on them.
    const upgraded = upgradeGraph(saved.graph);
    const { graph: data, model } = upgraded === null ? saved : { "graph": upgraded.graph, "model": moveDescription(saved.model, upgraded) };
    const { inputNames, targetNames, weightName, outputs, savedLosses, savedMetrics } = checkDescription(data, model);

    // Only the nodes that are used: replaced losses and metrics are left out, together with
    // their variables, so that the new ones can take their names. The targets stay unless both
    // are replaced: then the new losses say what the targets are.
    const keepTargets = losses === undefined || metrics === undefined;
    const decoding = decodingNodes(model.decoding);
    const roots = [
        ...PASSES.flatMap((pass) => outputs[pass] ?? []).map(([index]) => index),
        ...decoding.values.map(([index]) => index),
        ...model.extraLosses.map(([index]) => index),
        ...model.trainingAssigns,
        ...[...inputNames, ...weightName, ...decoding.inputs, ...(keepTargets ? targetNames : [])].map((name) => {
            const index = Array.isArray(data.nodes) ? data.nodes.findIndex((node) => node?.op === "input" && node.attrs?.name === name) : -1;
            if (index < 0) {
                throw damaged(`it has no graph input "${name}"`);
            }
            return index;
        })
    ];
    if (losses === undefined) {
        roots.push(...savedLosses.flatMap(valuesOf).map(([index]) => index));
    }
    if (metrics === undefined) {
        roots.push(...savedMetrics.results.map(([index]) => index), ...PASSES.flatMap((pass) => savedMetrics.updates[pass]));
    }
    const { "data": pruned, indexOf } = pruneGraphData(data, roots);
    // The compile option `accumulate`, where it is given, for every product; else what they were
    // saved with, which the products the graph adds follow (sums.js).
    const products = accumulate === undefined ? pruned : withAccumulate(pruned, accumulate);
    const graph = deserializeGraph(products);
    graph.accumulate = accumulateOf(products);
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
    let targets;
    if (keepTargets) {
        // Losses or metrics that replace the saved ones must take the targets the model keeps.
        targets = targetNames.map((name) => graph.inputs.get(name));
        if (losses !== undefined) {
            checkTargets(targets, passes.training, losses.map((owner, index) => ({ "kind": "Loss", owner, index })), "metrics");
        }
        if (metrics !== undefined) {
            checkTargets(targets, passes.training, metrics.map((owner) => ({ "kind": "Metric", owner, "index": owner.output })), "losses");
        }
    } else {
        targets = targetFormats(passes.training, losses, metrics).map((format, index) => ops.input(targetNames[index], format.shape, format.dtype));
    }
    const [sampleWeight = null] = weightName;
    const parts = {
        inputNames,
        targetNames,
        sampleWeight,
        "outputs": passes,
        "extraLosses": model.extraLosses.map(value),
        "trainingAssigns": model.trainingAssigns.map(assign),
        "lossWeights": lossWeights ?? (losses === undefined ? model.lossWeights : losses.map(() => 1)),
        "losses": losses === undefined
            ? savedLosses.map((loss) => ({ "weight": null, ...mapLoss(loss, value) }))
            : emitLosses(graph, ops, losses, targets, passes, sampleWeight === null ? null : graph.inputs.get(sampleWeight)),
        "metrics": metrics === undefined
            ? {
                "names": savedMetrics.names,
                "variables": savedMetrics.variables.filter((name) => graph.variables.has(name)),
                "updates": Object.fromEntries(PASSES.map((pass) => [pass, savedMetrics.updates[pass].map(assign)])),
                "results": savedMetrics.results.map(value)
            }
            : emitMetrics(graph, ops, metrics, targets, passes),
        "decoding": mapDecoding(model.decoding, { value })
    };
    // A loaded model has no layer objects to give back.
    return { ...finishModel(graph, ops, parts, optimizer, { parallel }), "release": () => {} };
}
