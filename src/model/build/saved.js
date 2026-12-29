// The saving half of the build: saveParts() is what a saved model holds of a model's graph
// (see model/file/), and rebuildModel() builds the model again from it, with the losses,
// metrics and optimizer it is given. What the description is and its checks are in
// description.js.

import { createBuilder } from "../../core/graph/builder.js";
import { deserializeGraph, pruneGraphData, serializeGraph } from "../../core/graph/serialize.js";
import { damaged } from "../file/format.js";
import { decodingNodes, mapDecoding } from "./decoding.js";
import { checkDescription, mapLoss, mapPredictions, moveDescription, PASSES, valuesOf } from "./description.js";
import { finishModel } from "./finish.js";
import { checkTargets, emitLosses, emitMetrics, targetFormats } from "./losses-metrics.js";
import { accumulateOf, withAccumulate } from "./sums.js";
import { upgradeGraph } from "./upgrade.js";

export { moveDescription, PASSES } from "./description.js";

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
    const predicted = Object.values(parts.predictions ?? {}).flatMap((list) => list ?? []).filter((each) => each !== null);
    const values = [
        ...decoding.values,
        ...PASSES.flatMap((pass) => parts.outputs[pass] ?? []),
        ...predicted,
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
            // Only where predict() gives another value than an output (MODEL_FORMAT 2).
            ...(parts.predictions ? { "predictions": mapPredictions(parts.predictions, value) } : {}),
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
            // Only in the files of models with phases (phases.js; MODEL_FORMAT 3, with an `every` 4).
            ...(parts.phases ? { "phases": parts.phases.map(({ name, losses, variables, every }) => ({ name, "losses": [...losses], "variables": [...variables], ...(every > 1 ? { every } : {}) })) } : {}),
            // Only in the files of models that generate.
            ...(parts.decoding ? { "decoding": mapDecoding(parts.decoding, { value }) } : {}),
            // Only in the files of imported models: where each weight came from.
            ...(parts.sources ? { "sources": sourcesOf(parts.sources, graph) } : {})
        }
    };
}

// The sources of the weights (an import's) that a graph has variables for.
const sourcesOf = (sources, graph) => Object.fromEntries(Object.entries(sources).filter(([name]) => graph.variables.has(name)));

/**
 * Builds a model again from what saveParts() made (read from a file, so it is checked), and
 * returns what buildModel() returns.
 * - losses, lossWeights, metrics: replace the saved ones (checked already, see checkImportOptions)
 * - optimizer: the optimizer to train with, or null for a model that only predicts and evaluates;
 *              of a model with phases, one per phase
 * - starts:    how variables start, by name (deserializeGraph()'s); else they start from zeros
 */
export function rebuildModel(saved, { losses, lossWeights, metrics, optimizer = null } = {}, { parallel = false, accumulate, starts } = {}) {
    checkDescription(saved.graph, saved.model);
    // Nodes of older op versions are upgraded (upgrade.js) before anything is built on them.
    const upgraded = upgradeGraph(saved.graph);
    const { graph: data, model } = upgraded === null ? saved : { "graph": upgraded.graph, "model": moveDescription(saved.model, upgraded) };
    const { inputNames, targetNames, weightName, outputs, savedLosses, savedMetrics } = checkDescription(data, model);
    // A model with phases keeps its objectives, and trains with one optimizer per phase or not at all.
    if (model.phases !== undefined && (losses !== undefined || lossWeights !== undefined || metrics !== undefined || !(optimizer === null || (Array.isArray(optimizer) && optimizer.length === model.phases.length)))) {
        throw new TypeError("This model trains in phases, each with its objectives and its optimizer: it takes no \"losses\", \"lossWeights\", \"metrics\" or \"optimizer\" of another kind.");
    }

    // Only the nodes that are used: replaced losses and metrics are left out, together with
    // their variables, so that the new ones can take their names. The targets stay unless both
    // are replaced, or the model has none (it only predicts): then the new losses say what the
    // targets are.
    const keepTargets = (losses === undefined || metrics === undefined) && targetNames.length > 0;
    if (targetNames.length === 0 && losses === undefined && (metrics !== undefined || lossWeights !== undefined)) {
        throw new TypeError("model.import(): this model has no losses, it predicts; \"metrics\" and \"lossWeights\" need \"losses\" too.");
    }
    const decoding = decodingNodes(model.decoding);
    const roots = [
        ...PASSES.flatMap((pass) => outputs[pass] ?? []).map(([index]) => index),
        ...Object.values(model.predictions ?? {}).flatMap((list) => list ?? []).filter((ref) => ref !== null).map(([index]) => index),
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
    const graph = deserializeGraph(products, starts);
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
    } else if (losses !== undefined) {
        targets = targetFormats(passes.training, losses, metrics ?? []).map((format, index) => ops.input(targetNames[index] ?? `target:${index}`, format.shape, format.dtype));
    } else {
        targets = [];
    }
    const names = targets.map((target, index) => targetNames[index] ?? `target:${index}`);
    const [sampleWeight = null] = weightName;
    const parts = {
        inputNames,
        "targetNames": names,
        sampleWeight,
        "outputs": passes,
        "predictions": model.predictions === undefined ? null : mapPredictions(model.predictions, value),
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
        "decoding": mapDecoding(model.decoding, { value }),
        ...(model.phases === undefined ? {} : { "phases": model.phases.map(({ name, losses: positions, variables, every }) => ({ name, "losses": positions, "variables": variables.filter((variable) => graph.variables.has(variable)), ...(every > 1 ? { every } : {}) })) }),
        "sources": model.sources === undefined ? null : sourcesOf(model.sources, graph)
    };
    // A loaded model has no layer objects to give back; rebuild() builds it again, its training
    // step split or not (distribution "auto").
    return {
        ...finishModel(graph, ops, parts, optimizer, { parallel }),
        "release": () => {},
        "rebuild": (next) => rebuildModel(saved, { losses, lossWeights, metrics, optimizer }, { "parallel": next, accumulate })
    };
}
