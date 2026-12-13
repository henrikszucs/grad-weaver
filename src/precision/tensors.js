// What a precision plan can change in a model (see docs/plans/done/2026-12-01-precision-optimization.md),
// found in its saved form (saveParts() in model/build/saved.js): the weights, its trained float
// variables and scaled weights (int8 or int4 codes of a float master, core/dtype/scaled.js); and
// each layer's outputs, the float values that the nodes of a layer's scope make and that a node of
// another scope uses, or that are model outputs. Dtypes and shapes come from the graph
// deserialized, whose nodes are at the positions of the saved ones.

import { getDType, isScaledWeight } from "../core/dtype/index.js";
import { deserializeGraph } from "../core/graph/serialize.js";
import { isBuiltInScope } from "../core/naming.js";
import { PASSES } from "../model/build/saved.js";

// A value of the saved graph, [node, output], as a key.
function keyOf([node, output]) {
    return `${node}:${output}`;
}

// True for the scope of a layer: not the losses', the metrics' or the optimizer's, and not none.
function isLayerScope(scope) {
    return typeof scope === "string" && !isBuiltInScope(scope);
}

// The positions of the nodes that a pass needs: its outputs, its losses and its metric updates.
export function rootsOf(model, pass) {
    return [
        ...(model.outputs[pass] ?? []).map(([node]) => node),
        // A prediction is not an ancestor of the output it is made from.
        ...(model.predictions?.[pass] ?? []).filter((ref) => ref !== null).map(([node]) => node),
        ...model.losses.map((loss) => loss[pass]).filter(Boolean).map(([node]) => node),
        ...(model.metrics.updates[pass] ?? [])
    ];
}

// The positions of the nodes that `roots` depend on, the roots included.
export function ancestorsOf(nodes, roots) {
    const found = new Set();
    const pending = [...roots];
    while (pending.length > 0) {
        const index = pending.pop();
        if (!found.has(index)) {
            found.add(index);
            pending.push(...nodes[index].inputs.map(([source]) => source));
        }
    }
    return found;
}

/**
 * The candidates of a plan in a saved model ({ graph, model }):
 * - weights: variable name -> { name, dtype, masterDType, shape }
 * - layers:  layer name -> [{ ref: [node, output], dtype, shape, inference }], its float
 *            outputs in every pass; `inference` is true for those of the inference pass
 * - graph:   the saved graph, deserialized (given, where the caller has it already)
 */
export function tensorsOf({ graph: data, model }, graph = deserializeGraph(data)) {
    const weights = new Map();
    for (const { name, dtype, masterDType, shape, trainable } of graph.variables.values()) {
        if (trainable && (getDType(dtype).kind === "float" || isScaledWeight({ dtype, masterDType }))) {
            weights.set(name, { name, dtype, masterDType, "shape": [...shape] });
        }
    }
    // Values that a node of another scope uses, or that are model outputs.
    const outside = new Map();
    data.nodes.forEach((node, index) => {
        for (const ref of node.inputs) {
            if ((data.nodes[ref[0]].scope ?? null) !== (node.scope ?? null)) {
                outside.set(keyOf(ref), ref);
            }
        }
    });
    // The model outputs of every pass and their predictions, the decoding pass's too (a model that
    // generates).
    const predicted = Object.values(model.predictions ?? {}).flatMap((list) => list ?? []).filter((ref) => ref !== null);
    [...PASSES.flatMap((pass) => model.outputs[pass] ?? []), ...predicted, ...(model.decoding?.outputs ?? [])].forEach((ref) => outside.set(keyOf(ref), ref));
    const inference = ancestorsOf(data.nodes, rootsOf(model, "inference"));
    const layers = new Map();
    for (const ref of [...outside.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1])) {
        const scope = data.nodes[ref[0]].scope;
        const value = graph.nodes[ref[0]].outputs[ref[1]];
        if (isLayerScope(scope) && getDType(value.dtype).kind === "float") {
            const list = layers.get(scope) ?? [];
            list.push({ ref, "dtype": value.dtype, "shape": [...value.shape], "inference": inference.has(ref[0]) });
            layers.set(scope, list);
        }
    }
    return { weights, layers, graph };
}
