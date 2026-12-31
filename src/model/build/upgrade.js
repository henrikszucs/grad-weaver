// Saved graphs of older op versions (see "Compatibility" in
// docs/plans/2026-11-27-core-architecture.md): an op whose meaning changed has a new version, and
// its older one stays defined, so that graphs saved with it load, with an upgrade: the same
// computation written with the ops of today (`upgrade` in ops/registry.js). upgradeGraph() builds
// a saved graph again node by node with each upgrade in place of its node, in the node's scope,
// so that everything after it (autodiff, kernels, simplifications) sees only the newest versions.
// rebuildModel() (saved.js) runs it for every model that is loaded or made from a saved form.

import { createBuilder } from "../../core/graph/builder.js";
import { Graph } from "../../core/graph/graph.js";
import { deserializeGraph, serializeGraph } from "../../core/graph/serialize.js";
import { formatShape, sameShape } from "../../core/graph/shape.js";
import { getOp, hasOp } from "../../ops/registry.js";

// True for a node (of a graph, or serialized) of an older version than its op's newest, that
// has an upgrade. What is not such a node is left to deserializeGraph() to judge.
function upgradable({ op, version }) {
    if (typeof op !== "string" || !hasOp(op) || version === getOp(op).version) {
        return false;
    }
    try {
        return getOp(op, version).upgrade !== null;
    } catch {
        return false;
    }
}

// The outputs an upgrade gives for a node, checked against the node's own.
function upgradedOutputs(node, ops, inputs) {
    const definition = getOp(node.op, node.version);
    const given = definition.upgrade(ops, inputs, node.attrs);
    const outputs = definition.outputs.length === 1 ? [given] : given;
    const what = `The upgrade of version ${node.version} of op "${node.op}"`;
    if (!Array.isArray(outputs) || outputs.length !== node.outputs.length) {
        throw new TypeError(`${what} must return ${node.outputs.length === 1 ? "its output" : `an array of its ${node.outputs.length} outputs`}.`);
    }
    outputs.forEach((value, index) => {
        const { shape, dtype } = node.outputs[index];
        if (value?.graph === undefined || !sameShape(value.shape, shape) || value.dtype !== dtype) {
            throw new TypeError(`${what} gives ${value?.dtype ?? String(value)} ${value?.shape ? formatShape(value.shape) : ""} for output ${index}, where the node has ${dtype} ${formatShape(shape)}.`);
        }
    });
    return outputs;
}

/**
 * A saved graph (serialized) with its nodes of older op versions upgraded, or null if it has
 * none: { graph, value, position }, the graph serialized, and where a saved value
 * ([node, output]) and a node's position are in it now (for moveDescription() in saved.js).
 */
export function upgradeGraph(data) {
    if (!Array.isArray(data?.nodes) || !data.nodes.some((node) => node !== null && typeof node === "object" && upgradable(node))) {
        return null;
    }
    const original = deserializeGraph(data);
    const graph = new Graph();
    for (const { name, shape, dtype, masterDType, trainable, frozen } of original.variables.values()) {
        graph.addVariable(name, shape, { dtype, masterDType, trainable, frozen });
    }
    const ops = createBuilder(graph);
    // Original value -> its value now; original node -> the node in its place.
    const values = new Map();
    const nodes = new Map();
    for (const node of original.nodes) {
        graph.scope = node.scope;
        const inputs = node.inputs.map((input) => values.get(input));
        const outputs = upgradable(node) ? upgradedOutputs(node, ops, inputs) : graph.addNode(node.op, inputs, node.attrs, node.version);
        node.outputs.forEach((output, index) => values.set(output, outputs[index]));
        nodes.set(node, graph.nodes.at(-1));
    }
    graph.scope = null;
    return {
        "graph": serializeGraph(graph),
        "value": ([index, output]) => {
            const value = values.get(original.nodes[index].outputs[output]);
            return [value.node.id, value.index];
        },
        "position": (index) => nodes.get(original.nodes[index]).id
    };
}
