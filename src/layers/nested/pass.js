// The pass of a Nested layer (index.js): the held model's pass, copied node by node into the graph
// of the model that holds the layer (core/graph/copy.js), with the batch kept a symbol. Which pass:
// in a training step, the held model's training pass where the layer's `training` says so, else
// its inference pass; in a prediction its inference pass; in the master pass (model/build/scope.js
// withMasterReads()) its master pass, or its inference pass where it has no masters. Each read of
// a weight becomes a read of its own of the layer's variable; random numbers come from the layer
// node's own streams; the training pass's updates (batch normalization's averages) are assigned,
// and the terms its layers add to the objective are added where something they depend on trains.

import { copyNodes } from "../../core/graph/copy.js";
import { neededNodes } from "../../core/runtime/step.js";
import { RANDOM_STREAM } from "../layer.js";

/**
 * Copies the pass of the held model that this pass of the model calls for (`context`, a layer's
 * call() context) onto `inputs`: `held` is what the layer's build() made ({ plan, needed, weights },
 * index.js). Returns the values the layer gives.
 */
export function copyPass(layer, held, inputs, ops, context) {
    const graph = inputs[0].graph;
    const { plan, needed, weights } = held;
    const pass = passFor(layer, plan, graph, context);
    const training = context.training && layer.training;
    const assigns = training ? pass.assigns : [];
    // In a training step, the terms of the objective (the training pass's) whose weights train.
    const extras = context.training ? plan.passes.training.extras.filter((extra) => readsTrained(extra, weights)) : [];
    const nodes = ordered(neededNodes([...pass.ends, ...assigns.map(({ value }) => value), ...extras], []));
    const copied = new Map(needed.map((input, position) => [input.value, inputs[position]]));
    const streams = streamsOf(nodes, context);
    if (plan.random !== null && nodes.some((node) => node.inputs.includes(plan.random))) {
        copied.set(plan.random, streams.step ?? context[RANDOM_STREAM]().step);
    }
    const base = graph.scope;
    const scope = (inner) => (inner === null ? base : `${base}/${inner}`);
    copyNodes(graph, nodes, copied, null, {
        "read": (node) => {
            const value = graph.addNode("read", [], { "variable": weights.get(node.attrs.variable).name })[0];
            // A weight that trains here and did not there is kept in a master: rounded as it was.
            return value.dtype === node.outputs[0].dtype ? value : ops.cast(value, node.outputs[0].dtype);
        },
        "stream": (name) => streams.renamed.get(name),
        scope,
        // The sums of products as the compile option `accumulate` of the model that holds the layer
        // has them, but where the held model's layers chose their own.
        "edit": (op, attrs) => {
            if (Object.hasOwn(op.attrs, "accumulate") && attrs.accumulate === (plan.accumulate ?? op.attrs.accumulate.default)) {
                delete attrs.accumulate;
            }
        }
    });
    for (const { variable, value, scope: inner } of assigns) {
        graph.scope = scope(inner);
        try {
            ops.assign(weights.get(variable), copied.get(value));
        } finally {
            graph.scope = base;
        }
    }
    extras.forEach((extra) => context.addLoss(copied.get(extra)));
    return pass.ends.map((end) => copied.get(end));
}

// The held model's pass for this pass of the model (see the top of this file).
function passFor(layer, plan, graph, context) {
    if (context.training) {
        return layer.training ? plan.passes.training : plan.passes.inference;
    }
    return graph.masterReads ? plan.passes.master ?? plan.passes.inference : plan.passes.inference;
}

// Whether the value `extra` reads a weight that trains in the model that holds the layer.
function readsTrained(extra, weights) {
    return [...neededNodes([extra], [])].some((node) => node.op === "read" && weights.get(node.attrs.variable)?.trainable === true);
}

// The nodes of a set but its inputs, in the graph's order.
const ordered = (nodes) => [...nodes].filter((node) => node.op !== "input").sort((a, b) => a.id - b.id);

/**
 * The random streams that `nodes` draw from, each renamed to the next stream of the layer node
 * (context[RANDOM_STREAM]: "<node>:random<k>", drawn at the model's count of training steps), in
 * the order of their first draw: { renamed: name -> name, step (the model's input of the count,
 * or null where nothing draws) }.
 */
function streamsOf(nodes, context) {
    const renamed = new Map();
    let step = null;
    for (const node of nodes) {
        const name = node.attrs.stream;
        if (typeof name === "string" && !renamed.has(name)) {
            const next = context[RANDOM_STREAM]();
            renamed.set(name, next.stream);
            step = next.step;
        }
    }
    return { renamed, step };
}
