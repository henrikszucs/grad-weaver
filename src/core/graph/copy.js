// Nodes of one graph added again to another: a model's pass copied into the call's graph of a
// Computation (ops/eager/predict.js, loss.js), or into the graph of a model that holds it
// (layers/nested/). Each node is added through the registry (graph.addNode()), with its op's
// version and its layer's scope; its reads of variables are what the caller gives for them.

import { getOp } from "../../ops/registry.js";
import { resolveShape } from "./shape.js";

/**
 * Adds `nodes` of a model's graph (in its order) to `graph`: each of the model's values mapped to
 * the graph's in `copied`, which holds the values given for the pass's inputs and gains those
 * added; a node whose values it holds already is not added again.
 * - batch:  the batch size that the shapes of the nodes' attributes are made concrete at, or null
 *           to keep the batch dimension a symbol
 * - read(node): the graph's value for a "read" node of the model's
 * - stream(name): where given, the name of a random stream drawn from, for its name in the model
 * - scope(scope): where given, the scope a node is added in, for its scope in the model
 * - edit(op, attrs): where given, changes the attributes of a node before it is added
 */
export function copyNodes(graph, nodes, copied, batch, { read, stream = null, scope = null, edit = null }) {
    const before = graph.scope;
    try {
        for (const node of nodes) {
            if (node.outputs.length > 0 && node.outputs.every((value) => copied.has(value))) {
                continue;
            }
            graph.scope = scope === null ? node.scope : scope(node.scope);
            const outputs = node.op === "read" ? [read(node)] : copyNode(graph, node, node.inputs.map((value) => copied.get(value)), { batch, stream, edit });
            node.outputs.forEach((value, index) => copied.set(value, outputs[index]));
        }
    } finally {
        graph.scope = before;
    }
}

// A node of a model's pass added to `graph`, on `inputs`.
function copyNode(graph, node, inputs, { batch, stream, edit }) {
    const op = getOp(node.op, node.version);
    const attrs = { ...node.attrs };
    if (batch !== null) {
        for (const [name, spec] of Object.entries(op.attrs)) {
            if (spec.type === "shape" && Array.isArray(attrs[name])) {
                attrs[name] = resolveShape(attrs[name], batch);
            }
        }
    }
    if (stream !== null && typeof attrs.stream === "string") {
        attrs.stream = stream(attrs.stream);
    }
    edit?.(op, attrs);
    const add = () => graph.addNode(node.op, inputs, attrs, node.version);
    return node.recomputed ? graph.recompute(add) : add();
}
