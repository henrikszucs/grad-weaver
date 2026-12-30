// The model ops of a Computation's call() (docs/plans/done/2026-12-30-models-in-computations.md,
// docs/plans/done/2026-12-30-training-loops-over-models.md): ops.predict(), ops.weights(), ops.loss() and
// ops.update() of the Computation's models; and the end of a call, where the training passes'
// assigns are emitted, one per variable, the last pass's values.

import { lossOf } from "./loss.js";
import { predictOf } from "./predict.js";
import { updateOf } from "./update.js";
import { weightsOf } from "./weights.js";

/**
 * The op builder of a Computation's call(): `ops` (of `graph`), with the model ops of the models
 * of `sides` (models.js), which make what `record` (record.js) holds.
 */
export function withModels(graph, ops, sides, record) {
    return Object.freeze({
        ...ops,
        "predict": (model, inputs, options) => predictOf(graph, sides, record, model, inputs, options),
        "weights": (model) => weightsOf(graph, sides, record, model),
        "loss": (model, outputs, targets, options) => lossOf(graph, ops, sides, record, model, outputs, targets, options),
        "update": (model, gradients) => updateOf(graph, ops, sides, record, model, gradients)
    });
}

/**
 * Ends a call: emits what its training passes assign (batch normalization's statistics), each
 * variable once, after ops.update()'s assigns, into `record.assigns`. Throws where an update and a
 * training pass would both assign a variable.
 */
export function finishCall(graph, record) {
    const updated = new Set(record.assigns.map((node) => node.attrs.variable));
    for (const [name, value] of record.pending) {
        if (updated.has(name)) {
            throw new TypeError(`A Computation's call() both updates "${name.slice(name.indexOf("/") + 1)}" with ops.update() and assigns it in a training pass: a variable is assigned once in a run.`);
        }
        graph.addNode("assign", [value], { "variable": name });
        record.assigns.push(graph.nodes.at(-1));
    }
}
