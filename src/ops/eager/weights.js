// ops.weights(model) of a Computation's call() (docs/plans/done/2026-12-30-training-loops-over-models.md):
// the weights that a model's optimizer trains, by the names that getWeights() gives them, as values
// of the call; a weight kept with a float32 master gives its master, as the optimizer reads it. A
// weight's value stands for the weight: ops.gradients() (gradients.js) takes the gradient through
// every read of it in the call, the training passes' each a read of its own (predict.js), added up
// in the order of the reads, as a model's training step adds them (model/build/phases.js
// variableGradients()).

import { cachedRead, placeOf, prefixOf } from "./record.js";

/** ops.weights() of a call: `sides`, the Computation's models; `record`, the call's (record.js). */
export function weightsOf(graph, sides, record, model) {
    const place = placeOf(sides, model, "ops.weights()");
    const side = sides[place];
    const prefix = prefixOf(record, side, place);
    const entries = side.trainedWeights().map(({ name, variable }) => {
        const value = cachedRead(graph, record, prefix, variable);
        record.weights.set(value, `${prefix}${name}`);
        return [name, value];
    });
    return Object.fromEntries(entries);
}

/**
 * What the gradient of `target` with respect to `source` is taken with respect to: the value
 * itself, or for a weight's value (weightsOf()) every read of that weight in the call before the
 * target, in their order, whose gradients add up to the weight's.
 */
export function sourcesOf(graph, record, target, source) {
    const name = record?.weights.get(source);
    if (name === undefined) {
        return [source];
    }
    return graph.nodes.filter((node) => node.op === "read" && node.attrs.variable === name && node.id < target.node.id).map((node) => node.outputs[0]);
}
