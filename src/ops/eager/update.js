// ops.update(model, gradients) of a Computation's call() (docs/plans/done/2026-12-30-training-loops-over-models.md):
// the model's own optimizer applied to the weights whose gradients are given, emitted into the
// call's graph as fit() emits it (model/computation-training.js): its rule, its schedule's learning
// rate (an input of the step, fed at each run, computation.js), clipping, weight decay, averages and
// master weights, its state the model's, read and written in the model's store. Its writes land
// when the run ends; a run that updates a model counts as one of its training steps.

import { getDType } from "../../core/dtype/index.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { formatShape, sameShape } from "../../core/graph/shape.js";
import { declare, feedInput, placeOf, prefixOf } from "./record.js";
import { describeArgument } from "./signature.js";

/** ops.update() of a call: `sides`, the Computation's models; `record`, the call's (record.js). */
export function updateOf(graph, ops, sides, record, model, gradients) {
    const place = placeOf(sides, model, "ops.update()");
    const side = sides[place];
    const refusal = side.refusesUpdate();
    if (refusal !== null) {
        throw new TypeError(`ops.update(): ${refusal}`);
    }
    if (record.updates.has(place)) {
        throw new TypeError("ops.update() updates a model once in a call: add the gradients up before, ops.add().");
    }
    if (gradients === null || typeof gradients !== "object" || Array.isArray(gradients) || gradients instanceof SymbolicTensor) {
        throw new TypeError(`ops.update() takes the gradients as a record, a weight's name -> its gradient, as ops.gradients(loss, ops.weights(model)) gives them, but got ${Array.isArray(gradients) ? "an array" : describeArgument(gradients)}.`);
    }
    const trained = side.trainedWeights();
    const known = new Set(trained.map(({ name }) => name));
    for (const [name, gradient] of Object.entries(gradients)) {
        if (!known.has(name)) {
            throw new TypeError(`ops.update(): "${name}" is not a weight that this model's optimizer trains. Its trained weights: ${[...known].map((each) => `"${each}"`).join(", ")}.`);
        }
        requireGradient(graph, name, gradient, trained.find((each) => each.name === name).variable);
    }
    // In the order in which fit() updates them, of their first reads, which its clipping adds their
    // norms up in.
    const chosen = trained.filter(({ name }) => Object.hasOwn(gradients, name)).sort((a, b) => a.first - b.first);
    const prefix = prefixOf(record, side, place);
    const names = chosen.map(({ variable }) => declare(graph, record, prefix, variable));
    const learningRate = feedInput(graph, record, side, place, "rate");
    const { assigns, declared } = side.update(graph, ops, place, names, chosen.map(({ name }) => gradients[name]), learningRate);
    declared.forEach((name) => record.variables.add(name));
    record.assigns.push(...assigns);
    record.updates.set(place, side);
}

// Throws where a weight's gradient is not a value of the call of a float dtype and the weight's shape.
function requireGradient(graph, name, gradient, variable) {
    if (!(gradient instanceof SymbolicTensor) || gradient.graph !== graph) {
        throw new TypeError(`ops.update(): the gradient of "${name}" is ${gradient instanceof SymbolicTensor ? "a value of another graph" : describeArgument(gradient)}, but it must be a value of this call.`);
    }
    if (getDType(gradient.dtype).kind !== "float") {
        throw new TypeError(`ops.update(): the gradient of "${name}" has dtype "${gradient.dtype}", but a gradient is of a float dtype.`);
    }
    if (!sameShape(gradient.shape, variable.shape)) {
        throw new RangeError(`ops.update(): the gradient of "${name}" has shape ${formatShape(gradient.shape)}, but the weight ${formatShape(variable.shape)}.`);
    }
}
