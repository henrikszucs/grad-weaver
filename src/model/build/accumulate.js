// Gradient accumulation (the optimizer's `accumulationSteps`): the training step adds each
// gradient, times what its batch weighs, to a sum that the optimizer keeps, and the step "apply"
// runs the optimizer on the mean of those sums once a group of batches is complete, then sets them
// to zero. The sums are optimizer state, so a checkpoint in the middle of a group resumes exactly.

import { inDType } from "../../activations/shared.js";
import { getDType } from "../../core/dtype/index.js";
import { assignsOf, optimizerUpdate, withScope } from "./scope.js";

// The graph input of what a batch weighs, where the host tells it: its number of samples, or on
// several resources the sum of the weights of its samples (see batchWeight()).
export const BATCH_WEIGHT = "optimizer:batchWeight";

// The variable of a gradient's sum, and that of what the batches added to the sums weigh.
const sumOf = (name) => `optimizer/${name}/gradientSum`;
const WEIGHT_SUM = "optimizer/gradientWeight";
// A variable declared under `name`: under the name a phase's optimizer gave it (Graph.variableName).
const declared = (graph, name) => graph.getVariable(graph.variableName === null ? name : graph.variableName(name));

/**
 * What a batch weighs in its group, a float64 scalar of the graph: with one loss whose samples
 * have weights, and which divides by them, the sum of those weights, so that the group's mean is
 * that of one large batch; else the number of samples, fed. `losses` are the model's (emitLosses()).
 * On several resources (`parallel`) the host adds up the shares' weights and feeds it.
 */
export function batchWeight(graph, ops, losses, parallel) {
    const [only] = losses;
    if (losses.length === 1 && only.weight !== null && !parallel) {
        return withScope(graph, `loss:${only.name}`, () => ops.reduceSum(ops.cast(only.weight, "float64")));
    }
    return graph.inputs.get(BATCH_WEIGHT) ?? ops.input(BATCH_WEIGHT, [], "float64");
}

/**
 * The "assign" nodes that add the variables' `gradients` (in the order of `names`) times `weight`
 * to their sums, kept in the gradient's dtype, float32 at least, and `weight` to the sum of weights.
 */
export function accumulate(graph, ops, names, gradients, weight) {
    return withScope(graph, "optimizer", () => assignsOf(graph, () => {
        names.forEach((name, index) => {
            const gradient = gradients[index];
            const dtype = getDType(gradient.dtype).bits < 32 ? "float32" : gradient.dtype;
            const sum = graph.addVariable(sumOf(name), gradient.shape, { dtype, "trainable": false });
            ops.assign(sum, ops.add(ops.read(sum), ops.mul(inDType(ops, gradient, dtype), inDType(ops, weight, dtype))));
        });
        const total = graph.addVariable(WEIGHT_SUM, [], { "dtype": "float64", "trainable": false });
        ops.assign(total, ops.add(ops.read(total), weight));
    }).assigns);
}

/** The "assign" nodes that set the sums of the variables `names`, and of the weights, to zero. */
export function restartSums(graph, ops, names) {
    const variables = [...names.map((name) => declared(graph, sumOf(name))), declared(graph, WEIGHT_SUM)];
    return withScope(graph, "optimizer", () => assignsOf(graph, () => {
        variables.forEach((variable) => ops.assign(variable, ops.broadcastTo(ops.constant(0, [], variable.dtype), variable.shape)));
    }).assigns);
}

/**
 * The step "apply": the optimizer's update of the variables `names` by the mean of their sums
 * (each sum over the sum of weights; the sum itself where that is 0, as all of a group's weights
 * can be), and the sums set to zero. { fetches, assigns }.
 */
export function applyAccumulated(graph, ops, optimizer, names, learningRateInput) {
    const sums = names.map((name) => declared(graph, sumOf(name)));
    const total = declared(graph, WEIGHT_SUM);
    const means = withScope(graph, "optimizer", () => {
        const weight = ops.read(total);
        const divisor = ops.select(ops.greater(weight, 0), weight, 1);
        return sums.map((sum) => ops.div(ops.read(sum), inDType(ops, divisor, sum.dtype)));
    });
    const update = optimizerUpdate(graph, ops, optimizer, names, means, learningRateInput);
    return { "fetches": [], "assigns": [...update, ...restartSums(graph, ops, names)] };
}
