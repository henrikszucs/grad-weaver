// The training step of a model on several resources (data parallelism, model/parallel.js), split
// in two (see "Multiple resources" in docs/plans/2026-11-27-core-architecture.md):
// - the gradient step, which every resource runs on its share of a batch: the training pass, the
//   losses (as sums), and the gradient of every trained variable; what the layers assign in the
//   training pass (BatchNormalization's averages) is fetched rather than assigned; the metrics
//   count the share in the resource's own accumulators;
// - the update step, which only the primary resource runs: the optimizer, given the gradients
//   (averaged over the shares by the runner) as graph inputs, and the layers' assignments of
//   the averaged values;
// - where losses have weights, the divisors step, which the primary runs first, on the targets of
//   the whole batch: what the shares' mean losses are divided by.
// The primary then gives the others the variables that changed, so that every resource holds
// the same weights although their arithmetic differs.

import { neededNodes } from "../../core/runtime/step.js";
import { assignsOf, optimizerUpdate, withScope } from "./scope.js";

// The graph inputs of the update step: a trained variable's averaged gradient, and the averaged
// value of a variable that the training pass assigns.
const GRADIENT = "gradient:";
const ASSIGNED = "assigned:";

/**
 * The names of the variables that the steps ({ fetches, assigns }) read, but the metrics'
 * accumulators (`metricNames`), which each resource keeps for its own share: what every resource
 * holds, and the primary gives the others.
 */
export function replicatedVariables(steps, metricNames) {
    const metrics = new Set(metricNames);
    const needed = neededNodes(steps.flatMap((step) => step.fetches), steps.flatMap((step) => step.assigns));
    const read = new Set([...needed].filter((node) => node.op === "read").map((node) => node.attrs.variable));
    return [...read].filter((name) => !metrics.has(name));
}

/**
 * The split training step. `losses` are the loss sums a step fetches, `byVariable` each trained
 * variable's gradient (summed over its reads), `divisors` the weighted losses' ({ divisor, input }:
 * the value, and the graph input the gradient step takes it from), and `learningRateInput()` makes
 * the learning rate's input; with `accumulated` ({ add, apply }, see finishModel()) the update step
 * adds the gradients up and `apply` runs the optimizer. Returns { gradients, update, apply, divisors, divisorInputs, losses, trained,
 * assigned }: the steps (`divisors` null without weights); the names of the divisors' inputs; how
 * many loss sums come first in the gradient step's fetches; and the trained variables and the
 * assigned ones, in the order of the fetches after those ({ variable, input }).
 */
export function splitTraining(graph, ops, { parts, optimizer, losses, divisors, byVariable, learningRateInput, accumulated = null, gradientDType = null }) {
    const trained = [...byVariable.keys()].map((name) => ({ "variable": name, "input": `${GRADIENT}${name}` }));
    const assigned = parts.trainingAssigns.map((node) => ({ "variable": node.attrs.variable, "input": `${ASSIGNED}${node.attrs.variable}` }));
    const { sent, residuals, assigns } = smaller(graph, ops, trained.map(({ variable }) => [variable, byVariable.get(variable)]), gradientDType);
    const gradients = {
        "fetches": [...losses, ...sent, ...parts.trainingAssigns.map((node) => node.inputs[0])],
        "assigns": [...parts.metrics.updates.training, ...assigns]
    };

    // The update step's inputs, of the gradients' and assigned values' shapes and dtypes.
    const gradientInputs = trained.map(({ variable, input }) => {
        const gradient = byVariable.get(variable);
        return ops.input(input, gradient.shape, gradient.dtype);
    });
    const names = trained.map(({ variable }) => variable);
    const optimizerAssigns = accumulated ? [] : optimizerUpdate(graph, ops, optimizer, names, gradientInputs, learningRateInput);
    const layerAssigns = assignsOf(graph, () => parts.trainingAssigns.forEach((node, index) => {
        const value = node.inputs[0];
        ops.assign(graph.getVariable(node.attrs.variable), ops.input(assigned[index].input, value.shape, value.dtype));
    })).assigns;
    return {
        gradients,
        "update": { "fetches": [], "assigns": [...layerAssigns, ...optimizerAssigns, ...(accumulated ? accumulated.add(names, gradientInputs) : [])] },
        "apply": accumulated ? accumulated.apply(names) : null,
        "divisors": divisors.length === 0 ? null : { "fetches": divisors.map(({ divisor }) => divisor), "assigns": [] },
        "divisorInputs": divisors.map(({ input }) => input),
        "losses": losses.length,
        trained,
        assigned,
        residuals
    };
}

/**
 * The gradients a replica sends (`gradients`: [variable name, gradient]), in `gradientDType` where
 * given (distribution { gradientDType }): each plus what rounding the ones before it left (a
 * residual, optimizer state of each replica's own) rounded to the dtype, the residual then what
 * this rounding leaves, so that rounding errors do not add up over the steps. { sent, residuals:
 * their variables' names, assigns }.
 */
function smaller(graph, ops, gradients, gradientDType) {
    if (gradientDType === null) {
        return { "sent": gradients.map(([, gradient]) => gradient), "residuals": [], "assigns": [] };
    }
    const residuals = [];
    const made = withScope(graph, "optimizer", () => assignsOf(graph, () => gradients.map(([name, gradient]) => {
        const residual = graph.addVariable(`optimizer/${name}/residual`, gradient.shape, { "dtype": gradient.dtype, "trainable": false });
        residuals.push(residual.name);
        const corrected = ops.add(gradient, ops.read(residual));
        const rounded = ops.cast(corrected, gradientDType);
        ops.assign(residual, ops.sub(corrected, ops.cast(rounded, gradient.dtype)));
        return rounded;
    })));
    return { "sent": made.result, residuals, "assigns": made.assigns };
}
