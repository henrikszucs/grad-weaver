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
import { accumulate, applyAccumulated, BATCH_WEIGHT, restartSums } from "./accumulate.js";
import { allFinite, guarded, scalingOf } from "./loss-scale.js";
import { assignsOf, optimizerUpdate, withScope } from "./scope.js";

// The graph inputs of the update step: a trained variable's averaged gradient, and the averaged
// value of a variable that the training pass assigns.
export const GRADIENT = "gradient:";
export const ASSIGNED = "assigned:";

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
 * adds the gradients up and `apply` runs the optimizer. With `inParts` (a model in sections whose
 * batches are cut into parts, distribution/sections/microbatches.js), the gradient step adds its
 * gradients, times its part's size (fed as BATCH_WEIGHT), to sums kept beside the weights instead
 * of fetching them, the update runs the optimizer on their mean and sets them to zero, and the step
 * "reset" sets them to zero after a batch that failed: the gradients never leave their sections.
 * Returns { gradients, update, reset, apply, divisors, divisorInputs, losses, trained, assigned,
 * scales, inParts }: the steps (`reset` null but in parts, `divisors` null without weights); the
 * names of the divisors' inputs; how many loss sums come first in the gradient step's fetches; the
 * trained variables and the assigned ones, in the order of the fetches after those ({ variable,
 * input }; in parts, the gradients are not fetched); and the loss scale where the optimizer scales
 * its losses ([{ variable }], loss-scale.js), which the optimizer's update changes and every
 * gradient step reads, as it does the trained variables.
 */
export function splitTraining(graph, ops, { parts, optimizer, losses, divisors, byVariable, learningRateInput, accumulated = null, gradientDType = null, inParts = false }) {
    const trained = [...byVariable.keys()].map((name) => ({ "variable": name, "input": `${GRADIENT}${name}` }));
    const assigned = parts.trainingAssigns.map((node) => ({ "variable": node.attrs.variable, "input": `${ASSIGNED}${node.attrs.variable}` }));
    const names = trained.map(({ variable }) => variable);
    const { sent, residuals, assigns } = smaller(graph, ops, trained.map(({ variable }) => [variable, byVariable.get(variable)]), gradientDType);
    // In parts, added up where their weights are (sections refuse an optimizer that accumulates
    // over batches, so the sums are of one batch's parts).
    const added = inParts ? accumulate(graph, ops, names, sent, graph.inputs.get(BATCH_WEIGHT) ?? ops.input(BATCH_WEIGHT, [], "float64")) : [];
    const gradients = {
        "fetches": [...losses, ...(inParts ? [] : sent), ...parts.trainingAssigns.map((node) => node.inputs[0])],
        "assigns": [...parts.metrics.updates.training, ...assigns, ...added]
    };

    // The update step's inputs, of the gradients' and assigned values' shapes and dtypes.
    const gradientInputs = inParts ? [] : trained.map(({ variable, input }) => {
        const gradient = byVariable.get(variable);
        return ops.input(input, gradient.shape, gradient.dtype);
    });
    const optimizerAssigns = inParts ? applyAccumulated(graph, ops, optimizer, names, learningRateInput).assigns : accumulated ? [] : optimizerUpdate(graph, ops, optimizer, names, gradientInputs, learningRateInput);
    const layerAssigns = assignsOf(graph, () => parts.trainingAssigns.forEach((node, index) => {
        const value = node.inputs[0];
        ops.assign(graph.getVariable(node.attrs.variable), ops.input(assigned[index].input, value.shape, value.dtype));
    })).assigns;
    return {
        gradients,
        "update": { "fetches": [], "assigns": [...layerAssigns, ...optimizerAssigns, ...(accumulated && !inParts ? accumulated.add(names, gradientInputs) : [])] },
        "reset": inParts ? { "fetches": [], "assigns": restartSums(graph, ops, names) } : null,
        "apply": accumulated ? accumulated.apply(names) : null,
        "divisors": divisors.length === 0 ? null : { "fetches": divisors.map(({ divisor }) => divisor), "assigns": [] },
        "divisorInputs": divisors.map(({ input }) => input),
        "losses": losses.length,
        trained,
        assigned,
        "scales": scalingOf(graph) === null ? [] : [{ "variable": scalingOf(graph).scale.name }],
        residuals,
        inParts
    };
}

/**
 * The gradients a replica sends (`gradients`: [variable name, gradient]), in `gradientDType` where
 * given (distribution { gradientDType }): each plus what rounding the ones before it left (a
 * residual, optimizer state of each replica's own) rounded to the dtype, the residual then what
 * this rounding leaves, so that rounding errors do not add up over the steps. Where the optimizer
 * scales its losses (loss-scale.js), the gradients are scaled, float16 can overflow, and the
 * residuals stay as they were unless all that the replica sends is finite: an infinity that skips
 * the step does not stay in them. { sent, residuals: their variables' names, assigns }.
 */
function smaller(graph, ops, gradients, gradientDType) {
    if (gradientDType === null) {
        return { "sent": gradients.map(([, gradient]) => gradient), "residuals": [], "assigns": [] };
    }
    const residuals = [];
    const scaled = scalingOf(graph) !== null;
    const made = withScope(graph, "optimizer", () => assignsOf(graph, () => {
        const parts = gradients.map(([name, gradient]) => {
            const residual = graph.addVariable(`optimizer/${name}/residual`, gradient.shape, { "dtype": gradient.dtype, "trainable": false });
            residuals.push(residual.name);
            const corrected = ops.add(gradient, ops.read(residual));
            const rounded = ops.cast(corrected, gradientDType);
            const left = () => ops.assign(residual, ops.sub(corrected, ops.cast(rounded, gradient.dtype)));
            if (!scaled) {
                left();
            }
            return { rounded, left };
        });
        if (scaled) {
            guarded(graph, allFinite(ops, parts.map(({ rounded }) => rounded)), () => parts.forEach(({ left }) => left()));
        }
        return parts.map(({ rounded }) => rounded);
    }));
    return { "sent": made.result, residuals, "assigns": made.assigns };
}
