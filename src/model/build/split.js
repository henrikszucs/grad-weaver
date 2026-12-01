// The training step of a model on several resources (data parallelism, model/parallel.js), split
// in two (see "Multiple resources" in docs/plans/2026-11-27-core-architecture.md):
// - the gradient step, which every resource runs on its share of a batch: the training pass, the
//   losses (as sums), and the gradient of every trained variable; what the layers assign in the
//   training pass (BatchNormalization's averages) is fetched rather than assigned; the metrics
//   count the share in the resource's own accumulators;
// - the update step, which only the primary resource runs: the optimizer, given the gradients
//   (averaged over the shares by the runner) as graph inputs, and the layers' assignments of
//   the averaged values.
// The primary then gives the others the variables that changed, so that every resource holds
// the same weights although their arithmetic differs.

import { withMasterReads, withScope, assignsOf } from "./scope.js";

// The graph inputs of the update step: a trained variable's averaged gradient, and the averaged
// value of a variable that the training pass assigns.
export const GRADIENT = "gradient:";
export const ASSIGNED = "assigned:";

// The names of the variables that the nodes of `values` depend on read.
function variablesRead(values) {
    const seen = new Set();
    const names = new Set();
    const stack = [...values];
    while (stack.length > 0) {
        const { node } = stack.pop();
        if (seen.has(node)) {
            continue;
        }
        seen.add(node);
        if (node.op === "read") {
            names.add(node.attrs.variable);
        }
        stack.push(...node.inputs);
    }
    return names;
}

/**
 * The names of the variables that the steps ({ fetches, assigns }) read, but the metrics'
 * accumulators (`metricNames`), which each resource keeps for its own share: what every resource
 * holds, and the primary gives the others.
 */
export function replicatedVariables(steps, metricNames) {
    const metrics = new Set(metricNames);
    const read = variablesRead(steps.flatMap((step) => [...step.fetches, ...step.assigns.map((node) => node.inputs[0])]));
    return [...read].filter((name) => !metrics.has(name));
}

/**
 * The split training step. `losses` are the loss sums a step fetches, `byVariable` each trained
 * variable's gradient (summed over its reads), `learningRateInput()` makes the learning rate's input. Returns { gradients, update, losses, trained,
 * assigned }: the two steps; how many losses come first in the gradient step's fetches; and the
 * trained variables and the assigned ones, in the order of the fetches after the losses
 * ({ variable, input }). finishModel() adds `replicated` (replicatedVariables()).
 */
export function splitTraining(graph, ops, { parts, optimizer, losses, byVariable, learningRateInput }) {
    const trained = [...byVariable.keys()].map((name) => ({ "variable": name, "input": `${GRADIENT}${name}` }));
    const assigned = parts.trainingAssigns.map((node) => ({ "variable": node.attrs.variable, "input": `${ASSIGNED}${node.attrs.variable}` }));
    const gradients = {
        "fetches": [...losses, ...trained.map(({ variable }) => byVariable.get(variable)), ...parts.trainingAssigns.map((node) => node.inputs[0])],
        "assigns": parts.metrics.updates.training
    };

    // The update step's inputs, of the gradients' and assigned values' shapes and dtypes.
    const gradientInputs = trained.map(({ variable, input }) => {
        const gradient = byVariable.get(variable);
        return ops.input(input, gradient.shape, gradient.dtype);
    });
    const clipped = optimizer.clip(ops, gradientInputs);
    const updates = trained.map(({ variable }, index) => ({ "variable": graph.getVariable(variable), "gradient": clipped[index] }));
    const learningRate = learningRateInput();
    const optimizerAssigns = withMasterReads(graph, () => withScope(graph, "optimizer", () => assignsOf(graph, () => optimizer.apply(graph, ops, updates, learningRate)).assigns));
    const layerAssigns = assignsOf(graph, () => parts.trainingAssigns.forEach((node, index) => {
        const value = node.inputs[0];
        ops.assign(graph.getVariable(node.attrs.variable), ops.input(assigned[index].input, value.shape, value.dtype));
    })).assigns;
    return {
        gradients,
        "update": { "fetches": [], "assigns": [...layerAssigns, ...optimizerAssigns] },
        "losses": losses.length,
        trained,
        assigned
    };
}
