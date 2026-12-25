// Runs part of the build with a setting of the graph: the scope recorded on the nodes it adds
// (model.plan(), diagnostics), or reads that give the masters of narrow variables; collects the
// "assign" nodes that part adds; and emits the optimizer's update with them, its gradients
// unscaled and checked where the optimizer scales its losses (loss-scale.js).

import { emitAverages } from "./average.js";
import { guarded, scalingOf, unscaled, updateScale } from "./loss-scale.js";

// Runs `emit` and returns the "assign" nodes it added to the graph.
export function assignsOf(graph, emit) {
    const start = graph.nodes.length;
    const result = emit();
    return { result, "assigns": graph.nodes.slice(start).filter((node) => node.op === "assign") };
}

// Runs `emit` with `scope` recorded on the nodes it adds (model.plan(), diagnostics), then
// gives the graph its scope back.
export function withScope(graph, scope, emit) {
    const previous = graph.scope;
    graph.scope = scope;
    try {
        return emit();
    } finally {
        graph.scope = previous;
    }
}

/**
 * The optimizer's update of the variables `names` by their `gradients` (in order): clipped, at
 * the learning rate of the graph input that `learningRateInput()` makes, in the scope
 * "optimizer", reading and updating what is kept (the masters of narrow variables). Where the
 * optimizer scales its losses, the gradients are unscaled before they are clipped, the update
 * assigns only where all of them are finite, and the scale changes after it (loss-scale.js).
 * Returns its "assign" nodes. The nodes come in one order wherever the update is built, so that a
 * model built again (a loaded checkpoint) trains bit for bit as it did.
 */
export function optimizerUpdate(graph, ops, optimizer, names, gradients, learningRateInput) {
    const scaling = scalingOf(graph);
    const checked = scaling === null ? { gradients, "finite": null } : withScope(graph, "optimizer", () => unscaled(ops, scaling, gradients));
    const clipped = optimizer.clip(ops, checked.gradients);
    const updates = names.map((name, index) => ({ "variable": graph.getVariable(name), "gradient": clipped[index] }));
    const learningRate = learningRateInput();
    return withMasterReads(graph, () => withScope(graph, "optimizer", () => assignsOf(graph, () => {
        guarded(graph, checked.finite, () => {
            const applied = assignsOf(graph, () => optimizer.apply(graph, ops, updates, learningRate)).assigns;
            // The running averages of the weights it assigned, where it keeps them (average.js).
            emitAverages(graph, ops, optimizer, names, applied);
        });
        if (scaling !== null) {
            updateScale(ops, scaling, checked.finite);
        }
    }).assigns));
}

// Runs `emit` with reads that give the masters of narrow variables, not their rounded values.
export function withMasterReads(graph, emit) {
    graph.masterReads = true;
    try {
        return emit();
    } finally {
        graph.masterReads = false;
    }
}
