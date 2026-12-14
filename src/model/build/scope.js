// Runs part of the build with a setting of the graph: the scope recorded on the nodes it adds
// (model.plan(), diagnostics), or reads that give the masters of narrow variables; collects the
// "assign" nodes that part adds; and emits the optimizer's update with them.

import { emitAverages } from "./average.js";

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
 * "optimizer", reading and updating what is kept (the masters of narrow variables). Returns its
 * "assign" nodes. The nodes come in one order wherever the update is built, so that a model
 * built again (a loaded checkpoint) trains bit for bit as it did.
 */
export function optimizerUpdate(graph, ops, optimizer, names, gradients, learningRateInput) {
    const clipped = optimizer.clip(ops, gradients);
    const updates = names.map((name, index) => ({ "variable": graph.getVariable(name), "gradient": clipped[index] }));
    const learningRate = learningRateInput();
    return withMasterReads(graph, () => withScope(graph, "optimizer", () => assignsOf(graph, () => {
        const applied = assignsOf(graph, () => optimizer.apply(graph, ops, updates, learningRate)).assigns;
        // The running averages of the weights it assigned, where it keeps them (average.js).
        emitAverages(graph, ops, optimizer, names, applied);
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
