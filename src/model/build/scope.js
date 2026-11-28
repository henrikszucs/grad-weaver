// Runs part of the build with a setting of the graph: the scope recorded on the nodes it adds
// (model.plan(), diagnostics), or reads that give the masters of narrow variables; and
// collects the "assign" nodes that part adds.

// Runs `emit` and returns the "assign" nodes it added to the graph.
export function assignsOf(graph, emit) {
    const start = graph.nodes.length;
    const result = emit();
    return { result, "assigns": graph.nodes.slice(start).filter((node) => node.op === "assign") };
}

// Runs `emit` with `scope` recorded on the nodes it adds (model.plan(), diagnostics).
export function withScope(graph, scope, emit) {
    graph.scope = scope;
    try {
        return emit();
    } finally {
        graph.scope = null;
    }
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
