// The variables that a graph assigns, by any of its nodes: what a device needs to know of a
// variable before it holds it packed (backend/gpu/packed.js), since a variable that a step
// assigns on the device is held plain from then on, whatever the plans of other steps expect.

// graph -> { count (its nodes when they were looked through), names }.
const known = new WeakMap();

/** The names of the variables that a node of `graph` assigns. */
export function assignedVariables(graph) {
    const cached = known.get(graph);
    if (cached?.count === graph.nodes.length) {
        return cached.names;
    }
    const names = new Set(graph.nodes.filter((node) => node.op === "assign").map((node) => node.attrs.variable));
    known.set(graph, { "count": graph.nodes.length, names });
    return names;
}
