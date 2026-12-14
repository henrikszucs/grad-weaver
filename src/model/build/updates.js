// The state that layers update in the training pass (ops.assign(): BatchNormalization's running
// averages) where a layer is on several paths (share()): each path's call emits an update of the
// same variable, and a variable is assigned once in a step. chainedAssigns() makes them one
// assignment per variable, as a module called several times in a step updates its state: the
// paths' updates one after the other, in the order the paths were connected, each starting from
// the result of the one before.

import { neededNodes } from "../../core/runtime/step.js";
import { layerState } from "../../layers/layer.js";
import { withScope } from "./scope.js";

// The call (a layer node's, of emitPass()) that emitted `node`.
const callOf = (calls, node) => calls.find((call) => node.id >= call.start && node.id < call.end) ?? null;

// The nodes of `call` that `assign` depends on, itself included, in the graph's order.
function nodesWithin(call, assign) {
    const found = new Set();
    const pending = [assign];
    while (pending.length > 0) {
        const node = pending.pop();
        if (node.id >= call.start && !found.has(node)) {
            found.add(node);
            pending.push(...node.inputs.map((input) => input.node));
        }
    }
    return [...found].sort((a, b) => a.id - b.id);
}

/**
 * The value that `assign` (emitted by `call`) would assign if its variable held `previous` where
 * the call read it: the call's nodes between its reads of the variable and the assignment, emitted
 * again on `previous`, under their scopes. The assigned value itself where it reads nothing of
 * the variable (a state that keeps the last batch's value).
 */
function updateFrom(graph, call, assign, previous) {
    const replaced = new Map();
    for (const node of nodesWithin(call, assign)) {
        if (node.op === "read" && node.attrs.variable === assign.attrs.variable) {
            replaced.set(node.outputs[0], previous);
        } else if (node !== assign && node.inputs.some((input) => replaced.has(input))) {
            const inputs = node.inputs.map((input) => replaced.get(input) ?? input);
            const outputs = withScope(graph, node.scope, () => graph.addNode(node.op, inputs, node.attrs, node.version));
            node.outputs.forEach((output, index) => replaced.set(output, outputs[index]));
        }
    }
    return replaced.get(assign.inputs[0]) ?? assign.inputs[0];
}

/**
 * Says which paths a variable's updates are made of in a model with phases (`phased`: { losses,
 * phases } of phaseParts()): (variable name, call) => whether the objectives of the phase that
 * trains the variable run through the call's layer node. The step of that phase alone assigns
 * the variable (emitPhases()), and it updates the state by the paths its forward pass runs
 * through. A variable of no phase is assigned by no step.
 */
function throughPhases(phased) {
    const needed = new Map();
    return (variable, call) => {
        const phase = phased.phases.find((each) => each.variables.includes(variable));
        if (!phase) {
            return true;
        }
        if (!needed.has(phase)) {
            needed.set(phase, neededNodes(phase.losses.map((position) => phased.losses[position].training), []));
        }
        return call.outputs.some((output) => needed.get(phase).has(output.node));
    };
}

/**
 * The assignments of a training pass (`assigns`, its "assign" nodes in order; `calls`, the layer
 * nodes that emitted them: [{ layer, start, end, outputs }], see emitPass()) as one per variable.
 * A variable that one layer node assigns keeps its node. One that several nodes of a shared layer
 * assign gets a new node, of the last path's scope: the paths' updates chained in the order the
 * paths were connected. With phases (`phased`), of the paths throughPhases() says; a variable
 * left without a path is not assigned.
 */
export function chainedAssigns(graph, assigns, calls, phased = null) {
    const through = phased === null ? () => true : throughPhases(phased);
    const byVariable = new Map();
    for (const assign of assigns) {
        const name = assign.attrs.variable;
        byVariable.set(name, [...(byVariable.get(name) ?? []), { assign, "call": callOf(calls, assign) }]);
    }
    const chained = new Map();
    for (const [name, updates] of byVariable) {
        // Only the updates of different layer nodes are a sequence; a node that assigns a variable
        // twice stays the error it was (assignNodes() in core/runtime/step.js).
        if (updates.length === 1 || updates.some(({ call }) => call === null) || new Set(updates.map(({ call }) => call)).size !== updates.length) {
            continue;
        }
        const connected = ({ call }) => layerState(call.layer).connected;
        const paths = updates.filter(({ call }) => through(name, call)).sort((a, b) => connected(a) - connected(b));
        if (paths.length === 0) {
            chained.set(name, null);
            continue;
        }
        let value = paths[0].assign.inputs[0];
        for (const { assign, call } of paths.slice(1)) {
            value = updateFrom(graph, call, assign, value);
        }
        const last = paths[paths.length - 1].assign;
        chained.set(name, value === last.inputs[0] ? last : withScope(graph, last.scope, () => {
            graph.addNode("assign", [value], { "variable": name });
            return graph.nodes[graph.nodes.length - 1];
        }));
    }
    // Each variable's assignment where its first update stood.
    const placed = new Set();
    return assigns.flatMap((assign) => {
        const name = assign.attrs.variable;
        if (!chained.has(name)) {
            return [assign];
        }
        if (placed.has(name) || chained.get(name) === null) {
            return [];
        }
        placed.add(name);
        return [chained.get(name)];
    });
}
