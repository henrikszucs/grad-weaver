// The work that a step on a device with memory of its own (a GPU) hands to its fallback resource
// (compile.fallback; "When a backend lacks a kernel" in docs/plans/2026-11-27-core-architecture.md):
// the units whose op the device's backend has no kernel for (Sides.onFallback()). With a fallback
// of "js" they run on the host with the other host work; with another resource ("wasm", or another
// GPU) each runs as a step of its own compiled for that resource: a graph of its op alone, fed the
// unit's inputs from the host, its result read back there. So values move between the two
// resources through the host, as they move between a GPU and the host.

import { Graph } from "../../graph/graph.js";
import { Tensor, VALUES } from "../../tensor/index.js";
import { CompileError } from "../../../errors.js";
import { describe } from "./units.js";

// A graph of a unit's op alone, on graph inputs of the shapes `shapeOf(index)` gives (the
// program's, with the batch dimension, or a plan's): { graph, fetch, names }, the names of the
// inputs in the order of the unit's.
function unitGraph(unit, values, shapeOf) {
    const graph = new Graph();
    const names = unit.inputs.map((_, position) => `input${position}`);
    const inputs = unit.inputs.map((index, position) => graph.addNode("input", [], { "name": names[position], "shape": shapeOf(index), "dtype": values[index].dtype })[0]);
    const [fetch] = graph.addNode(unit.op, inputs, unit.attrs);
    return { graph, fetch, names };
}

/**
 * The problems of a program's units on the fallback resource (`sides.fallback`), which each is
 * compiled there to find, with the program's shapes, before a batch size is known: the
 * diagnostics of the CompileErrors, or none. The steps are let go at once.
 */
export function fallbackProblems(program, sides) {
    const problems = [];
    for (const unit of program.instructions) {
        if (sides.onFallback(unit, program.values)) {
            const { graph, fetch } = unitGraph(unit, program.values, (index) => program.values[index].shape);
            try {
                sides.fallback.compile(graph, { "fetches": [fetch] }).dispose();
            } catch (error) {
                if (!(error instanceof CompileError)) {
                    throw error;
                }
                problems.push(...error.diagnostics);
            }
        }
    }
    return problems;
}

/**
 * The step of a unit on the fallback resource, in a plan of concrete shapes (`shapeOf`): the unit
 * compiled there, which goes into `owned` (the plan disposes it). `records` are the host's values.
 * Returns { step, line }: `step()` resolves once the result, read back, is in its record; `line` is
 * the unit's line in plan(), its kernels named as "<resource>: <kernel>".
 */
export function fallbackStep(unit, values, shapeOf, records, { fallback, owned, layer }) {
    const { graph, fetch, names } = unitGraph(unit, values, shapeOf);
    const executable = fallback.compile(graph, { "fetches": [fetch] });
    owned.push(executable);
    const nodes = executable.plan().nodes.filter((node) => node.kernel !== "(from shapes)");
    const [node] = nodes;
    const kernels = nodes.map((each) => each.kernel).join(", ");
    const dtype = values[unit.output].dtype;
    const line = describe(unit, layer, `${fallback.resource}: ${kernels}`, dtype, nodes.length === 1 ? node.computeDType : dtype, nodes.length === 1 ? node.accumulateDType : dtype);
    const step = async () => {
        const feeds = Object.fromEntries(unit.inputs.map((index, position) => [names[position], new Tensor(records[index].data, records[index].shape, { "dtype": values[index].dtype })]));
        try {
            const [result] = await executable.run({ feeds });
            try {
                records[unit.output].data.set(result[VALUES]);
            } finally {
                result.dispose();
            }
        } finally {
            Object.values(feeds).forEach((tensor) => tensor.dispose());
        }
    };
    return { step, line };
}
