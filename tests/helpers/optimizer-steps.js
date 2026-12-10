// Optimizer updates outside a model, for the optimizer tests: the graph of the update an optimizer
// emits for given variables (and its hash), and that update run step after step on given
// gradients and learning rates, in the interpreter and compiled for the CPU backend, which agree
// bit for bit.

import { createBuilder } from "../../src/core/graph/builder.js";
import { Graph } from "../../src/core/graph/graph.js";
import { hashGraph } from "../../src/core/graph/serialize.js";
import { Executable } from "../../src/core/runtime/executable/index.js";
import { run } from "../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../src/core/runtime/variables/index.js";
import { getDType } from "../../src/core/dtype/index.js";
import { Tensor } from "../../src/core/tensor/index.js";
import { optimizerUpdate } from "../../src/model/build/scope.js";
import { assertSameValues, CPU } from "./helpers.js";

// The variables the hashes of updates were pinned with: two of float32 and one of float64.
export const PINNED_VARIABLES = [
    { "name": "dense/kernel", "shape": [3, 2] },
    { "name": "dense/bias", "shape": [2] },
    { "name": "wide", "shape": [2], "dtype": "float64" }
];

/**
 * The graph of one update of `variables` ([{ name, shape, dtype, masterDType }]) by `optimizer`,
 * as a model emits it (clipping first), with an input for each gradient ("gradient/<name>", of
 * the variable's masterDType) and one for the learning rate ("learningRate", float64).
 */
export function updateGraph(optimizer, variables) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const declared = variables.map(({ name, shape, dtype = "float32", masterDType = null }) => graph.addVariable(name, shape, { dtype, masterDType }));
    const gradients = declared.map((variable) => ops.input(`gradient/${variable.name}`, variable.shape, variable.masterDType));
    const learningRate = ops.input("learningRate", [], "float64");
    optimizerUpdate(graph, ops, optimizer, declared.map((variable) => variable.name), gradients, () => learningRate);
    return graph;
}

// The hash of the update's graph (serializeGraph()), which changes with any of its nodes.
export const updateHash = (optimizer, variables = PINNED_VARIABLES) => hashGraph(updateGraph(optimizer, variables));

let device = null;

/**
 * Runs the update of `variables` (as updateGraph() takes them, each with its starting `values`)
 * once for each of `steps` ([{ gradients: one array of values per variable, learningRate }]),
 * in the interpreter and compiled for the CPU backend, and checks that the two keep the same
 * values. Returns the values of the variables (their masters) and of the optimizer's state after
 * each step: [step] -> Map(variable name -> number[]).
 */
export async function updatesOf(optimizer, variables, steps) {
    device ??= await CPU.module.createDevice({ "resource": "optimizer-steps" });
    const graph = updateGraph(optimizer, variables);
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    for (const { name, values } of variables) {
        const { array } = getDType(graph.getVariable(name).masterDType);
        reference.set(name, array.from(values));
        compiled.set(name, array.from(values));
    }
    const assigns = graph.nodes.filter((node) => node.op === "assign");
    const executable = new Executable(graph, { assigns }, { "backend": CPU.name, device });
    const after = [];
    try {
        for (const [index, { gradients, learningRate }] of steps.entries()) {
            const feeds = { "learningRate": new Tensor([learningRate], [], { "dtype": "float64" }) };
            variables.forEach(({ name, shape }, position) => {
                feeds[`gradient/${name}`] = new Tensor(gradients[position], shape, { "dtype": graph.getVariable(name).masterDType });
            });
            run(graph, { feeds, "variables": reference });
            await executable.run({ feeds, "variables": compiled });
            Object.values(feeds).forEach((tensor) => tensor.dispose());
            const values = new Map();
            for (const name of graph.variables.keys()) {
                const expected = reference.get(name).data;
                assertSameValues(compiled.get(name).data, expected, `${name}, compiled, after step ${index}`);
                values.set(name, Array.from(expected));
            }
            after.push(values);
        }
    } finally {
        executable.dispose();
    }
    return after;
}
