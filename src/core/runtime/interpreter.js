// Runs a graph node by node, with the reference kernels, on the host and with no backend.
// This is the simplest possible executor: no kernel selection, no memory plan. Models run
// compiled steps (runtime/executable/), on every backend; this stays as the reference, which
// they must agree with (bit for bit on the CPU). A composite op runs
// as its decomposition, which is what it computes (see ops/definitions/composite/). What it
// shares with the compiler and the executable about a step is in step.js.

import { getReferenceKernel, hasReferenceKernel } from "../../ops/reference/index.js";
import { getOp, requireCurrentVersion } from "../../ops/registry.js";
import { getDType, sameDType } from "../dtype/index.js";
import { createBuilder } from "../graph/builder.js";
import { Graph, SymbolicTensor } from "../graph/graph.js";
import { formatShape, resolveShape, sameShape } from "../graph/shape.js";
import { Tensor } from "../tensor.js";
import { assignNodes, batchSize, feedValue, neededNodes, requireVariables } from "./step.js";


/**
 * Runs one step.
 * - feeds:     graph input name -> Tensor
 * - fetches:   SymbolicTensors whose values are wanted
 * - variables: a VariableStore; needed if the graph reads or assigns variables
 * - assign:    which of the graph's assignments take effect: true for all (the default),
 *              false for none, or a list of "assign" nodes. A graph can hold several steps
 *              (training and inference, say), each with its own assignments.
 * Returns one new Tensor per fetch; the caller owns them.
 *
 * Only the nodes that the fetches and assignments depend on are run. Every read sees the
 * variable's value from the start of the step; assignments are applied together at the end.
 * A variable may be assigned once per step.
 */
export function run(graph, { feeds = {}, fetches = [], variables = null, assign = true } = {}) {
    for (const name of Object.keys(feeds)) {
        if (!graph.inputs.has(name)) {
            throw new Error(`The graph has no input named "${name}".`);
        }
    }
    for (const fetch of fetches) {
        if (!(fetch instanceof SymbolicTensor) || fetch.graph !== graph) {
            throw new TypeError("A fetch must be a value of the graph that is run.");
        }
    }

    const batch = batchSize(graph, feeds);
    const assigned = assignNodes(graph, assign);
    const needed = neededNodes(fetches, assigned);
    needed.forEach(requireCurrentVersion);
    // SymbolicTensor -> { data, shape, dtype }. Values are never changed once they are here.
    const values = new Map();
    const assignments = [];

    for (const node of graph.nodes) {
        if (!needed.has(node)) {
            continue;
        }
        const inputs = node.inputs.map((input) => values.get(input));
        const [output] = node.outputs;

        switch (node.op) {
            case "input":
                values.set(output, feedValue(node, feeds[node.attrs.name]));
                break;
            case "constant":
                values.set(output, { "data": node.attrs.value, "shape": node.attrs.shape, "dtype": node.attrs.dtype });
                break;
            case "read":
                values.set(output, requireVariables(variables, node.attrs.variable).get(node.attrs.variable));
                break;
            case "assign":
                requireVariables(variables, node.attrs.variable);
                assignments.push([node.attrs.variable, inputs[0].data]);
                break;
            default:
                values.set(output, compute(node, inputs, batch));
        }
    }

    // Copied, because the value may share its data with a fed tensor or another variable.
    for (const [name, data] of assignments) {
        variables.set(name, data.slice());
    }

    // Copied: the caller owns the results, and a value may share its data with a fed tensor,
    // a constant of the graph or a variable. (A packed dtype is copied by being encoded.)
    return fetches.map((fetch) => {
        const value = values.get(fetch);
        const data = getDType(value.dtype).packed ? value.data : value.data.slice();
        return new Tensor(data, [...value.shape], { "dtype": value.dtype });
    });
}

/**
 * The value of one node, from the values of its inputs: { data, shape, dtype }.
 * Kernels have one output; ops with several outputs would need more here.
 */
function compute(node, inputs, batch) {
    const [output] = node.outputs;
    if (!hasReferenceKernel(node.op)) {
        return decomposed(node, inputs);
    }
    const result = { "shape": resolveShape(output.shape, batch), "dtype": output.dtype };
    result.data = getReferenceKernel(node.op)(inputs, node.attrs, result);
    // Kernels calculate with ordinary numbers. A result of a packed dtype is then rounded to
    // the values that dtype can hold, unless the kernel passed an input through unchanged
    // (reshape), which is already rounded.
    const { packed } = getDType(output.dtype);
    if (packed && !inputs.some((input) => input.data === result.data)) {
        result.data = packed.quantize(result.data);
    }
    return result;
}

// A composite op: the value of its decomposition, built for the inputs' real shapes and run
// node by node (a decomposition may use composite ops too). It must give the op's shape and
// dtype, as lowering checks too (core/compiler/program/lower.js).
function decomposed(node, inputs) {
    const definition = getOp(node.op, node.version);
    if (!definition.decompose) {
        throw new Error(`Op "${node.op}" has no reference kernel and no decomposition.`);
    }
    const graph = new Graph();
    const ops = createBuilder(graph);
    const placeholders = inputs.map((input, index) => ops.input(`input${index}`, [...input.shape], input.dtype));
    const produced = definition.decompose(ops, placeholders, node.attrs);
    const result = Array.isArray(produced) ? produced[0] : produced;
    const shape = definition.shape(inputs.map((input) => input.shape), node.attrs);
    const { dtype } = node.outputs[0];
    if (!sameShape(result.shape, shape) || !sameDType(result.dtype, dtype)) {
        throw new Error(`The decomposition of op "${node.op}" gives ${formatShape(result.shape)} of ${result.dtype}, but the op ${formatShape(shape)} of ${dtype}.`);
    }
    const values = new Map(placeholders.map((placeholder, index) => [placeholder, inputs[index]]));
    for (const inner of graph.nodes) {
        const [value] = inner.outputs;
        if (inner.op === "constant") {
            values.set(value, { "data": inner.attrs.value, "shape": inner.attrs.shape, "dtype": inner.attrs.dtype });
        } else if (inner.op !== "input") {
            values.set(value, compute(inner, inner.inputs.map((input) => values.get(input)), undefined));
        }
    }
    return values.get(result);
}
