// Runs a graph on the "js" backend, node by node, with the reference kernels.
// This is the simplest possible executor: no kernel selection, no memory plan. The compiler
// (milestone 3) replaces it for other backends; it stays as the reference.

import { getDType, sameDType } from "../dtype.js";
import { BATCH } from "../graph/batch.js";
import { SymbolicTensor } from "../graph/graph.js";
import { formatShape, resolveShape } from "../graph/shape.js";
import { Tensor, VALUES } from "../tensor.js";
import { getReferenceKernel } from "../../ops/reference/index.js";
import { requireCurrentVersion } from "../../ops/registry.js";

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
                values.set(output, requireVariables(variables, node).get(node.attrs.variable));
                break;
            case "assign":
                requireVariables(variables, node);
                assignments.push([node.attrs.variable, inputs[0].data]);
                break;
            default: {
                const kernel = getReferenceKernel(node.op);
                // Kernels with one output; ops with several outputs come with the op catalog.
                const result = { "shape": resolveShape(output.shape, batch), "dtype": output.dtype };
                result.data = kernel(inputs, node.attrs, result);
                // Kernels calculate with ordinary numbers. A result of a packed dtype is then
                // rounded to the values that dtype can hold, unless the kernel passed an
                // input through unchanged (reshape), which is already rounded.
                const { packed } = getDType(output.dtype);
                if (packed && !inputs.some((input) => input.data === result.data)) {
                    result.data = packed.quantize(result.data);
                }
                values.set(output, result);
            }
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

// The "assign" nodes that take effect in this run. No variable may be assigned twice:
// assignments are applied together at the end of the step, so the result would be ambiguous.
export function assignNodes(graph, assign) {
    let nodes = [];
    if (assign === true) {
        nodes = graph.nodes.filter((node) => node.op === "assign");
    } else if (assign) {
        nodes = [...assign];
    }
    const seen = new Set();
    for (const node of nodes) {
        if (node.op !== "assign" || graph.nodes[node.id] !== node) {
            throw new TypeError("The assignments to run must be \"assign\" nodes of the graph that is run.");
        }
        if (seen.has(node.attrs.variable)) {
            throw new Error(`Variable "${node.attrs.variable}" is assigned more than once in one step.`);
        }
        seen.add(node.attrs.variable);
    }
    return nodes;
}

// The nodes that the fetches and the assignments depend on.
export function neededNodes(fetches, assigned) {
    const needed = new Set();
    const pending = [...fetches.map((fetch) => fetch.node), ...assigned];
    while (pending.length > 0) {
        const node = pending.pop();
        if (!needed.has(node)) {
            needed.add(node);
            pending.push(...node.inputs.map((input) => input.node));
        }
    }
    return needed;
}

// The real size of the batch dimension, taken from the fed tensors.
export function batchSize(graph, feeds) {
    let batch;
    for (const [name, symbolic] of graph.inputs) {
        const tensor = feeds[name];
        if (!(tensor instanceof Tensor) || tensor.shape.length !== symbolic.shape.length) {
            continue;   // reported by feedValue() if this input is needed
        }
        symbolic.shape.forEach((dimension, axis) => {
            if (dimension !== BATCH) {
                return;
            }
            if (batch !== undefined && batch !== tensor.shape[axis]) {
                throw new RangeError(`Inputs disagree on the batch size: ${batch} and ${tensor.shape[axis]} (input "${name}").`);
            }
            batch = tensor.shape[axis];
        });
    }
    return batch;
}

// An error about a fed input also says what is wrong as data (`feed`), so that a caller can
// describe it in its own terms: { name, what: "tensor" | "shape" | "dtype", expected, actual }.
function feedError(ErrorType, message, feed) {
    return Object.assign(new ErrorType(message), { feed });
}

export function feedValue(node, tensor) {
    const { name, shape, dtype } = node.attrs;
    if (!(tensor instanceof Tensor)) {
        throw feedError(TypeError, `Input "${name}" needs a Tensor.`, { name, "what": "tensor" });
    }
    const fits = tensor.shape.length === shape.length
        && shape.every((dimension, axis) => dimension === BATCH || dimension === tensor.shape[axis]);
    if (!fits) {
        throw feedError(RangeError, `Input "${name}" expects shape ${formatShape(shape)}, but got ${formatShape(tensor.shape)}.`,
            { name, "what": "shape", "expected": formatShape(shape), "actual": formatShape(tensor.shape) });
    }
    // Two names of one layout are one dtype; the value takes the name of the input.
    if (!sameDType(tensor.dtype, dtype)) {
        throw feedError(TypeError, `Input "${name}" expects dtype ${dtype}, but got ${tensor.dtype}.`,
            { name, "what": "dtype", "expected": dtype, "actual": tensor.dtype });
    }
    return { "data": tensor[VALUES], "shape": tensor.shape, "dtype": dtype };
}

function requireVariables(variables, node) {
    if (!variables) {
        throw new Error(`The graph uses variable "${node.attrs.variable}", but no variable store was given.`);
    }
    return variables;
}
