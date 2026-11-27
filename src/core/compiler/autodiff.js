// Automatic differentiation on the graph (reverse mode).
// Each op defines its gradient as a function that emits more ops, so the backward pass is
// itself part of the graph and runs on whatever backend the graph runs on.
// See "Automatic differentiation" in docs/plans/core-architecture.md.

import { getDType } from "../dtype.js";
import { getOp } from "../../ops/registry.js";

const isFloat = (tensor) => getDType(tensor.dtype).kind === "float";

// The dtype a tensor's gradient is kept in. A gradient is not a value of the tensor, so for a
// narrow (packed) dtype it must not be rounded to the few values that dtype can hold; it is
// kept in the native float the dtype widens to.
function gradientDType(tensor) {
    const dtype = getDType(tensor.dtype);
    return dtype.packed ? dtype.widen : dtype.name;
}

/**
 * Emits the ops that compute the gradient of `target` with respect to each of `sources`.
 * - target:  a scalar float value of the graph (a loss)
 * - sources: values of the graph (for a variable: the result of ops.read)
 * Returns one gradient per source, with the source's shape and dtype (for a narrow dtype:
 * the native float it widens to), or null if the target does not depend on that source
 * through differentiable ops.
 */
export function gradients(graph, ops, target, sources) {
    if (target.shape.length !== 0 || !isFloat(target)) {
        throw new TypeError("Gradients are taken of a scalar float value, such as a loss.");
    }
    // Nodes that exist now. The gradient ops added below are not walked.
    const nodes = graph.nodes.slice(0, target.node.id + 1);

    // Value -> the sum of the gradients that have arrived for it so far.
    const arrived = new Map();
    arrived.set(target, ops.constant(1, [], target.dtype));

    // Backwards: by the time a node is reached, every node that uses its outputs has been
    // visited, so the gradients of its outputs are complete.
    for (let i = nodes.length - 1; i >= 0; i--) {
        const node = nodes[i];
        const outputGradients = node.outputs.map((output) => arrived.get(output) ?? null);
        if (outputGradients.every((gradient) => gradient === null)) {
            continue;
        }
        const op = getOp(node.op, node.version);
        if (node.inputs.length === 0) {
            continue;   // a leaf: input, constant or read
        }
        if (!op.grad) {
            throw new Error(`Op "${op.name}" has no gradient, but a gradient was requested through it.`);
        }
        const inputGradients = op.grad(ops, node.inputs, node.outputs, outputGradients, node.attrs);
        node.inputs.forEach((input, index) => {
            let gradient = inputGradients[index];
            // Gradients only exist for real-valued tensors.
            if (gradient === null || gradient === undefined || !isFloat(input)) {
                return;
            }
            if (gradient.dtype !== gradientDType(input)) {
                gradient = ops.cast(gradient, gradientDType(input));
            }
            const previous = arrived.get(input);
            arrived.set(input, previous ? ops.add(previous, gradient) : gradient);
        });
    }

    return sources.map((source) => arrived.get(source) ?? null);
}
