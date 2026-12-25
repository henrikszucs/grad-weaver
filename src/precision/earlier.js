// What an earlier precision plan left in a saved graph, found again where a new plan names the
// layer, so that the new plan replaces the earlier one and is not laid over it: the casts of a
// product's operands to a 16-bit float (a layer whose outputs were float16 or bfloat16), and the
// cast of a layer's output. Neither is marked in a saved graph, so each is known by its place: a
// cast of a float to a 16-bit float that only products of its own layer read as operands, and is
// not the rounding of a weight of that dtype; and a cast between floats of a value of its own
// layer, which only other layers read and for which the plan has another dtype.

import { getDType } from "../core/dtype/index.js";

/**
 * The earlier plan's casts in the graph `original` for the layers that `plan` names:
 * { operands, outputs }, sets of nodes.
 * - products: op -> the positions of its operands (edit.js)
 * - halves:   the 16-bit float dtypes
 * - planned:  node position -> the dtypes the plan gives its outputs (edit.js)
 * - rounds:   (cast) => true for the rounding after a read of a weight of the cast's dtype
 */
export function earlierCasts(original, plan, { products, halves, planned, rounds }) {
    const users = new Map();
    for (const node of original.nodes) {
        node.inputs.forEach((input, position) => users.set(input, [...(users.get(input) ?? []), { node, position }]));
    }
    const isFloat = (value) => getDType(value.dtype).kind === "float";
    const operands = new Set();
    const outputs = new Set();
    for (const node of original.nodes) {
        const { scope } = node;
        if (node.op !== "cast" || !plan.activations.has(scope) || !isFloat(node.inputs[0]) || !isFloat(node.outputs[0])) {
            continue;
        }
        const readers = users.get(node.outputs[0]) ?? [];
        const dtype = node.outputs[0].dtype;
        const source = node.inputs[0].node;
        if (halves.has(dtype) && dtype !== plan.activations.get(scope) && !rounds(node) && readers.length > 0
            && readers.every((reader) => reader.node.scope === scope && products.get(reader.node.op)?.includes(reader.position))) {
            operands.add(node);
        } else if (planned.has(node.id) && source.scope === scope && source.op !== "read" && readers.every((reader) => reader.node.scope !== scope)) {
            outputs.add(node);
        }
    }
    return { operands, outputs };
}
