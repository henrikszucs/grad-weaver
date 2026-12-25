// A composite op's decomposition (see ops/definitions/composite/): built in a graph of its own,
// on placeholders that stand for its inputs, and checked to give the op's shape and dtype. The
// interpreter runs it, lowering adds it to a program, and the PyTorch export writes it.

import { sameDType } from "../dtype/index.js";
import { createBuilder } from "./builder.js";
import { Graph, SymbolicTensor } from "./graph.js";
import { formatShape, sameShape } from "./shape.js";

/**
 * The decomposition of an op (its `definition`, with `attrs`) for inputs of `inputs`
 * ([{ shape, dtype }]): { graph, placeholders, result }, its nodes in `scope`. Throws unless it
 * gives `expected` ({ shape, dtype }).
 */
export function buildDecomposition(definition, inputs, attrs, expected, scope = null) {
    const graph = new Graph();
    graph.scope = scope;
    // The op's own arithmetic: its numbers next to bfloat16 are float32 (Graph's opArithmetic).
    graph.opArithmetic = true;
    const ops = createBuilder(graph);
    const placeholders = inputs.map((input, index) => ops.input(`input${index}`, [...input.shape], input.dtype));
    const produced = definition.decompose(ops, placeholders, attrs);
    const result = Array.isArray(produced) ? produced[0] : produced;
    if (!(result instanceof SymbolicTensor) || result.graph !== graph) {
        throw new TypeError(`The decomposition of op "${definition.name}" must return the value it made with the op builder it was given.`);
    }
    if (!sameShape(result.shape, expected.shape) || !sameDType(result.dtype, expected.dtype)) {
        throw new Error(`The decomposition of op "${definition.name}" gives ${formatShape(result.shape)} of ${result.dtype}, but the op ${formatShape(expected.shape)} of ${expected.dtype}.`);
    }
    return { graph, placeholders, result };
}
