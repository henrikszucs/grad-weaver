// Lowering (see index.js): a composite op replaced by its decomposition, op by op, where the
// backend cannot run the op itself, or where its inputs are all constants, so that it folds.
// The interpreter runs the decomposition too, so lowering changes no result.

import { buildDecomposition } from "../../graph/decomposition.js";

/**
 * Adds a composite op to `program` as its decomposition: built on placeholders that stand for
 * its inputs, then added op by op with `add(op, version, attrs, inputs, output, scope)`, which
 * adds work as buildProgram() does (a composite op inside it is lowered or kept in turn). The
 * work keeps the composite op's scope, the layer it belongs to. Returns the index of the value
 * that holds the op's result.
 */
export function lowerComposite(program, definition, attrs, inputs, output, scope, add) {
    const { "graph": scratch, placeholders, result } = buildDecomposition(definition, inputs.map((index) => program.values[index]), attrs, output);
    const local = new Map(placeholders.map((placeholder, position) => [placeholder, inputs[position]]));
    for (const inner of scratch.nodes) {
        const [value] = inner.outputs;
        if (inner.op === "constant") {
            local.set(value, program.addConstant(inner.attrs.value, inner.attrs.shape, inner.attrs.dtype));
        } else if (inner.op !== "input") {
            if (inner.op === "read" || inner.op === "assign") {
                throw new Error(`The decomposition of op "${definition.name}" may not read or assign variables.`);
            }
            local.set(value, add(inner.op, inner.version, inner.attrs, inner.inputs.map((input) => local.get(input)), value, scope));
        }
    }
    return local.get(result);
}
