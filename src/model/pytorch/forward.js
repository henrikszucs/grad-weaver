// The statements of the generated forward(): one per node of the inference pass, in the graph's
// order, with a comment where the layer changes. A composite op without an entry in OPS is
// written as its decomposition, built for the node's own shapes as the interpreter builds it.

import { castValues, getDType, sameDType } from "../../core/dtype/index.js";
import { batchFactor, isBatch } from "../../core/graph/batch.js";
import { createBuilder } from "../../core/graph/builder.js";
import { Graph } from "../../core/graph/graph.js";
import { sameShape } from "../../core/graph/shape.js";
import { getOp } from "../../ops/registry.js";
import { hasTorchDType, torchDType } from "./dtypes.js";
import { literal } from "./names.js";
import { NOT_EXPORTED, OPS } from "./ops.js";

// The error of what cannot be exported, with the layer it is in.
export function cannotExport(what, node) {
    return new TypeError(`Exporting to PyTorch: ${what}${node.scope ? ` (layer "${node.scope}")` : ""}.`);
}

// A value converted to another dtype, as GradWeaver converts it.
const converted = (value, from, to) => castValues(new (getDType(from).array)([value]), to)[0];

/**
 * Writes the statements of forward() for `nodes`, graph nodes in order.
 * - values: SymbolicTensor -> { literal, dtype } for a scalar constant, or { text, dtype }; the
 *           graph inputs are in it already, and the statements add the rest
 * - module: { parameter(node): the expression of a read variable; buffer(node): of a constant
 *           kept as a buffer; names: forward()'s local names }
 * - used:   { helpers: Set, batch, device }, which the statements set where they need them
 * Returns the lines, without indentation.
 */
export function writeStatements(nodes, values, module, used, comments = true) {
    const lines = [];
    const scalar = (value, dtype) => {
        used.device = true;
        return `torch.tensor(${literal(value, getDType(dtype).kind)}, dtype=${torchDType(dtype)}, device=device)`;
    };
    const ctx = {
        "isLiteral": (tensor) => "literal" in values.get(tensor),
        "ref": (tensor) => {
            const value = values.get(tensor);
            return "literal" in value ? scalar(value.literal, value.dtype) : value.text;
        },
        "as": (tensor, dtype) => {
            const value = values.get(tensor);
            if ("literal" in value) {
                return literal(converted(value.literal, value.dtype, dtype), getDType(dtype).kind);
            }
            return sameDType(value.dtype, dtype) ? value.text : `${value.text}.to(${torchDType(dtype)})`;
        },
        "tensor": (tensor, dtype) => {
            const value = values.get(tensor);
            return "literal" in value ? scalar(converted(value.literal, value.dtype, dtype), dtype) : ctx.as(tensor, dtype);
        },
        "dims": (shape) => {
            const dims = shape.map((dimension) => {
                if (!isBatch(dimension)) {
                    return String(dimension);
                }
                used.batch = true;
                return batchFactor(dimension) === 1 ? "batch" : `batch * ${batchFactor(dimension)}`;
            });
            return dims.length === 1 ? `(${dims[0]},)` : `(${dims.join(", ")})`;
        },
        "device": () => {
            used.device = true;
            return "device";
        },
        "helper": (name) => {
            used.helpers.add(name);
            return name;
        }
    };

    let scope;
    for (const node of nodes) {
        const [output] = node.outputs;
        if (node.op === "input") {
            continue;
        }
        // A variable of a packed integer dtype (quantized codes) is kept in a wider one.
        if (node.op === "read") {
            values.set(output, module.parameter(node));
            continue;
        }
        if (!hasTorchDType(output.dtype)) {
            throw cannotExport(`PyTorch has no dtype ${output.dtype}, which op "${node.op}" gives`, node);
        }
        if (node.op === "constant") {
            values.set(output, node.attrs.shape.length === 0
                ? { "literal": node.attrs.value[0], "dtype": output.dtype }
                : { "text": module.buffer(node), "dtype": output.dtype });
            continue;
        }
        if (comments && node.scope !== scope) {
            scope = node.scope;
            if (scope) {
                lines.push(`# ${scope}`);
            }
        }
        if (OPS[node.op]) {
            const name = module.names.take(node.op);
            lines.push(`${name} = ${OPS[node.op](node, ctx)}`);
            values.set(output, { "text": name, "dtype": output.dtype });
        } else if (NOT_EXPORTED.has(node.op)) {
            throw cannotExport(`op "${node.op}" belongs to training, not to the inference pass that is exported`, node);
        } else if (getOp(node.op, node.version).decompose) {
            values.set(output, decomposed(node, values, module, used, lines));
        } else {
            throw cannotExport(`op "${node.op}" has no PyTorch counterpart yet, and no decomposition`, node);
        }
    }
    return lines;
}

// A composite op as the statements of its decomposition. Returns the value of its result.
function decomposed(node, values, module, used, lines) {
    const scratch = new Graph();
    // Its nodes belong to the op's layer, for messages.
    scratch.scope = node.scope;
    const ops = createBuilder(scratch);
    const placeholders = node.inputs.map((input, index) => ops.input(`input${index}`, [...input.shape], input.dtype));
    const produced = getOp(node.op, node.version).decompose(ops, placeholders, node.attrs);
    const result = Array.isArray(produced) ? produced[0] : produced;
    if (!sameDType(result.dtype, node.outputs[0].dtype) || !sameShape(result.shape, node.outputs[0].shape)) {
        throw cannotExport(`the decomposition of op "${node.op}" does not give its shape and dtype`, node);
    }
    const inner = new Map(placeholders.map((placeholder, index) => [placeholder, values.get(node.inputs[index])]));
    lines.push(...writeStatements(scratch.nodes, inner, module, used, false));
    return inner.get(result);
}
