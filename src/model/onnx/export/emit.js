// The nodes of the ONNX graph of a saved graph's inference pass: one op of ours after another, in
// the graph's order, through the table of ops.js, a composite op without an entry as its
// decomposition (built for the node's own shapes, as the interpreter builds it), a variable as an
// initializer (cast to the dtype it is read in, a narrow weight's master), a constant as one too;
// operands cast where ONNX needs one dtype. What has no ONNX counterpart is refused by name.

import { castValues, getDType, sameDType } from "../../../core/dtype/index.js";
import { batchFactor, isBatch } from "../../../core/graph/batch.js";
import { buildDecomposition } from "../../../core/graph/decomposition.js";
import { getOp } from "../../../ops/registry.js";
import { onnxDType } from "./graph.js";
import { NOT_EXPORTED, OPS } from "./ops.js";

/** The error of what cannot be exported to ONNX, with the layer it is in. */
export function cannotExport(what, node = null) {
    return new TypeError(`Exporting to ONNX: ${what}${node?.scope ? ` (layer "${node.scope}")` : ""}.`);
}

/**
 * Writes the ONNX nodes of `nodes` (graph nodes in order) into `onnx` (graph.js). `values`: a
 * SymbolicTensor -> its ONNX value name, or { scalar, dtype } of a scalar constant, the graph's
 * inputs in it already. `variables(node)` gives a read variable's value name (an initializer).
 */
export function emitNodes(nodes, values, onnx, { variables, opset, batch }) {
    for (const node of nodes) {
        const [output] = node.outputs;
        if (node.op === "input") {
            continue;
        }
        if (node.op === "read") {
            values.set(output, variables(node));
            continue;
        }
        if (onnxDType(output.dtype) === undefined) {
            throw cannotExport(`ONNX has no dtype ${output.dtype}, which op "${node.op}" gives`, node);
        }
        if (node.op === "constant") {
            const { value, shape, dtype } = node.attrs;
            values.set(output, shape.length === 0 ? { "scalar": value[0], dtype } : onnx.constant(castValues(value, dtype), shape, dtype, "constant"));
            continue;
        }
        const ctx = contextOf(node, values, onnx, opset, batch);
        // An entry may give null where its op is better written as its decomposition.
        const written = OPS[node.op]?.(node, ctx) ?? null;
        if (written !== null) {
            values.set(output, written);
        } else if (NOT_EXPORTED.has(node.op)) {
            throw cannotExport(`op "${node.op}" belongs to training, not to the inference pass that is exported`, node);
        } else if (getOp(node.op, node.version).decompose) {
            values.set(output, decomposed(node, values, onnx, { variables, opset, batch }));
        } else {
            throw cannotExport(`op "${node.op}" has no ONNX counterpart yet, and no decomposition`, node);
        }
    }
}

// What an op's entry in OPS writes with: its operands, cast where it needs, its nodes, constants.
// `batch()` gives the batch size as an int64 [1] value (of a model input's shape).
function contextOf(node, values, onnx, opset, batch) {
    const scope = node.scope;
    const ctx = {
        opset,
        // A shape with the batch in it, as an int64 value made when the model runs.
        "shapeOf": (shape) => {
            const parts = shape.map((size) => {
                if (!isBatch(size)) {
                    return onnx.int64([size]);
                }
                return batchFactor(size) === 1 ? batch() : onnx.node("Mul", [batch(), onnx.int64([batchFactor(size)])], {}, { scope });
            });
            return onnx.node("Concat", parts, { "axis": { "type": "int", "value": 0 } }, { scope });
        },
        "node": (op, inputs, attributes = {}, options = {}) => onnx.node(op, inputs, attributes, { scope, ...options }),
        // The error of what the node cannot be written as, for an entry to throw.
        "refuse": (what) => cannotExport(what, node),
        "int64": (list, scalar = false) => onnx.int64(list, scalar),
        "dtypeOf": (tensor) => (typeof values.get(tensor) === "string" ? tensor.dtype : values.get(tensor).dtype),
        "ref": (tensor) => ctx.as(tensor, tensor.dtype),
        // A value's name as it was written, uncast (the codes of a variable kept wider: int4 as int8).
        "raw": (tensor) => (typeof values.get(tensor) === "string" ? values.get(tensor) : ctx.ref(tensor)),
        "scalar": (number, dtype) => onnx.constant(castValues(new Float64Array([number]), dtype), [], dtype, "scalar"),
        "constant": (list, shape, dtype) => onnx.constant(castValues(list, dtype), shape, dtype),
        // An int64 value of ONNX's (ArgMax's, Shape's) cast to our dtype.
        "as64": (name, dtype) => onnx.node("Cast", [name], { "to": { "type": "int", "value": onnxDType(dtype) } }, { scope }),
        // A value in a dtype: as it is, cast, or a scalar constant made in the dtype.
        "as": (tensor, dtype) => {
            const value = values.get(tensor);
            if (value === undefined) {
                throw cannotExport(`an operand of op "${node.op}" was not written before it`, node);
            }
            if (typeof value !== "string") {
                const converted = castValues(new (getDType(value.dtype).array)([value.scalar]), dtype);
                return onnx.constant(converted, [], dtype, "scalar");
            }
            if (sameDType(tensor.dtype, dtype)) {
                return value;
            }
            if (onnxDType(dtype) === undefined) {
                throw cannotExport(`ONNX has no dtype ${dtype}, which op "${node.op}" calculates in`, node);
            }
            return onnx.node("Cast", [value], { "to": { "type": "int", "value": onnxDType(dtype) } }, { scope });
        }
    };
    return ctx;
}

// A composite op as the ONNX nodes of its decomposition. Returns the value of its result.
function decomposed(node, values, onnx, options) {
    let built;
    try {
        built = buildDecomposition(getOp(node.op, node.version), node.inputs, node.attrs, node.outputs[0], node.scope);
    } catch (error) {
        throw cannotExport(`the decomposition of op "${node.op}" does not give its shape and dtype (${error.message})`, node);
    }
    const { "graph": scratch, placeholders, result } = built;
    const inner = new Map(placeholders.map((placeholder, index) => [placeholder, values.get(node.inputs[index])]));
    emitNodes(scratch.nodes, inner, onnx, options);
    return inner.get(result);
}
