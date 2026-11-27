// The op builder: what layers, losses and metrics use to emit ops into a graph.
// It has one method per registered op: the op's inputs first, then its positional attributes.

import "../../ops/definitions/index.js";
import { getDType, inferDType, valuesFrom } from "../dtype.js";
import { listOps } from "../../ops/registry.js";
import { SymbolicTensor, Variable } from "./graph.js";
import { formatShape, sizeOf, validateShape } from "./shape.js";

export function createBuilder(graph) {
    const builder = {};
    for (const op of listOps()) {
        builder[op.name] = (...args) => emit(graph, builder, op, args);
    }

    // These take something other than "inputs, then attributes".
    builder.input = (name, shape, dtype) => graph.addNode("input", [], { name, shape, dtype })[0];
    builder.constant = (value, shape, dtype) => constant(graph, value, shape, dtype);
    builder.read = (variable) => graph.addNode("read", [], { "variable": variableName(variable) })[0];
    builder.assign = (variable, value) => {
        graph.addNode("assign", [value], { "variable": variableName(variable) });
    };

    return Object.freeze(builder);
}

function emit(graph, builder, op, args) {
    const inputs = args.slice(0, op.inputs.length);
    const positional = args.slice(op.inputs.length);
    if (positional.length > op.args.length) {
        throw new TypeError(`Op "${op.name}" takes at most ${op.inputs.length + op.args.length} argument(s), but got ${args.length}.`);
    }

    if (op.scalars) {
        // A plain number becomes a constant with the dtype of the tensors it is combined with.
        const reference = inputs.find((input) => input instanceof SymbolicTensor && input.dtype !== "bool");
        inputs.forEach((input, index) => {
            if (typeof input === "number") {
                inputs[index] = builder.constant(input, [], scalarDType(input, reference));
            }
        });
    }

    const attrs = {};
    positional.forEach((value, index) => {
        if (value !== undefined) {
            attrs[op.args[index]] = value;
        }
    });

    const outputs = graph.addNode(op.name, inputs, attrs);
    return outputs.length === 1 ? outputs[0] : outputs;
}

function scalarDType(value, reference) {
    if (!reference) {
        return "float32";
    }
    const { kind, signed, packed } = getDType(reference.dtype);
    if (packed) {
        // Not rounded to the few values a narrow dtype can hold: 0.01 would become 0 in FP4.
        return "float32";
    }
    if (kind === "float") {
        return reference.dtype;
    }
    // A whole number fits an integer tensor, unless it is negative and the tensor is unsigned.
    return Number.isInteger(value) && (signed || value >= 0) ? reference.dtype : "float32";
}

function constant(graph, value, shape, dtype) {
    const data = typeof value === "number" ? [value] : value;
    const isTyped = ArrayBuffer.isView(data) && !(data instanceof DataView);
    if (!Array.isArray(data) && !isTyped) {
        throw new TypeError("A constant must be a number, an array of numbers or a typed array.");
    }
    const resolvedShape = validateShape(shape ?? (typeof value === "number" ? [] : [data.length]));
    const resolvedDType = getDType(dtype ?? (isTyped ? inferDType(data)?.name : undefined) ?? "float32").name;
    if (sizeOf(resolvedShape) !== data.length) {
        throw new RangeError(`Shape ${formatShape(resolvedShape)} needs ${sizeOf(resolvedShape)} values, but the constant has ${data.length}.`);
    }
    // Copied, so that the graph cannot change after it was built.
    return graph.addNode("constant", [], {
        "value": valuesFrom(data, resolvedDType),
        "shape": resolvedShape,
        "dtype": resolvedDType
    })[0];
}

function variableName(variable) {
    if (!(variable instanceof Variable)) {
        throw new TypeError("Expected a variable created with addVariable().");
    }
    return variable.name;
}
