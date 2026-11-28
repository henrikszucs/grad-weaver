// The op builder: what layers, losses and metrics use to emit ops into a graph.
// It has one method per registered op: the op's inputs first, then its positional attributes.

import "../../ops/definitions/index.js";
import { getDType, inferDType, isTypedArray, requireNumbers, valuesFrom } from "../dtype.js";
import { listOps } from "../../ops/registry.js";
import { SymbolicTensor, Variable } from "./graph.js";
import { formatShape, sizeOf, validateShape } from "./shape.js";

export function createBuilder(graph) {
    const builder = {};
    for (const op of listOps()) {
        builder[op.name] = (...args) => emit(graph, builder, op, args);
    }

    // These take something other than "inputs, then attributes".
    builder.input = (name, shape, dtype) => {
        if (typeof name !== "string" || name === "") {
            throw new TypeError("A graph input needs a non-empty name.");
        }
        return graph.addNode("input", [], { name, shape, dtype })[0];
    };
    builder.constant = (value, shape, dtype) => constant(graph, value, shape, dtype);
    // A variable with master weights is read as its master, rounded to the variable's dtype
    // unless the graph asks for masters. The rounding is a cast, whose gradient passes straight
    // through to the master.
    builder.read = (variable) => {
        const name = variableName(variable);
        const value = graph.addNode("read", [], { "variable": name })[0];
        const { dtype, masterDType } = graph.getVariable(name);
        return dtype === masterDType || graph.masterReads ? value : builder.cast(value, dtype);
    };
    builder.assign = (variable, value) => {
        graph.addNode("assign", [value], { "variable": variableName(variable) });
    };

    // Made of other ops, so that every backend runs them and autodiff differentiates them.
    // Softmax subtracts the largest value along the axis first, which changes nothing in the
    // result but keeps exp() from overflowing; that shift needs no gradient.
    const shifted = (x, axis) => builder.sub(x, builder.stopGradient(builder.reduceMax(x, [axis], true)));
    builder.softmax = (x, axis = -1) => {
        const exps = builder.exp(shifted(x, axis));
        return builder.div(exps, builder.reduceSum(exps, [axis], true));
    };
    builder.logSoftmax = (x, axis = -1) => {
        const centred = shifted(x, axis);
        return builder.sub(centred, builder.log(builder.reduceSum(builder.exp(centred), [axis], true)));
    };
    // 1 / (1 + exp(-x)), written with exp(-|x|), which is at most 1: neither branch can
    // overflow, so neither gives the gradient an Infinity or a NaN.
    builder.sigmoid = (x) => {
        const small = builder.exp(builder.neg(builder.abs(x)));
        const sum = builder.add(small, 1);
        return builder.select(builder.greater(x, 0), builder.div(1, sum), builder.div(small, sum));
    };

    return Object.freeze(builder);
}

function emit(graph, builder, op, args) {
    // A variadic op (concat) takes its inputs as one array.
    if (op.variadic && !Array.isArray(args[0])) {
        throw new TypeError(`Op "${op.name}" takes its inputs as an array: ops.${op.name}([a, b, ...]${op.args.length > 0 ? ", ..." : ""}).`);
    }
    const inputCount = op.variadic ? 1 : op.inputs.length;
    const inputs = op.variadic ? [...args[0]] : args.slice(0, inputCount);
    const positional = args.slice(inputCount);
    if (positional.length > op.args.length) {
        throw new TypeError(`Op "${op.name}" takes at most ${inputCount + op.args.length} argument(s), but got ${args.length}.`);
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

// The dtype of the constant that a plain number becomes. It takes the dtype of the tensor it
// is combined with, so that the result keeps that dtype, but only if that dtype holds the
// number exactly. Otherwise the constant is a float, and the result is promoted as usual:
// 300 does not become 44 next to a uint8 tensor.
function scalarDType(value, reference) {
    // The narrowest native float that holds the number (a finite number must stay finite).
    const float = Number.isFinite(value) && (!Number.isFinite(Math.fround(value)) || (Number.isInteger(value) && Math.fround(value) !== value))
        ? "float64"
        : "float32";
    if (!reference) {
        return float;
    }
    const { kind, bits, signed, packed, array } = getDType(reference.dtype);
    if (kind === "float") {
        // Not rounded to the few values a narrow float can hold: 0.01 would become 0 in FP4.
        if (packed) {
            return float;
        }
        const fits = !Number.isFinite(value) || Number.isFinite(new array([value])[0]);
        return fits ? reference.dtype : float;
    }
    // A whole number within the range of an integer dtype.
    const min = signed ? -(2 ** (bits - 1)) : 0;
    const max = signed ? 2 ** (bits - 1) - 1 : 2 ** bits - 1;
    if (Number.isInteger(value) && value >= min && value <= max) {
        return reference.dtype;
    }
    // A whole number beyond the range: float32 is exact for integers up to 2^24 only.
    return Number.isInteger(value) && Math.abs(value) > 2 ** 24 ? "float64" : float;
}

function constant(graph, value, shape, dtype) {
    const data = typeof value === "number" ? [value] : value;
    const isTyped = isTypedArray(data);
    if (!Array.isArray(data) && !isTyped) {
        throw new TypeError("A constant must be a number, an array of numbers or a typed array.");
    }
    requireNumbers(data, "A constant");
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
