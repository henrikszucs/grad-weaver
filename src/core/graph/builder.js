// The op builder: what layers, losses and metrics use to emit ops into a graph.
// It has one method per registered op: the op's inputs first, then its positional attributes.

import "../../ops/definitions/index.js";
import { getDType, inferDType, integerRange, isScaledWeight, isTypedArray, requireNumbers, valuesFrom } from "../dtype/index.js";
import { listOps, listSeverals } from "../../ops/registry.js";
import { SymbolicTensor, Variable } from "./graph.js";
import { isBatch } from "./batch.js";
import { formatShape, inferShape, normalizeAxis, sizeOf, validateShape } from "./shape.js";

export function createBuilder(graph) {
    const builder = {};
    for (const op of listOps()) {
        builder[op.name] = (...args) => emit(graph, builder, op, args);
    }
    // An op of several outputs is an op per output (ops/several.js): its method gives them all.
    for (const [name, parts] of listSeverals()) {
        builder[name] = (...args) => parts.map((part) => builder[part](...args));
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
    // unless the graph asks for masters. The rounding is a cast, or for a scaled weight (an
    // integer kept in a float) a fakeQuantize; the gradient of both passes straight through to
    // the master.
    builder.read = (variable) => {
        const name = variableName(variable);
        const value = graph.addNode("read", [], { "variable": name })[0];
        const found = graph.getVariable(name);
        if (found.dtype === found.masterDType || graph.masterReads) {
            return value;
        }
        return isScaledWeight(found) ? builder.fakeQuantize(value, found.dtype) : builder.cast(value, found.dtype);
    };
    // Under the graph's assignGuard, the value where it is true, the variable's as it is kept where not.
    builder.assign = (variable, value) => {
        const name = variableName(variable);
        const guard = graph.assignGuard;
        const kept = guard === null ? value : builder.select(guard, value, graph.addNode("read", [], { "variable": name })[0]);
        graph.addNode("assign", [kept], { "variable": name });
    };
    // attention and attentionDropout without a mask: one that allows every pair, a single true.
    for (const name of ["attention", "attentionDropout"]) {
        const op = builder[name];
        builder[name] = (query, key, value, mask = null, ...rest) => op(query, key, value, mask ?? builder.constant(1, [], "bool"), ...rest);
    }
    // lstm and gru without a mask: one that keeps every step, a single true.
    const { lstm, gru } = builder;
    builder.lstm = (projected, recurrent, mask = null, ...rest) => lstm(projected, recurrent, mask ?? builder.constant(1, [], "bool"), ...rest);
    builder.gru = (projected, recurrent, bias, mask = null, ...rest) => gru(projected, recurrent, bias, mask ?? builder.constant(1, [], "bool"), ...rest);
    // einsum takes its equation first, then one operand or two, as torch.einsum does.
    const einsum = builder.einsum;
    builder.einsum = (equation, ...operands) => einsum(operands, equation);
    // A -1 in the new shape is worked out from x's (see inferShape()); the node holds the result.
    const reshape = builder.reshape;
    builder.reshape = (x, shape, ...rest) => reshape(x, x instanceof SymbolicTensor && Array.isArray(shape) ? inferShape(x.shape, shape) : shape, ...rest);
    // x cut into parts along an axis: slices, since an op has a fixed number of results.
    builder.split = (x, sizes, axis = 0) => split(builder, x, sizes, axis);
    // Gradients are a Computation's (ops/eager/gradients.js, whose builder has the method itself):
    // a model's training step differentiates its layers, losses and optimizers.
    builder.gradients = () => {
        throw new TypeError("ops.gradients() takes gradients in a Computation's call() (gw.ops.Computation): a model's layers, losses, metrics and optimizers, and an op's rules, are differentiated by the model's training step.");
    };
    // A model is run and trained in a Computation (ops/eager/model-ops.js, whose builder has the methods itself).
    for (const [name, what] of [["predict", "runs a model"], ["weights", "gives a model's weights"], ["loss", "gives a model's loss"], ["update", "trains a model"]]) {
        builder[name] = () => {
            throw new TypeError(`ops.${name}() ${what} in a Computation's call() (gw.ops.Computation), the model named in its option "models": not in a layer, a loss, a metric, an optimizer or an op's rules.`);
        };
    }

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
                inputs[index] = builder.constant(input, [], scalarDType(input, reference, graph.opArithmetic));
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
// 300 does not become 44 next to a uint8 tensor. `opArithmetic`: an op's decomposition or gradient
// rule is emitting it (Graph's opArithmetic).
export function scalarDType(value, reference, opArithmetic = false) {
    // The narrowest native float that holds the number (a finite number must stay finite).
    const float = Number.isFinite(value) && (!Number.isFinite(Math.fround(value)) || (Number.isInteger(value) && Math.fround(value) !== value))
        ? "float64"
        : "float32";
    if (!reference) {
        return float;
    }
    const { kind, packed, array, name } = getDType(reference.dtype);
    if (kind === "float") {
        // Not rounded to the few values a narrow float can hold: 0.01 would become 0 in FP4. But
        // bfloat16 has float32's exponents, so that no number float32 keeps becomes 0 in it: next to
        // it a number is bfloat16, as next to float16, and `y * 0.25` stays on the matrix units
        // (step 9 of the hardening plan); not in an op's own arithmetic, which calculates bfloat16
        // in float32 through its numbers, as every packed float.
        if (packed && (name !== "bfloat16" || opArithmetic)) {
            return float;
        }
        // bfloat16 holds, rounded, what float32 holds (its rounding saturates: 1e39 would be its largest).
        const held = packed ? Math.fround(value) : new array([value])[0];
        const fits = !Number.isFinite(value) || Number.isFinite(held);
        return fits ? reference.dtype : float;
    }
    // A whole number within the range of an integer dtype.
    const { smallest, largest } = integerRange(reference.dtype);
    if (Number.isInteger(value) && value >= smallest && value <= largest) {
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

/**
 * The parts of x along an axis (not the batch dimension), as slices: of the sizes in `sizes`,
 * which add up to the axis's size, or `sizes` parts of one size where it is a number.
 */
function split(builder, x, sizes, axis) {
    if (!(x instanceof SymbolicTensor)) {
        throw new TypeError("split takes a value of the graph.");
    }
    const along = normalizeAxis(axis, x.shape.length);
    const length = x.shape[along];
    if (isBatch(length)) {
        throw new RangeError(`split cannot cut the batch dimension (axis ${axis} of ${formatShape(x.shape)}).`);
    }
    let parts = sizes;
    if (typeof sizes === "number") {
        if (!Number.isInteger(sizes) || sizes < 1 || length % sizes !== 0) {
            throw new RangeError(`split cannot cut axis ${axis} of ${formatShape(x.shape)}, of ${length}, into ${sizes} parts of one size.`);
        }
        parts = new Array(sizes).fill(length / sizes);
    }
    if (!Array.isArray(parts) || !parts.every((size) => Number.isInteger(size) && size >= 0) || parts.reduce((sum, size) => sum + size, 0) !== length) {
        throw new RangeError(`split needs sizes that add up to ${length}, the size of axis ${axis} of ${formatShape(x.shape)}, but got ${Array.isArray(parts) ? `[${parts.join(", ")}]` : String(parts)}.`);
    }
    let start = 0;
    return parts.map((size) => {
        start += size;
        return builder.slice(x, along, start - size, size);
    });
}

function variableName(variable) {
    if (!(variable instanceof Variable)) {
        throw new TypeError("Expected a variable created with addVariable().");
    }
    return variable.name;
}
