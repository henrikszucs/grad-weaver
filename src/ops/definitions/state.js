// Ops that bring values into the graph or keep them between steps.
// The interpreter handles these itself; they have no kernels.

import { castValues, getDType, sameDType } from "../../core/dtype/index.js";
import { hasBatch } from "../../core/graph/batch.js";
import { formatShape, sameShape, sizeOf } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";

// A value fed in from outside when the graph runs. Lowering (core/compiler/program/lower.js) also
// builds decompositions on inputs that stand for values of a program, whose shapes may hold a
// multiple of the batch dimension; such an input cannot be fed (core/runtime/step.js).
defineOp({
    "name": "input",
    "attrs": {
        "name": { "type": "string" },
        "shape": { "type": "shape" },
        "dtype": { "type": "dtype", "default": "float32" }
    },
    "shape": (inputs, attrs) => attrs.shape,
    "dtype": (inputs, attrs) => attrs.dtype
});

// A fixed value stored in the graph: `value` holds the elements in the typed array that the
// dtype calculates in, and only values the dtype can hold (0 and 1 for bool, quantized values
// for a packed dtype). This is checked here, so that a graph from any source (the builder, a
// saved model, a remote peer) cannot hold a constant that kernels would misread.
defineOp({
    "name": "constant",
    "attrs": {
        "value": { "type": "values" },
        "shape": { "type": "shape" },
        "dtype": { "type": "dtype" }
    },
    "shape": (inputs, { value, shape, dtype }) => {
        if (hasBatch(shape)) {
            throw new RangeError(`A constant cannot have a batch dimension, but its shape is ${formatShape(shape)}.`);
        }
        const resolved = getDType(dtype);
        if (value.constructor !== resolved.array) {
            throw new TypeError(`A constant of dtype ${resolved.name} needs its values in a ${resolved.array.name}.`);
        }
        if (value.length !== sizeOf(shape)) {
            throw new RangeError(`Shape ${formatShape(shape)} needs ${sizeOf(shape)} values, but the constant has ${value.length}.`);
        }
        if (resolved.packed || resolved.kind === "bool") {
            const held = castValues(value, resolved.name);
            if (!value.every((element, index) => Object.is(element, held[index]))) {
                throw new RangeError(`A constant of dtype ${resolved.name} holds values that the dtype cannot represent.`);
            }
        }
        return shape;
    },
    "dtype": (inputs, attrs) => attrs.dtype
});

// The value a variable had at the start of the step, as it is kept: for a variable with master
// weights, the master (the op builder's read() rounds it to the variable's dtype).
defineOp({
    "name": "read",
    "attrs": { "variable": { "type": "string" } },
    "shape": (inputs, attrs, graph) => graph.getVariable(attrs.variable).shape,
    "dtype": (inputs, attrs, graph) => graph.getVariable(attrs.variable).masterDType
});

// Sets a variable. Takes effect when the step ends; a variable may be assigned once per step.
defineOp({
    "name": "assign",
    "inputs": ["value"],
    "outputs": [],
    "attrs": { "variable": { "type": "string" } },
    "shape": ([value], attrs, graph) => {
        const variable = graph.getVariable(attrs.variable);
        if (!sameShape(variable.shape, value)) {
            throw new RangeError(`Variable "${variable.name}" has shape ${formatShape(variable.shape)}, but the assigned value has shape ${formatShape(value)}.`);
        }
        return [];
    },
    "dtype": ([value], attrs, graph) => {
        const variable = graph.getVariable(attrs.variable);
        if (!sameDType(variable.masterDType, value)) {
            const kept = variable.masterDType === variable.dtype ? `has dtype ${variable.dtype}` : `is kept in ${variable.masterDType} (master weights for ${variable.dtype})`;
            throw new TypeError(`Variable "${variable.name}" ${kept}, but the assigned value has dtype ${value}.`);
        }
        return [];
    }
});
