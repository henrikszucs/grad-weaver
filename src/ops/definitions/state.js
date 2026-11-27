// Ops that bring values into the graph or keep them between steps.
// The interpreter handles these itself; they have no kernels.

import { formatShape, sameShape } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";

// A value fed in from outside when the graph runs.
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

// A fixed value stored in the graph.
defineOp({
    "name": "constant",
    "attrs": {
        "value": { "type": "values" },
        "shape": { "type": "shape" },
        "dtype": { "type": "dtype" }
    },
    "shape": (inputs, attrs) => attrs.shape,
    "dtype": (inputs, attrs) => attrs.dtype
});

// The value a variable had at the start of the step.
defineOp({
    "name": "read",
    "attrs": { "variable": { "type": "string" } },
    "shape": (inputs, attrs, graph) => graph.getVariable(attrs.variable).shape,
    "dtype": (inputs, attrs, graph) => graph.getVariable(attrs.variable).dtype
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
        if (variable.dtype !== value) {
            throw new TypeError(`Variable "${variable.name}" has dtype ${variable.dtype}, but the assigned value has dtype ${value}.`);
        }
        return [];
    }
});
