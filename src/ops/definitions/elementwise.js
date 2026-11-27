// Element-wise ops: each output element depends only on the matching input elements.
// Ops with several inputs follow NumPy's broadcasting rules.

import { broadcastShapes } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic, real } from "./rules.js";

const sameShape = ([x]) => x;
const broadcast = ([a, b]) => broadcastShapes(a, b);

// --- Two inputs -------------------------------------------------------------------------------

for (const name of ["add", "sub", "mul"]) {
    defineOp({
        name,
        "inputs": ["a", "b"],
        "scalars": true,
        "elementwise": true,
        "shape": broadcast,
        "dtype": ([a, b]) => arithmetic(a, b)
    });
}

// True division: integers divide to a float, as in Python and PyTorch.
defineOp({
    "name": "div",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": ([a, b]) => real(arithmetic(a, b))
});

defineOp({
    "name": "greater",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": () => "bool"
});

// --- One input --------------------------------------------------------------------------------

for (const name of ["neg", "abs", "relu"]) {
    defineOp({
        name,
        "inputs": ["x"],
        "elementwise": true,
        "shape": sameShape,
        "dtype": ([x]) => arithmetic(x, x)
    });
}

for (const name of ["sqrt", "exp", "log"]) {
    defineOp({
        name,
        "inputs": ["x"],
        "elementwise": true,
        "shape": sameShape,
        "dtype": ([x]) => real(x)
    });
}

defineOp({
    "name": "cast",
    "inputs": ["x"],
    "attrs": { "dtype": { "type": "dtype" } },
    "args": ["dtype"],
    "elementwise": true,
    "shape": sameShape,
    "dtype": (inputs, attrs) => attrs.dtype
});

// --- Three inputs -----------------------------------------------------------------------------

// Takes elements from `a` where the condition is true, and from `b` elsewhere.
defineOp({
    "name": "select",
    "inputs": ["condition", "a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": ([condition, a, b]) => broadcastShapes(condition, broadcastShapes(a, b)),
    "dtype": ([condition, a, b]) => {
        if (condition !== "bool") {
            throw new TypeError(`The condition of "select" must be bool, but it is ${condition}.`);
        }
        return a === b ? a : arithmetic(a, b);
    }
});
