// Element-wise ops whose results are bools: equality, the logical operators on bools, and the
// tests for NaN and for finite numbers. greater is with the arithmetic in elementwise.js; less and
// the others are composite (composite/elementwise.js). None has a gradient: they are flat almost
// everywhere. Their reference kernels are in ops/reference/logical.js.

import { broadcastShapes } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { logicalOf } from "./rules.js";

const broadcast = ([a, b]) => broadcastShapes(a, b);

// True where a and b are equal as numbers, of any dtypes: false where either is NaN, and true for
// -0 and +0.
defineOp({
    "name": "equal",
    "inputs": ["a", "b"],
    "scalars": true,
    "elementwise": true,
    "shape": broadcast,
    "dtype": () => "bool",
    "grad": () => [null, null]
});

for (const name of ["logicalAnd", "logicalOr"]) {
    defineOp({
        name,
        "inputs": ["a", "b"],
        "elementwise": true,
        "shape": broadcast,
        "dtype": logicalOf(name),
        "grad": () => [null, null]
    });
}

defineOp({
    "name": "logicalNot",
    "inputs": ["x"],
    "elementwise": true,
    "shape": ([x]) => x,
    "dtype": logicalOf("logicalNot"),
    "grad": () => [null]
});

// True where x is NaN, and where it is finite (neither NaN nor infinite): an integer or a bool is
// never NaN and always finite.
for (const name of ["isNaN", "isFinite"]) {
    defineOp({
        name,
        "inputs": ["x"],
        "elementwise": true,
        "shape": ([x]) => x,
        "dtype": () => "bool",
        "grad": () => [null]
    });
}
