// classValue: the value of the class that each target names, along the last axis of `values`
// [..., classes], targets [...]: what the losses of classes pick (losses/classes.js). Composite:
// every other class's value set to 0, by an exact comparison of the targets with the class
// numbers, and the row added up, so that a target that names no class (outside 0 to classes - 1)
// gives 0. A GPU reads the one value instead (shaders/gather.js), where the decomposition's
// two passes over GPT-2's scores of 50,257 classes, the zeros written out and then added up, took
// 2.7 ms of its training step. Without a gradient rule: its decomposition's, the incoming gradient
// at the named class and 0 elsewhere, element-wise.

import { getDType } from "../../../core/dtype/index.js";
import { formatShape, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { arithmeticOf, inDType } from "../rules.js";

defineOp({
    "name": "classValue",
    "inputs": ["values", "targets"],
    "shape": ([values, targets]) => {
        if (values.length === 0 || !sameShape(values.slice(0, -1), targets)) {
            throw new TypeError(`classValue takes values [..., classes] and targets of their shape without the classes, not ${formatShape(values)} and ${formatShape(targets)}.`);
        }
        return targets;
    },
    "dtype": ([values]) => arithmeticOf([values]),
    // Its kernels take values of the result's dtype and integer targets.
    "kernelInputs": ([values, targets], output) => values === output && getDType(targets).kind === "int",
    "decompose": (ops, [values, targets]) => {
        const classes = values.shape.at(-1);
        const numbers = ops.constant(Int32Array.from({ "length": classes }, (_, index) => index), [classes], "int32");
        const named = ops.reshape(targets, [...targets.shape, 1]);
        // True at every class but the named one: either is greater, compared exactly, as
        // differsFrom() of layers/mask.js compares.
        const others = ops.maximum(ops.greater(numbers, named), ops.greater(named, numbers));
        // Next to a packed float the 0 is float32, and so is the sum: one value of the dtype and
        // zeros, exact in it again.
        return inDType(ops, ops.reduceSum(ops.select(others, 0, values), [-1]), arithmeticOf([values.dtype]));
    }
});
