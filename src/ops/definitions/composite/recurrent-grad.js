// lstmGrad and gruGrad: the gradient of what is sequential in lstm and gru (recurrent.js), as an op
// of its own, so that a GPU can walk a sequence's steps back inside one dispatch, each state's
// gradient from the output's and the next step's. From the op's inputs, its result and the
// result's gradient: the gradient of `projected`, the input's part of every gate, [batch, steps,
// gates * units], which is every gate's sum's; and a GRU's of the state's part of every gate too,
// after it (which the reset gate scales, so that it differs), from which its op's gradient rule
// makes the recurrent kernel's and the recurrent bias's. Its decomposition is what autodiff makes
// of the op's decomposition, emitted again (as maxPoolGrad's): the cells' gradients step after step
// from the last, those of the layer unrolled, bit for bit; a step that lowers the op and its
// gradient both merges the cells emitted again with the forward pass's, one instruction for both.

import { gradientsThrough } from "../../../core/compiler/autodiff.js";
import { getDType } from "../../../core/dtype/index.js";
import { formatShape, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { inDType } from "../rules.js";
import { CELLS, gruSequence, lstmSequence, SEQUENCE_ARGS, SEQUENCE_ATTRS, sequenceDType, sequenceSizes, takesValues } from "./recurrent.js";

// The dtype a gradient of values of `dtype` is kept in: the float a packed one widens to
// (bfloat16's float32), as autodiff keeps it.
function gradientDType(dtype) {
    const found = getDType(dtype);
    return found.packed ? found.widen : found.name;
}

/**
 * The shape of `op`'s result (of `cell`), [batch, steps, gates * units, times `parts`], from
 * those of its inputs: the op's, then its result and the result's gradient.
 */
function gradShape(op, cell, inputs, attrs, parts) {
    const { batch, steps, units, width } = sequenceSizes(op, cell, inputs, attrs);
    const expected = [batch, steps, CELLS[cell].states * units];
    for (const name of ["result", "gradient"]) {
        if (!sameShape(inputs[name], expected)) {
            throw new RangeError(`${op}: the ${name} must be ${formatShape(expected)}, as the op's result, but it is ${formatShape(inputs[name])}.`);
        }
    }
    return [batch, steps, parts * width];
}

// The dtype of `op`'s result: the values' gradient's, from a gradient of their dtype or of that.
function gradDType(op, inputs, attrs) {
    const dtype = sequenceDType(op, inputs, attrs);
    const kept = gradientDType(dtype);
    if (getDType(inputs.gradient).name !== dtype && getDType(inputs.gradient).name !== kept) {
        throw new TypeError(`${op} takes a gradient of ${dtype}${kept === dtype ? "" : ` or ${kept}`}, as its values, but it is ${inputs.gradient}.`);
    }
    return kept;
}

defineOp({
    "name": "lstmGrad",
    "inputs": ["projected", "recurrent", "mask", "result", "gradient"],
    "attrs": SEQUENCE_ATTRS,
    "args": SEQUENCE_ARGS,
    "shape": ([projected, recurrent, mask, result, gradient], attrs) => gradShape("lstmGrad", "lstm", { projected, recurrent, mask, result, gradient }, attrs, 1),
    "dtype": ([projected, recurrent, mask, result, gradient], attrs) => gradDType("lstmGrad", { projected, recurrent, mask, result, gradient }, attrs),
    "kernelInputs": (dtypes, output) => takesValues(dtypes, output, 2),
    // The result is the op's, emitted again, which a kernel takes instead.
    "decompose": (ops, [projected, recurrent, mask, , gradient], attrs) => {
        const start = projected.graph.nodes.length;
        const result = lstmSequence(ops, [projected, recurrent, mask], attrs);
        const [gates] = gradientsThrough(projected.graph, ops, start, [[result, gradient]], [projected]);
        return gates;
    }
});

defineOp({
    "name": "gruGrad",
    "inputs": ["projected", "recurrent", "recurrentBias", "mask", "result", "gradient"],
    "attrs": SEQUENCE_ATTRS,
    "args": SEQUENCE_ARGS,
    "shape": ([projected, recurrent, bias, mask, result, gradient], attrs) => gradShape("gruGrad", "gru", { projected, recurrent, bias, mask, result, gradient }, attrs, 2),
    "dtype": ([projected, recurrent, bias, mask, result, gradient], attrs) => gradDType("gruGrad", { projected, recurrent, bias, mask, result, gradient }, attrs),
    "kernelInputs": (dtypes, output) => takesValues(dtypes, output, 3),
    // The gradient of each step's state part of every gate joins the input's part's, in its dtype.
    "decompose": (ops, [projected, recurrent, bias, mask, , gradient], attrs) => {
        const graph = projected.graph;
        const start = graph.nodes.length;
        const inners = [];
        const result = gruSequence(ops, [projected, recurrent, bias, mask], attrs, inners);
        const [gates, ...each] = gradientsThrough(graph, ops, start, [[result, gradient]], [projected, ...inners]);
        const [batch, , width] = projected.shape;
        const steps = each.map((inner) => ops.reshape(inDType(ops, inner, gates.dtype), [batch, 1, width]));
        return ops.concat([gates, steps.length === 1 ? steps[0] : ops.concat(steps, 1)], 2);
    }
});
