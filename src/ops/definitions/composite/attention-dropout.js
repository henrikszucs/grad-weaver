// attentionDropout: attention (attention.js) with dropout on its weights, as a training pass of
// the attention layers with `dropout` makes it: each weight is dropped (0) where a draw of
// randomUniform, one for each weight, is below the rate, and the others are scaled by
// 1 / (1 - rate). One op, so that a kernel draws the numbers as it needs them, keeping neither
// them nor the weights, as attention's do. Its gradient comes from attentionDropoutGrad, which
// computes the weights and the draws again: with dropout, a score's gradient is still
// w (d - g . o) (see gradientParts() in attention-grad.js), without a sum over the positions.

import { requireSeed } from "../../../core/random.js";
import { defineOp } from "../../registry.js";
import { requireStep, requireStepDType } from "../random.js";
import { allowedOf, attentionDType, attentionSizes, attentionWeights, cutGradients, droppedPairs, fusesWell, keptPairs, mixedValues, takesSequences } from "./attention.js";
import { gradDType, gradientParts, gradShape } from "./attention-grad.js";

// The attributes of both ops: attention's causal mask, and the dropout's rate and the seed and
// stream of its draws (as randomUniform's).
const ATTRS = {
    "causal": { "type": "bool", "default": false },
    "rate": { "type": "number" },
    "seed": { "type": "int", "default": 0 },
    "stream": { "type": "string", "default": "" }
};
const ARGS = ["causal", "rate", "seed", "stream"];

// Checks the step (a scalar), the rate (from 0 up to, but not including, 1) and the seed of `op`.
function checkDropout(op, step, { rate, seed }) {
    requireStep(op, step);
    if (!(rate >= 0 && rate < 1)) {
        throw new RangeError(`${op}: the rate must be from 0 up to, but not including, 1, but it is ${rate}.`);
    }
    requireSeed(seed, `The seed of ${op}`);
}

defineOp({
    "name": "attentionDropout",
    "inputs": ["query", "key", "value", "mask", "step"],
    "attrs": ATTRS,
    "args": ARGS,
    "shape": ([query, key, value, mask, step], attrs) => {
        checkDropout("attentionDropout", step, attrs);
        const { batch, steps, heads, valueDim } = attentionSizes("attentionDropout", query, key, value, mask);
        return [batch, steps, heads, valueDim];
    },
    "dtype": ([query, key, value, mask, step]) => {
        requireStepDType("attentionDropout", step);
        return attentionDType("attentionDropout", query, key, value, mask);
    },
    "kernelInputs": ([query, key, value, mask], output, shapes) => takesSequences([query, key, value], mask, output, shapes, fusesWell),
    "decompose": (ops, [query, key, value, mask, step], { causal, rate, seed, stream }) => {
        const weights = attentionWeights(ops, query, key, allowedOf(ops, query, key, mask, causal));
        const dropped = droppedPairs(ops, weights, { step, rate, seed, stream });
        return mixedValues(ops, keptPairs(ops, weights, dropped, rate), value, query.dtype);
    },
    // As attention's: all three gradients in one op, cut apart; where fusesWell() does not hold,
    // through the decomposition (null): the rule of the GPUs' row kernels, their only kernels of
    // dropout (no tiled one takes it).
    "grad": (ops, [query, key, value, mask, step], [output], [gradient], { causal, rate, seed, stream }) => (fusesWell(query.dtype, query.shape, key.shape, value.shape)
        ? [...cutGradients(ops, ops.attentionDropoutGrad(query, key, value, mask, step, output, gradient, causal, rate, seed, stream), query, key, value), null, null]
        : null)
});

defineOp({
    "name": "attentionDropoutGrad",
    "inputs": ["query", "key", "value", "mask", "step", "output", "gradient"],
    "attrs": ATTRS,
    "args": ARGS,
    "shape": ([query, key, value, mask, step, output, gradient], attrs) => {
        checkDropout("attentionDropoutGrad", step, attrs);
        return gradShape("attentionDropoutGrad", [query, key, value, mask, output, gradient]);
    },
    "dtype": ([query, key, value, mask, step, output, gradient]) => {
        requireStepDType("attentionDropoutGrad", step);
        return gradDType("attentionDropoutGrad", [query, key, value, mask, output, gradient]);
    },
    "kernelInputs": ([query, key, value, mask, , output, gradient], result, shapes) => takesSequences([query, key, value, output, gradient], mask, result, shapes, fusesWell),
    "decompose": (ops, [query, key, value, mask, step, output, gradient], { causal, rate, seed, stream }) => gradientParts(ops, [query, key, value, mask, output, gradient], causal, { step, rate, seed, stream })
});
