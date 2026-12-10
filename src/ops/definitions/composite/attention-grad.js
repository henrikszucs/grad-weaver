// attentionGrad: the gradients of attention's query, key and value (attention.js), as one op,
// which computes the weights again instead of keeping them: a kernel finds each weight from its
// score, and the gradient of a score as w (g . v - g . o), without a sum over the positions
// (softmax's rule: the sum over the positions of w g . v is g . o). One op for all three, so that
// a kernel that computes the weights once (the CPU's) does so once; the GPU's runs passes. Its
// result holds each sample's three gradients one after the other, flattened, which attention's
// gradient rule cuts apart.

import { formatShape, sameShape, sizeOf } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { inDType } from "../rules.js";
import { allowedOf, attentionDType, attentionSizes, attentionWeights, droppedPairs, gradientSizes, keptPairs, takesSequences } from "./attention.js";

/** The shape of the result of `op` (attentionGrad, attentionDropoutGrad) from those of its sequences and mask. */
export function gradShape(op, [query, key, value, mask, output, gradient]) {
    const { batch, steps, heads, valueDim } = attentionSizes(op, query, key, value, mask);
    for (const [name, shape] of [["output", output], ["gradient", gradient]]) {
        if (!sameShape(shape, [batch, steps, heads, valueDim])) {
            throw new RangeError(`${op}: the ${name} must be ${formatShape([batch, steps, heads, valueDim])}, but it is ${formatShape(shape)}.`);
        }
    }
    return [batch, gradientSizes(query, key, value).reduce((a, b) => a + b)];
}

/** The dtype of the result of `op` (attentionGrad, attentionDropoutGrad) from those of its sequences and mask. */
export function gradDType(op, [query, key, value, mask, output, gradient]) {
    attentionDType(op, query, key, value, mask);
    attentionDType(op, query, output, gradient, mask);
    return query;
}

/**
 * attentionGrad's decomposition; with `dropout` ({ step, rate, seed, stream }), attentionDropoutGrad's
 * (attention-dropout.js), where the weights that multiplied the values are those dropout kept,
 * scaled (P), and the gradient of a score is w (d - g . o), d being g . v where dropout kept the
 * pair, scaled, and 0 where it dropped it: the sum over the positions of w d is g . o still.
 */
export function gradientParts(ops, [query, key, value, mask, output, gradient], causal, dropout = null) {
    const allowed = allowedOf(ops, query, key, mask, causal);
    const perHead = (x, axes = [0, 2, 1, 3]) => ops.transpose(x, axes);
    // The weights again, [batch, heads, steps, positions], and those that multiplied the values.
    const weights = attentionWeights(ops, query, key, allowed);
    const dropped = dropout && droppedPairs(ops, weights, dropout);
    const kept = dropout ? keptPairs(ops, weights, dropped, dropout.rate) : weights;
    const steps = perHead(gradient);
    // The gradient of the scores: w (g . v - g . o), and 0 where a pair is hidden.
    const dot = perHead(ops.reduceSum(ops.mul(gradient, output), [3], true));
    const products = ops.matmul(steps, perHead(value, [0, 2, 3, 1]));
    let scores = ops.mul(weights, ops.sub(dropout ? keptPairs(ops, products, dropped, dropout.rate) : products, dot));
    scores = allowed ? ops.select(allowed, scores, 0) : scores;
    const gradients = [
        ops.matmul(scores, perHead(key)),
        ops.matmul(perHead(scores, [0, 1, 3, 2]), perHead(query)),
        ops.matmul(perHead(kept, [0, 1, 3, 2]), steps)
    ].map((each) => {
        // The size is written out rather than left to a -1, which a batch of 0 leaves open.
        const flat = ops.reshape(perHead(each), [each.shape[0], sizeOf(each.shape.slice(1))]);
        return inDType(ops, flat, query.dtype);
    });
    return ops.concat(gradients, 1);
}

defineOp({
    "name": "attentionGrad",
    "inputs": ["query", "key", "value", "mask", "output", "gradient"],
    "attrs": { "causal": { "type": "bool", "default": false } },
    "args": ["causal"],
    "shape": (shapes) => gradShape("attentionGrad", shapes),
    "dtype": (dtypes) => gradDType("attentionGrad", dtypes),
    "kernelInputs": ([query, key, value, mask, output, gradient], result, shapes) => takesSequences([query, key, value, output, gradient], mask, result, shapes),
    "decompose": (ops, inputs, { causal }) => gradientParts(ops, inputs, causal)
});
