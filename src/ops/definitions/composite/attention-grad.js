// attentionGrad: the gradients of attention's query, key and value (attention.js), as one op,
// which computes the weights again instead of keeping them: a kernel finds each weight from its
// score, and the gradient of a score as w (g . v - g . o), without a sum over the positions
// (softmax's rule: the sum over the positions of w g . v is g . o). One op for all three, so that
// a kernel that computes the weights once (the CPU's) does so once; the GPU's runs passes. Its
// result holds each sample's three gradients one after the other, flattened, which attention's
// gradient rule cuts apart.

import { formatShape, sameShape, sizeOf } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { allowedOf, attentionDType, attentionSizes, maskedScores, takesSequences } from "./attention.js";

// How many numbers of a sample each gradient takes in attentionGrad's result: the query's, the
// key's and the value's, in that order.
export function gradientSizes(query, key, value) {
    return [query, key, value].map((shape) => sizeOf(shape.slice(1)));
}

defineOp({
    "name": "attentionGrad",
    "inputs": ["query", "key", "value", "mask", "output", "gradient"],
    "attrs": { "causal": { "type": "bool", "default": false } },
    "args": ["causal"],
    "shape": ([query, key, value, mask, output, gradient]) => {
        const { batch, steps, heads, valueDim } = attentionSizes("attentionGrad", query, key, value, mask);
        for (const [name, shape] of [["output", output], ["gradient", gradient]]) {
            if (!sameShape(shape, [batch, steps, heads, valueDim])) {
                throw new RangeError(`attentionGrad: the ${name} must be ${formatShape([batch, steps, heads, valueDim])}, but it is ${formatShape(shape)}.`);
            }
        }
        return [batch, gradientSizes(query, key, value).reduce((a, b) => a + b)];
    },
    "dtype": ([query, key, value, mask, output, gradient]) => {
        attentionDType("attentionGrad", query, key, value, mask);
        attentionDType("attentionGrad", query, output, gradient, mask);
        return query;
    },
    "kernelInputs": ([query, key, value, mask, output, gradient], result, shapes) => takesSequences([query, key, value, output, gradient], mask, result, shapes),
    "decompose": (ops, [query, key, value, mask, output, gradient], { causal }) => {
        const allowed = allowedOf(ops, query, key, mask, causal);
        const perHead = (x, axes = [0, 2, 1, 3]) => ops.transpose(x, axes);
        // The weights again, [batch, heads, steps, positions].
        const weights = ops.softmax(maskedScores(ops, query, key, allowed));
        const steps = perHead(gradient);
        // The gradient of the scores: w (g . v - g . o), and 0 where a pair is hidden.
        const dot = perHead(ops.reduceSum(ops.mul(gradient, output), [3], true));
        const products = ops.matmul(steps, perHead(value, [0, 2, 3, 1]));
        let scores = ops.mul(weights, ops.sub(products, dot));
        scores = allowed ? ops.select(allowed, scores, 0) : scores;
        const gradients = [
            ops.matmul(scores, perHead(key)),
            ops.matmul(perHead(scores, [0, 1, 3, 2]), perHead(query)),
            ops.matmul(perHead(weights, [0, 1, 3, 2]), steps)
        ].map((each) => {
            const flat = ops.reshape(perHead(each), [each.shape[0], -1]);
            return flat.dtype === query.dtype ? flat : ops.cast(flat, query.dtype);
        });
        return ops.concat(gradients, 1);
    }
});
