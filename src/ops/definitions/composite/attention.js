// attention: for every step of a query sequence and every head, softmax over the positions of
// query . key, which weighs the values. One op, so that a kernel can compute it without the
// scores and weights of every pair of step and position, whose memory grows with the square of
// a sequence's length (as FlashAttention does). Its gradient comes from one more op
// (attention-grad.js), which computes the weights again. The sequences keep the layout that a
// Dense projection reshaped gives them, [batch, length, heads, size]: no transposes go in or come
// out. MultiHeadAttention is made of it, where it pays (fusesWell()).

import { getDType, promote, sameDType } from "../../../core/dtype/index.js";
import { isBatch } from "../../../core/graph/batch.js";
import { broadcastsTo, formatShape, sizeOf } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { inDType, productGradient } from "../rules.js";

// What a hidden score becomes: so far below any real score that softmax gives it a weight of 0.
// Finite, because a GPU may assume that its arithmetic sees no infinities. A step whose every
// score is hidden gets equal scores, so equal weights: finite, where -Infinity would give NaN.
export const MASKED = -1e9;

// The dtype the scores are calculated in: the inputs', or float32 for a float that cannot hold
// MASKED (float16, packed floats), as a plain number next to them makes it.
const scoresDType = (dtype) => promote(dtype, "float32");

/**
 * Checks the shapes of attention's inputs: query [batch, steps, heads, keyDim], key [batch,
 * positions, heads, keyDim], value [batch, positions, heads, valueDim], and a mask that
 * broadcasts to the scores, [batch, heads, steps, positions]. Returns the sizes.
 */
export function attentionSizes(op, query, key, value, mask) {
    for (const [name, shape] of [["query", query], ["key", key], ["value", value]]) {
        if (shape.length !== 4 || shape.slice(1).some(isBatch)) {
            throw new RangeError(`${op}: the ${name} must be [batch, length, heads, size], but it is ${formatShape(shape)}.`);
        }
    }
    const [batch, steps, heads, keyDim] = query;
    const [, positions, , valueDim] = value;
    if (key[0] !== batch || value[0] !== batch || key[1] !== positions || key[2] !== heads || value[2] !== heads || key[3] !== keyDim) {
        throw new RangeError(`${op}: the query ${formatShape(query)}, key ${formatShape(key)} and value ${formatShape(value)} do not fit together: one batch and one number of heads for all, one size for the query and the key, one length for the key and the value.`);
    }
    const scores = [batch, heads, steps, positions];
    if (!broadcastsTo(mask, scores)) {
        throw new RangeError(`${op}: the mask, ${formatShape(mask)}, does not broadcast to the scores [batch, heads, steps, positions], ${formatShape(scores)}.`);
    }
    return { batch, steps, positions, heads, keyDim, valueDim };
}

// Checks the dtypes of attention's inputs: the sequences of one float dtype, a mask of bools.
export function attentionDType(op, query, key, value, mask) {
    if (getDType(query).kind !== "float" || !sameDType(key, query) || !sameDType(value, query)) {
        throw new TypeError(`${op} takes a query, key and value of one float dtype, but got ${query}, ${key} and ${value}.`);
    }
    if (mask !== "bool") {
        throw new TypeError(`${op} takes a mask of bools, but it is ${mask}.`);
    }
    return query;
}

// Which pairs of step and position the causal mask keeps: step t sees positions 0 to t, as
// Keras's use_causal_mask, also where the sequences differ in length.
function causalPairs(steps, positions) {
    return Array.from({ "length": steps * positions }, (_, index) => (index % positions <= Math.floor(index / positions) ? 1 : 0));
}

/**
 * Which pairs of step and position may be looked at, as bools that broadcast to the scores
 * [batch, heads, steps, positions]: those that `mask` (or null) and the causal mask both allow,
 * or null where neither hides anything.
 */
export function allowedPairs(ops, mask, causal, steps, positions) {
    if (!causal) {
        return mask;
    }
    const pairs = ops.constant(causalPairs(steps, positions), [steps, positions], "bool");
    // The smaller of two bools is their "and".
    return mask ? ops.minimum(mask, pairs) : pairs;
}

/**
 * The scores of every head, step and position, [batch, heads, steps, positions]: query . key,
 * and MASKED where `allowed` (see allowedPairs(), or null) is false. In scoresDType().
 */
function maskedScores(ops, query, key, allowed) {
    const scores = ops.matmul(ops.transpose(query, [0, 2, 1, 3]), ops.transpose(key, [0, 2, 3, 1]));
    return allowed ? ops.select(allowed, scores, ops.constant(MASKED, [], scoresDType(scores.dtype))) : scores;
}

// The weights of every head, step and position: softmax of the masked scores over the positions.
export const attentionWeights = (ops, query, key, allowed) => ops.softmax(maskedScores(ops, query, key, allowed));

// What attention's mask and causal mask allow, for its decompositions (see allowedPairs()).
export const allowedOf = (ops, query, key, mask, causal) => allowedPairs(ops, mask, causal, query.shape[1], key.shape[1]);

// The weights [batch, heads, steps, positions] times the values, as [batch, steps, heads,
// valueDim] of `dtype`.
export function mixedValues(ops, weights, value, dtype) {
    const mixed = ops.transpose(ops.matmul(weights, ops.transpose(value, [0, 2, 1, 3])), [0, 2, 1, 3]);
    return inDType(ops, mixed, dtype);
}

/**
 * True where attention of a dtype and of sequences of these shapes (query, key, value) is one op
 * with kernels of its own and a gradient of its own: float32 or float64, and heads of up to 32
 * numbers, or up to 64 where the weights of a head, steps x positions of them, are many (2^20 or
 * more), and the memory they take is what costs (elsewhere its decomposition runs faster on a GPU:
 * those kernels keep a row of a head in an invocation's registers, which a wide head fills); or
 * float16 and bfloat16 with heads of a multiple of 16 numbers, up to 64, which the GPUs' matrix
 * units take (backend/vulkan/kernels/attention-matrices.js). Elsewhere it is its decomposition,
 * forward and backward.
 */
export function fusesWell(dtype, [, steps, , keyDim], [, positions], [, , , valueDim]) {
    const widest = Math.max(keyDim, valueDim);
    if (dtype === "float16" || dtype === "bfloat16") {
        return positions > 0 && keyDim % 16 === 0 && valueDim % 16 === 0 && widest <= 64;
    }
    return (dtype === "float32" || dtype === "float64") && positions > 0
        && (widest <= 32 || (widest <= 64 && steps * positions >= 2 ** 20));
}

// What the kernels take: the sequences in the result's dtype, the mask of bools, and query, key
// and value (the first three shapes) where attention fuses well.
export function takesSequences(dtypes, mask, output, [query, key, value]) {
    return dtypes.every((dtype) => dtype === output) && mask === "bool" && fusesWell(output, query, key, value);
}

defineOp({
    "name": "attention",
    "inputs": ["query", "key", "value", "mask"],
    "attrs": { "causal": { "type": "bool", "default": false } },
    "args": ["causal"],
    "shape": ([query, key, value, mask]) => {
        const { batch, steps, heads, valueDim } = attentionSizes("attention", query, key, value, mask);
        return [batch, steps, heads, valueDim];
    },
    "dtype": ([query, key, value, mask]) => attentionDType("attention", query, key, value, mask),
    "kernelInputs": ([query, key, value, mask], output, shapes) => takesSequences([query, key, value], mask, output, shapes),
    "decompose": (ops, [query, key, value, mask], { causal }) => mixedValues(ops, attentionWeights(ops, query, key, allowedOf(ops, query, key, mask, causal)), value, query.dtype),
    // From the inputs, the result and its gradient, all three gradients in one op, cut apart; of
    // 16-bit sequences, the gradient rounded to their dtype, as a product's (productGradient()).
    // Where attention does not fuse well, through the decomposition (null).
    "grad": (ops, [query, key, value, mask], [output], [gradient], { causal }) => (fusesWell(query.dtype, query.shape, key.shape, value.shape)
        ? [...cutGradients(ops, ops.attentionGrad(query, key, value, mask, output, productGradient(ops, gradient, output), causal), query, key, value), null]
        : null)
});

// How many numbers of a sample each gradient takes in attentionGrad's result: the query's, the
// key's and the value's, in that order.
export function gradientSizes(query, key, value) {
    return [query, key, value].map((shape) => sizeOf(shape.slice(1)));
}

// The gradients of the query, the key and the value, cut apart from `all`, the result of
// attentionGrad or attentionDropoutGrad.
export function cutGradients(ops, all, query, key, value) {
    const sizes = gradientSizes(query.shape, key.shape, value.shape);
    let start = 0;
    return [query, key, value].map((input, index) => {
        const part = ops.reshape(ops.slice(all, 1, start, sizes[index]), input.shape);
        start += sizes[index];
        return part;
    });
}

/**
 * Where dropout of `rate` drops the weights [batch, heads, steps, positions] of attentionDropout
 * (attention-dropout.js), as bools: where a draw of randomUniform of the step, the seed and the
 * stream, one for each weight, is below the rate, as the Dropout layer draws (dropValues() of
 * layers/dropout.js).
 */
export const droppedPairs = (ops, weights, { step, rate, seed, stream }) => ops.greater(rate, ops.randomUniform(step, weights.shape, seed, stream));

// x where dropout keeps a pair, scaled by 1 / (1 - rate), and 0 where it drops one (`dropped`).
export const keptPairs = (ops, x, dropped, rate) => ops.select(dropped, 0, ops.mul(x, 1 / (1 - rate)));
