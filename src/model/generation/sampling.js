// Choosing the next token from a model's scores, on the host (see "Text generation" in
// docs/plans/done/2026-12-10-training-essentials.md): with temperature 0 the best one; else one drawn
// from the softmax of the scores divided by the temperature, among the `topK` best (0: all) and
// the fewest best whose probabilities add up to `topP`. Draws come from a Random (core/random.js),
// so that a seed gives the same text every time. The candidates' order comes from core/order.js
// (docs/plans/done/2026-12-30-beam-search.md, step 2).

import { bestOf, orderOf, topOf } from "../../core/order.js";
import { requireSeed } from "../../core/random.js";

/**
 * The sampling options of generate(), checked, with their defaults: { temperature, topK, topP,
 * seed, scores }. `scores` says what the model gives: "logits" (the default) or "probabilities".
 */
export function samplingOptions({ temperature = 1, topK = 0, topP = 1, seed = 0, scores = "logits" }) {
    if (typeof temperature !== "number" || !(temperature >= 0) || !Number.isFinite(temperature)) {
        throw new TypeError("generate(): \"temperature\" must be a number from 0 up (0 takes the best token).");
    }
    if (!Number.isInteger(topK) || topK < 0) {
        throw new TypeError("generate(): \"topK\" must be an integer from 0 up (0: every token).");
    }
    if (typeof topP !== "number" || !(topP > 0 && topP <= 1)) {
        throw new TypeError("generate(): \"topP\" must be a number above 0 and at most 1.");
    }
    if (scores !== "logits" && scores !== "probabilities") {
        throw new TypeError("generate(): \"scores\" must be \"logits\" or \"probabilities\".");
    }
    return { temperature, topK, topP, "seed": requireSeed(seed, "generate(): \"seed\""), scores };
}

/**
 * True if `tokens` is what a prompt or a decoder's feed takes as one sequence: an array or typed
 * array of whole numbers, not empty.
 */
export const isTokens = (tokens) => (Array.isArray(tokens) || ArrayBuffer.isView(tokens)) && tokens.length > 0 && Array.prototype.every.call(tokens, Number.isInteger);

// A k of topK past which the whole row's order costs less than a heap of the k best.
const HEAPED = 1 / 8;

/**
 * The token chosen from `values` (the scores of one sequence, from `start` on, `count` of them)
 * with `options` (samplingOptions()) and `random`, a Random. Where the best score is infinite (an
 * overflowed logit, or every probability 0), the choice is among the tokens that have it; a score
 * of NaN is an error, since no order of the tokens holds with it.
 *
 * The candidates come best first, ties by token (core/order.js): with temperature 0 the best by a
 * scan, with topK the k best by a heap, else every token by a radix sort. That is the order a sort
 * of the whole row gave, and the draw's arithmetic is the same on it, so a seed writes what it
 * wrote. Probabilities that are float32s are ordered as they are, which is their logarithms'
 * order; others by their logarithms, which can tie where two float64s do not.
 */
export function sampleToken(values, start, count, { temperature, topK, topP, scores }, random) {
    const probabilities = scores === "probabilities";
    for (let token = 0; token < count; token++) {
        const value = values[start + token];
        if (probabilities ? !(value >= 0) : value !== value) {
            throw new RangeError(`generate(): the model's score of token ${token} is NaN${probabilities ? " (a probability below 0, or NaN)" : ""}.`);
        }
    }
    // The row ordered, from `first` on, and the log-probability (up to a constant) of a token.
    let row = values;
    let first = start;
    let logitOf = (token) => values[start + token];
    if (probabilities && values instanceof Float32Array) {
        logitOf = (token) => Math.log(values[start + token]);
    } else if (probabilities) {
        row = Float64Array.from({ "length": count }, (_, token) => Math.log(values[start + token]));
        first = 0;
        logitOf = (token) => row[token];
    }
    if (temperature === 0) {
        return bestOf(row, first, count);
    }
    const kept = topK > 0 && topK < count * HEAPED ? topOf(row, first, count, topK, true) : orderOf(row, first, count, true).subarray(0, topK > 0 ? topK : count);
    // In float64; the first is the highest of the row.
    const logits = Float64Array.from(kept, logitOf);
    if (!Number.isFinite(logits[0])) {
        // Differences from an infinite score are NaN: the tokens that have it are equally likely,
        // the others never drawn (they follow them, and random.uniform() is below 1).
        const highest = logits[0];
        logits.forEach((logit, index) => {
            logits[index] = logit === highest ? 0 : -Infinity;
        });
    }
    const top = logits[0];
    const weights = Array.from(logits, (logit) => Math.exp((logit - top) / temperature));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    let cut = kept.length;
    if (topP < 1) {
        let sum = 0;
        cut = weights.findIndex((weight) => (sum += weight / total) >= topP) + 1 || kept.length;
    }
    const mass = weights.slice(0, cut).reduce((sum, weight) => sum + weight, 0);
    let left = random.uniform() * mass;
    for (let index = 0; index < cut - 1; index++) {
        left -= weights[index];
        if (left < 0) {
            return kept[index];
        }
    }
    return kept[cut - 1];
}
