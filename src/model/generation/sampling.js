// Choosing the next token from a model's scores, on the host (see "Text generation" in
// docs/plans/done/2026-12-10-training-essentials.md): with temperature 0 the best one; else one drawn
// from the softmax of the scores divided by the temperature, among the `topK` best (0: all) and
// the fewest best whose probabilities add up to `topP`. Draws come from a Random (core/random.js),
// so that a seed gives the same text every time.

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

/**
 * The token chosen from `values` (the scores of one sequence, from `start` on, `count` of them)
 * with `options` (samplingOptions()) and `random`, a Random. Where the best score is infinite (an
 * overflowed logit, or every probability 0), the choice is among the tokens that have it; a score
 * of NaN is an error, since no order of the tokens holds with it.
 */
export function sampleToken(values, start, count, { temperature, topK, topP, scores }, random) {
    // Log-probabilities up to a constant, in float64.
    const logits = new Float64Array(count);
    for (let token = 0; token < count; token++) {
        const value = values[start + token];
        logits[token] = scores === "probabilities" ? Math.log(value) : value;
        if (Number.isNaN(logits[token])) {
            throw new RangeError(`generate(): the model's score of token ${token} is NaN${scores === "probabilities" ? " (a probability below 0, or NaN)" : ""}.`);
        }
    }
    const highest = logits.reduce((most, logit) => Math.max(most, logit), -Infinity);
    if (!Number.isFinite(highest)) {
        // Differences from an infinite score are NaN: the tokens that have it are equally likely.
        logits.forEach((logit, token) => {
            logits[token] = logit === highest ? 0 : -Infinity;
        });
    }
    if (temperature === 0) {
        let best = 0;
        for (let token = 1; token < count; token++) {
            if (logits[token] > logits[best]) {
                best = token;
            }
        }
        return best;
    }
    // The candidates, best first (ties by token), then those of topK and topP.
    const order = Array.from({ "length": count }, (_, token) => token).sort((a, b) => logits[b] - logits[a] || a - b);
    const kept = topK > 0 ? order.slice(0, topK) : order;
    const top = logits[kept[0]];
    const weights = kept.map((token) => Math.exp((logits[token] - top) / temperature));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    let cut = kept.length;
    if (topP < 1) {
        let sum = 0;
        cut = kept.findIndex((_, index) => (sum += weights[index] / total) >= topP) + 1 || kept.length;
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
