// generate()'s choice (src/model/generation/sampling.js) against the function it replaced, which
// sorted the whole row with a comparison function (copied below as it was before step 2 of
// docs/plans/done/2026-12-30-beam-search.md): the same token for every option and seed, on rows made to
// tie, with -0 beside +0, infinities, every probability 0, float32s and float64s; and the same
// errors for a NaN score and a probability below 0.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Random } from "../../../src/core/random.js";
import { sampleToken, samplingOptions } from "../../../src/model/generation/sampling.js";

// The function before, as it was.
function sortedToken(values, start, count, { temperature, topK, topP, scores }, random) {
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

const random = new Random(7, "sampling-test");

// Rows of `count` scores of a kind: logits with ties and edges, or probabilities.
const KINDS = {
    "logits": (count) => Array.from({ "length": count }, () => [1.5, -0, 0, 2, -3][random.below(5)] + (random.below(2) === 0 ? 0 : random.normal())),
    "ties": (count) => Array.from({ "length": count }, () => random.below(3)),
    "infinite": (count) => Array.from({ "length": count }, (_, token) => (token % 7 === 3 ? Infinity : random.normal() * 3)),
    "minus infinity": (count) => Array.from({ "length": count }, (_, token) => (token % 2 === 0 ? -Infinity : random.normal())),
    "all minus infinity": (count) => new Array(count).fill(-Infinity),
    "wide": (count) => Array.from({ "length": count }, () => random.normal() * 800),
    "probabilities": (count) => Array.from({ "length": count }, () => (random.below(4) === 0 ? 0 : random.uniform())),
    "probabilities with -0": (count) => Array.from({ "length": count }, (_, token) => (token % 3 === 0 ? -0 : random.below(3) / 4)),
    "zero probabilities": (count) => new Array(count).fill(0),
    "infinite probabilities": (count) => Array.from({ "length": count }, (_, token) => (token % 5 === 1 ? Infinity : random.uniform()))
};

const OPTIONS = [];
for (const temperature of [0, 0.25, 1, 3]) {
    for (const topK of [0, 1, 2, 5, 40, 63, 64, 100]) {
        for (const topP of [1, 0.9, 0.5, 1e-9]) {
            OPTIONS.push({ temperature, topK, topP });
        }
    }
}

test("sampleToken() draws the token that the sort of the whole row drew, for every option and seed", () => {
    for (const [kind, make] of Object.entries(KINDS)) {
        const scores = kind.includes("probabilities") ? "probabilities" : "logits";
        for (const Values of [Float32Array, Float64Array]) {
            // Two sequences of 64 tokens, the second compared from its start.
            const values = Values.from([...make(64), ...make(64)]);
            for (const options of OPTIONS) {
                const checked = samplingOptions({ ...options, scores, "seed": 1 + random.below(1000) });
                const [mine, theirs] = [new Random(checked.seed, "generate"), new Random(checked.seed, "generate")];
                for (let draw = 0; draw < 8; draw++) {
                    const start = 64 * (draw % 2);
                    const expected = sortedToken(values, start, 64, checked, theirs);
                    assert.equal(sampleToken(values, start, 64, checked, mine), expected, `${kind}, ${Values.name}, ${JSON.stringify(options)}, draw ${draw}`);
                }
            }
        }
    }
});

test("sampleToken() on a row of GPT-2's vocabulary: the radix sort's order and the heap's give the old tokens", () => {
    const values = Float32Array.from({ "length": 50257 }, () => Math.round(random.normal() * 400) / 100);
    for (const options of [{ "topK": 50 }, { "topK": 0 }, { "topK": 0, "topP": 0.9, "temperature": 0.8 }, { "temperature": 0 }, { "topK": 10000 }]) {
        const checked = samplingOptions({ ...options, "seed": 3 });
        const [mine, theirs] = [new Random(3, "generate"), new Random(3, "generate")];
        for (let draw = 0; draw < 20; draw++) {
            assert.equal(sampleToken(values, 0, values.length, checked, mine), sortedToken(values, 0, values.length, checked, theirs), `${JSON.stringify(options)}, draw ${draw}`);
        }
    }
});

test("sampleToken() fails as before on a NaN score, and on a probability below 0 or NaN, naming the first such token", () => {
    const cases = [
        [[1, 2, NaN, 4, NaN], "logits"],
        [[NaN, 1], "logits"],
        [[0.5, 0.2, -0.1, NaN], "probabilities"],
        [[0.5, NaN, -0.1], "probabilities"]
    ];
    for (const [row, scores] of cases) {
        for (const temperature of [0, 1]) {
            const checked = samplingOptions({ scores, temperature, "topK": 2 });
            const values = Float32Array.from(row);
            let expected;
            assert.throws(() => sortedToken(values, 0, row.length, checked, new Random(0, "generate")), (error) => {
                expected = error;
                return true;
            });
            assert.throws(() => sampleToken(values, 0, row.length, checked, new Random(0, "generate")), (error) => error instanceof RangeError && error.message === expected.message);
        }
    }
});
