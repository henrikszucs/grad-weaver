// Beam search (generate() with `beams`, step 4 of docs/plans/done/2026-12-30-beam-search.md): on the
// CPU it writes token for token what a plain port of transformers 5.27.1's `_beam_search` writes on
// the same scores, for every kind of model, a translator, scores that are probabilities and a
// model in sections, with stop tokens, length penalties and each way of stopping early; and what
// it refuses.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { generationModel, STEPS, TOKENS, VOCABULARY } from "../../helpers/generation-models.js";
import { SOURCES, TARGETS, translatorModel } from "../../helpers/translator-models.js";

const f = Math.fround;
const NONE = -1e9;

// The `count` best of `scores` by place, best first, ties by place, as torch.topk gives them here.
const topk = (scores, count) => scores.map((_, index) => index).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, count);

/**
 * transformers' `_beam_search` without sampling, written out plainly: the scores of each running
 * beam from a decoder of its own fed its whole sequence as generate() feeds it (the prompt at once,
 * then a token at a time), their log-softmax by a Computation on the CPU, and the books in float32
 * by Math.fround. `held(prompt)` gives feed()'s options with a prompt (a translator's source).
 * Returns each prompt's best finished sequence, without its stop token.
 */
async function transformersBeams(model, prompts, { length, beams, stop = [], lengthPenalty = 1, earlyStopping = false, probabilities = false, held = () => undefined }) {
    const eos = new Set(stop);
    const count = Math.max(2, 1 + eos.size) * beams;
    const logOf = new gw.ops.Computation({ "call": (ops, x) => (probabilities ? ops.log(ops.cast(x, "float32")) : ops.logSoftmax(ops.cast(x, "float32"), -1)) });
    const known = new Map();
    const logProbs = async (prompt, tokens) => {
        const key = `${prompt}:${tokens}`;
        if (!known.has(key)) {
            const decoder = model.decoder();
            let scores = await decoder.feed([prompts[prompt]], held(prompt));
            for (const token of tokens) {
                scores.dispose();
                scores = await decoder.feed([[token]]);
            }
            const logs = await logOf.run([scores]);
            known.set(key, Array.from(await logs.data()));
            [scores, logs].forEach((tensor) => tensor.dispose());
            await decoder.dispose();
        }
        return known.get(key);
    };
    const B = prompts.length;
    let runningSequences = prompts.map(() => Array.from({ "length": beams }, () => []));
    let runningBeamScores = prompts.map(() => Array.from({ "length": beams }, (_, beam) => (beam === 0 ? 0 : NONE)));
    let sequences = prompts.map(() => Array.from({ "length": beams }, () => []));
    let beamScores = prompts.map(() => new Array(beams).fill(NONE));
    let isSentFinished = prompts.map(() => new Array(beams).fill(false));
    let unsatisfied = prompts.map(() => true);
    for (let curLen = 0; ; curLen++) {
        const stepHits = [];
        for (let b = 0; b < B; b++) {
            // b, c. log-probabilities plus the running scores; the top K over beams × tokens.
            const flat = [];
            for (let beam = 0; beam < beams; beam++) {
                const logs = await logProbs(b, runningSequences[b][beam]);
                logs.forEach((value) => flat.push(f(value + runningBeamScores[b][beam])));
            }
            const top = topk(flat, count);
            const topkLogProbs = top.map((index) => flat[index]);
            const topkSequences = top.map((index) => [...runningSequences[b][Math.floor(index / VOCABULARY)], index % VOCABULARY]);
            // d. Which ended: at an end token, or at the length.
            const hits = topkSequences.map((tokens) => eos.has(tokens.at(-1)) || curLen + 1 >= length);
            stepHits.push(...hits);
            // e. The running beams of the next step.
            const runningLogProbs = topkLogProbs.map((value, index) => f(value + (hits[index] ? NONE : -0)));
            const next = topk(runningLogProbs, beams);
            runningSequences[b] = next.map((index) => topkSequences[index]);
            runningBeamScores[b] = next.map((index) => runningLogProbs[index]);
            // f. The finished.
            const penalized = topkLogProbs.map((value) => f(value / f((curLen + 1) ** lengthPenalty)));
            const full = isSentFinished[b].every(Boolean) && earlyStopping === true;
            const justFinished = hits.map((hit, index) => hit && index < beams);
            const offered = penalized.map((value, index) => f(f(f(value + (full ? NONE : -0)) + (unsatisfied[b] ? -0 : NONE)) + (justFinished[index] ? -0 : NONE)));
            const mergedSequences = [...sequences[b], ...topkSequences];
            const mergedScores = [...beamScores[b], ...offered];
            const mergedFinished = [...isSentFinished[b], ...justFinished];
            const kept = topk(mergedScores, beams);
            sequences[b] = kept.map((index) => mergedSequences[index]);
            beamScores[b] = kept.map((index) => mergedScores[index]);
            isSentFinished[b] = kept.map((index) => mergedFinished[index]);
            // g. The early stop's heuristic, after the step.
            const hypothetical = earlyStopping === "never" && lengthPenalty > 0 ? length : curLen + 1;
            const bestPossible = f(runningBeamScores[b][0] / f(hypothetical ** lengthPenalty));
            const worst = Math.min(...beamScores[b]);
            unsatisfied[b] = unsatisfied[b] && isSentFinished[b].some((finished) => bestPossible > (finished ? worst : NONE));
        }
        const improvementPossible = unsatisfied.some(Boolean);
        const existsOpenBeam = !(isSentFinished.flat().every(Boolean) && earlyStopping === true);
        const validContinuations = !stepHits.every(Boolean);
        if (!(improvementPossible && existsOpenBeam && validContinuations)) {
            break;
        }
    }
    return sequences.map(([best]) => {
        const end = best.findIndex((token) => eos.has(token));
        return end === -1 ? best : best.slice(0, end);
    });
}

// The settings that each model writes with.
const SETTINGS = [
    { "length": 5, "beams": 3 },
    { "length": 4, "beams": 2, "stop": [3] },
    { "length": 6, "beams": 4, "stop": [2, 7], "earlyStopping": true },
    { "length": 5, "beams": 3, "stop": [1], "lengthPenalty": 0.5, "earlyStopping": "never" },
    { "length": 5, "beams": 2, "stop": [8], "lengthPenalty": -1.5 },
    { "length": 1, "beams": 5 },
    // Stop tokens that come often, before the length: the search ends where its finished cannot
    // improve, as transformers' heuristic tells.
    { "length": 12, "beams": 2, "stop": [8] },
    { "length": 12, "beams": 3, "stop": [8, 9], "lengthPenalty": 2 },
    { "length": 12, "beams": 2, "stop": [9, 2], "earlyStopping": "never" }
];

for (const kind of ["attention", "grouped", "rotary", "recurrent", "mixed"]) {
    test(`beam search with ${kind} layers writes what transformers' beam search writes on the same scores`, async () => {
        const { tensors } = gw.memory();
        const model = await generationModel(kind);
        for (const prompts of [TOKENS.map((tokens) => tokens.slice(0, 3)), [TOKENS[1].slice(0, 5)]]) {
            for (const settings of SETTINGS) {
                const written = await model.generate(prompts, settings);
                assert.deepEqual(written, await transformersBeams(model, prompts, settings), `${JSON.stringify(settings)} after ${JSON.stringify(prompts)}`);
            }
        }
        await model.dispose();
        assert.equal(gw.memory().tensors, tensors, "tensors left behind");
    });
}

test("beam search past the context, of a translator, and of a model in sections, as transformers' writes", async () => {
    // Past the context of 8: the states start again from the last half of each beam's steps.
    const model = await generationModel("attention");
    const long = [TOKENS[0].slice(0, 5)];
    const settings = { "length": STEPS, "beams": 3 };
    assert.deepEqual(await model.generate(long, settings), await transformersBeams(model, long, settings));
    await model.dispose();

    const translator = await translatorModel();
    const prompts = TARGETS.map((tokens) => tokens.slice(0, 2));
    const held = (prompt) => ({ "inputs": [[SOURCES[prompt]], null] });
    for (const search of [{ "length": 5, "beams": 3 }, { "length": 5, "beams": 2, "stop": [0], "earlyStopping": true }]) {
        const written = await translator.generate(prompts, { ...search, "inputs": [SOURCES, null] });
        assert.deepEqual(written, await transformersBeams(translator, prompts, { ...search, held }), JSON.stringify(search));
    }
    await translator.dispose();

    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "wasm" })];
    const sections = await generationModel("rotary", { "resources": ids, "distribution": { "mode": "sections", "layers": { "embedding": ids[0], "attention": ids[0], "grouped": ids[1] } } });
    const two = TOKENS.map((tokens) => tokens.slice(0, 3));
    assert.deepEqual(await sections.generate(two, { "length": 5, "beams": 3 }), await transformersBeams(sections, two, { "length": 5, "beams": 3 }));
    await sections.dispose();
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});

test("beam search takes the logarithm of scores that are probabilities", async () => {
    const L = gw.layers;
    const input = new L.Input({ "name": "tokens", "shape": [STEPS], "dtype": "int32" });
    const embedded = new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 8 }).connect(input);
    const recurrent = new L.GRU({ "units": 8, "returnSequences": true }).connect(embedded);
    const output = new L.Dense({ "units": VOCABULARY, "activation": "softmax" }).connect(recurrent);
    const model = await gw.model.create({ "inputs": [input], "outputs": [output], "generation": true });
    const prompts = TOKENS.map((tokens) => tokens.slice(0, 3));
    for (const settings of [{ "length": 4, "beams": 3 }, { "length": 5, "beams": 2, "stop": [4] }]) {
        const written = await model.generate(prompts, { ...settings, "scores": "probabilities" });
        assert.deepEqual(written, await transformersBeams(model, prompts, { ...settings, "probabilities": true }));
    }
    await model.dispose();
});

test("beam search refuses what draws, onToken, and options that are not its own; scores of NaN are an error", async () => {
    const model = await generationModel("attention");
    const prompt = TOKENS[0].slice(0, 3);
    for (const name of ["temperature", "topK", "topP", "seed"]) {
        await assert.rejects(model.generate(prompt, { "length": 2, "beams": 2, [name]: name === "topP" ? 0.5 : 1 }), { "name": "TypeError", "message": new RegExp(`"${name}" has no place beside "beams"`) });
    }
    await assert.rejects(model.generate(prompt, { "length": 2, "beams": 2, "onToken": () => {} }), { "name": "TypeError", "message": /"onToken" has no place beside "beams"/ });
    for (const beams of [0, 1.5, "2", -1]) {
        await assert.rejects(model.generate(prompt, { "length": 2, beams }), { "name": "TypeError", "message": /"beams" must be/ });
    }
    for (const lengthPenalty of [Number.NaN, "1", Infinity]) {
        await assert.rejects(model.generate(prompt, { "length": 2, "beams": 2, lengthPenalty }), { "name": "TypeError", "message": /"lengthPenalty" must be/ });
    }
    await assert.rejects(model.generate(prompt, { "length": 2, "beams": 2, "earlyStopping": "always" }), { "name": "TypeError", "message": /"earlyStopping" must be/ });
    await assert.rejects(model.generate(prompt, { "length": 2, "beams": 2, "scores": "logs" }), { "name": "TypeError", "message": /"scores" must be/ });
    // One beam draws, or takes the best: the options of the search are left alone.
    assert.deepEqual(await model.generate(prompt, { "length": 3, "beams": 1, "temperature": 0, "lengthPenalty": 2 }), await model.generate(prompt, { "length": 3, "temperature": 0 }));
    // Scores of NaN.
    const weights = await model.getWeights({ "names": ["scores/bias"] });
    const bias = new gw.data.Tensor(new Float32Array(VOCABULARY).fill(Number.NaN), [VOCABULARY]);
    await model.setWeights({ "scores/bias": bias });
    await assert.rejects(model.generate([prompt, prompt], { "length": 2, "beams": 2 }), { "name": "RangeError", "message": /scores after prompt 0 hold NaN/ });
    [bias, ...Object.values(weights)].forEach((tensor) => tensor.dispose());
    await model.dispose();
});
