// A small translator that writes one of its two inputs (`generation: { input }`): an encoder of
// the source, and a decoder of the target with causal self-attention masked by the target's
// padding and attention to the encoder's output masked by the source's, one of the second kind
// with rotary positions. For the tests of held inputs on the CPU and on a GPU: free of Node.
// `heldDecodingAgrees()` checks its decoding pass against predict() at every position, token by
// token, with a prompt at once, once the context is full, and generate() against a greedy loop of
// predict().

import gw from "../../src/index.js";
import { agree, check } from "../cases/webgpu/checks.js";

// The steps of the source and of the target, the tokens, and the sources and targets: 0 is
// padding, inside a target too.
export const SOURCE_STEPS = 6;
export const STEPS = 8;
export const VOCABULARY = 11;
export const SOURCES = [[5, 3, 8, 2, 0, 0], [7, 1, 9, 4, 6, 2]];
export const TARGETS = [[1, 4, 0, 5, 9, 2, 6, 3], [1, 7, 1, 8, 2, 8, 1, 8]];

/**
 * The translator, giving scores [batch, STEPS, VOCABULARY] of the target; `options` are
 * model.create()'s. Its inputs are "source" and "target", which it writes.
 */
export function translatorModel(options = {}) {
    const L = gw.layers;
    const source = new L.Input({ "name": "source", "shape": [SOURCE_STEPS], "dtype": "int32" });
    const target = new L.Input({ "name": "target", "shape": [STEPS], "dtype": "int32" });
    const sourceMask = new L.PaddingMask({ "name": "source_mask" }).connect(source);
    const targetMask = new L.PaddingMask({ "name": "target_mask" }).connect(target);
    const embedded = (name, x) => new L.PositionEmbedding({ "name": `${name}_positions` }).connect(new L.Embedding({ "name": `${name}_embedding`, "inputDim": VOCABULARY, "outputDim": 16 }).connect(x));
    const normalized = (name, a, b) => new L.LayerNormalization({ name }).connect(new L.Add({ "name": `${name}_sum` }).connect(a, b));
    const x = embedded("source", source);
    const encoded = normalized("encoded", x, new L.MultiHeadAttention({ "name": "encoder", "heads": 2, "keyDim": 8, "mask": true }).connect(x, sourceMask));
    const memory = normalized("memory", encoded, new L.Dense({ "name": "encoder_ff", "units": 16, "activation": "relu" }).connect(encoded));
    const y = embedded("target", target);
    const attended = normalized("attended", y, new L.MultiHeadAttention({ "name": "self", "heads": 2, "keyDim": 8, "causal": true, "mask": true }).connect(y, targetMask));
    const crossed = normalized("crossed", attended, new L.MultiHeadAttention({ "name": "cross", "heads": 2, "keyDim": 8, "mask": true }).connect(attended, memory, sourceMask));
    const turned = normalized("turned", crossed, new L.GroupQueryAttention({ "name": "turned_cross", "queryHeads": 4, "keyValueHeads": 2, "headDim": 4, "rotary": true }).connect(crossed, memory));
    const scores = new L.Dense({ "name": "scores", "units": VOCABULARY }).connect(turned);
    return gw.model.create({
        "inputs": [source, target], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam(), "generation": { "input": target }, ...options
    });
}

/** The scores that predict() gives for `sources` and `targets`: [sequence][position] -> numbers. */
export async function translatedScores(model, sources = SOURCES, targets = TARGETS) {
    const inputs = [new gw.data.Tensor(sources.flat(), [sources.length, SOURCE_STEPS], { "dtype": "int32" }), new gw.data.Tensor(targets.flat(), [targets.length, STEPS], { "dtype": "int32" })];
    const [scores] = await model.predict(inputs);
    const values = await scores.data();
    [...inputs, scores].forEach((tensor) => tensor.dispose());
    return targets.map((_, sequence) => targets[0].map((__, position) => Array.from(values.subarray((sequence * STEPS + position) * VOCABULARY, (sequence * STEPS + position + 1) * VOCABULARY))));
}

// The scores of a decoder's feed, as numbers per sequence.
async function fed(decoder, steps, options) {
    const scores = await decoder.feed(steps, options);
    const values = await scores.data();
    scores.dispose();
    return TARGETS.map((_, sequence) => Array.from(values.subarray(sequence * VOCABULARY, (sequence + 1) * VOCABULARY)));
}

// The best token of each row.
const best = (row) => row.indexOf(Math.max(...row));

/**
 * Checks that the decoding pass of the translator gives what predict() gives at every position,
 * within `tolerance`: token by token with the sources as arrays, with five tokens at once with
 * them as a tensor, once the context is full (from the last half of what was fed), and that
 * generate() writes what a greedy loop of predict() writes.
 */
export async function heldDecodingAgrees(model, tolerance = 1e-5) {
    const expected = await translatedScores(model);
    const sources = new gw.data.Tensor(SOURCES.flat(), [SOURCES.length, SOURCE_STEPS], { "dtype": "int32" });
    const decoder = model.decoder();
    try {
        const compare = (actual, wanted, label) => TARGETS.forEach((_, sequence) => agree(actual[sequence], wanted[sequence], "float32", tolerance, `${label}, sequence ${sequence}`));
        for (let position = 0; position < STEPS; position++) {
            const given = position === 0 ? { "inputs": [SOURCES, null] } : undefined;
            compare(await fed(decoder, TARGETS.map((tokens) => [tokens[position]]), given), expected.map((rows) => rows[position]), `token by token at ${position}`);
        }
        // A full context starts again from its last half, the sources held still.
        const after = TARGETS.map((tokens) => [...tokens.slice(STEPS / 2), 3, 0, 0, 0]);
        const again = await translatedScores(model, SOURCES, after);
        compare(await fed(decoder, after.map((tokens) => [tokens[STEPS / 2]])), again.map((rows) => rows[STEPS / 2]), "once the context is full");
        await decoder.reset();
        compare(await fed(decoder, TARGETS.map((tokens) => tokens.slice(0, 5)), { "inputs": [sources, null] }), expected.map((rows) => rows[4]), "a prompt at once");
        compare(await fed(decoder, TARGETS.map((tokens) => [tokens[5]])), expected.map((rows) => rows[5]), "after the prompt");
        compare(await fed(decoder, TARGETS.map((tokens) => tokens.slice(6))), expected.map((rows) => rows[7]), "two tokens");
    } finally {
        await decoder.dispose();
        sources.dispose();
    }
    // generate() takes the best token each time, as predict() over what it wrote, padded, does.
    const prompts = TARGETS.map((tokens) => tokens.slice(0, 2));
    const written = await model.generate(prompts, { "length": 4, "temperature": 0, "inputs": [SOURCES, null] });
    const greedy = prompts.map((tokens) => [...tokens]);
    for (let step = 0; step < 4; step++) {
        const scores = await translatedScores(model, SOURCES, greedy.map((tokens) => [...tokens, ...new Array(STEPS - tokens.length).fill(0)]));
        greedy.forEach((tokens, sequence) => tokens.push(best(scores[sequence][tokens.length - 1])));
    }
    check(JSON.stringify(written) === JSON.stringify(greedy.map((tokens) => tokens.slice(2))), `generate() wrote ${JSON.stringify(written)}, a greedy loop of predict() ${JSON.stringify(greedy.map((tokens) => tokens.slice(2)))}`);
}
