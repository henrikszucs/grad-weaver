// Small models that generate (`generation: true`), for the tests of generation on the CPU and on a
// GPU: free of Node. `decodingAgrees()` checks the decoding pass against predict() at every
// position, token by token and with a prompt at once.

import gw from "../../src/index.js";
import { agree, check } from "../cases/webgpu/checks.js";

// The context and the tokens of the models.
export const STEPS = 8;
export const VOCABULARY = 11;

// The layers of each kind of model after its embedding, given the embedding: what they end in.
const BODIES = {
    // Attention, as in a transformer block: positions, causal self-attention, a residual, layer
    // normalization, a feed-forward part with dropout.
    "attention": (L, x) => {
        const positioned = new L.PositionEmbedding({ "name": "positions" }).connect(x);
        const attended = new L.MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 4, "causal": true, "dropout": 0.1 }).connect(positioned);
        const normal = new L.LayerNormalization({ "name": "normal" }).connect(new L.Add({}).connect(positioned, attended));
        const hidden = new L.Dense({ "name": "hidden", "units": 24, "activation": "relu" }).connect(normal);
        return new L.Dropout({ "rate": 0.1 }).connect(hidden);
    },
    // Grouped query attention, RMS normalization, two blocks.
    "grouped": (L, x) => {
        let value = new L.PositionEmbedding({ "name": "positions" }).connect(x);
        for (const block of [1, 2]) {
            const attended = new L.GroupQueryAttention({ "name": `attention${block}`, "queryHeads": 4, "keyValueHeads": 2, "headDim": 4, "causal": true }).connect(value);
            value = new L.RMSNormalization({}).connect(new L.Add({}).connect(value, attended));
        }
        return value;
    },
    // The recurrent layers, one after the other.
    "recurrent": (L, x) => {
        const simple = new L.SimpleRNN({ "units": 10, "returnSequences": true }).connect(x);
        const long = new L.LSTM({ "units": 9, "returnSequences": true }).connect(simple);
        return new L.GRU({ "units": 12, "returnSequences": true }).connect(long);
    },
    // Attention, then a GRU: no prompt at once (a recurrent state does not start from a pass).
    "mixed": (L, x) => {
        const attended = new L.MultiHeadAttention({ "heads": 2, "keyDim": 8, "causal": true }).connect(x);
        return new L.GRU({ "units": 12, "returnSequences": true }).connect(new L.LayerNormalization({}).connect(new L.Add({}).connect(x, attended)));
    }
};

/**
 * A model of `kind` (attention, grouped, recurrent, mixed) on tokens [batch, STEPS], giving scores
 * [batch, STEPS, VOCABULARY], with `generation: true`. `options` are model.create()'s.
 */
export function generationModel(kind = "attention", options = {}) {
    const L = gw.layers;
    const input = new L.Input({ "name": "tokens", "shape": [STEPS], "dtype": "int32" });
    const embedded = new L.Embedding({ "name": "embedding", "inputDim": VOCABULARY, "outputDim": 16 }).connect(input);
    const scores = new L.Dense({ "name": "scores", "units": VOCABULARY }).connect(BODIES[kind](L, embedded));
    return gw.model.create({
        "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam(), "generation": true, ...options
    });
}

// Two sequences of tokens of the context's length.
export const TOKENS = [[3, 1, 4, 1, 5, 9, 2, 6], [2, 7, 1, 8, 2, 8, 1, 8]];

/** The scores that predict() gives for TOKENS: [sequence][position] -> numbers. */
export async function predictedScores(model) {
    const input = new gw.data.Tensor(TOKENS.flat(), [TOKENS.length, STEPS], { "dtype": "int32" });
    const scores = await model.predict(input);
    const values = await scores.data();
    [input, scores].forEach((tensor) => tensor.dispose());
    return TOKENS.map((_, sequence) => TOKENS[0].map((__, position) => Array.from(values.subarray((sequence * STEPS + position) * VOCABULARY, (sequence * STEPS + position + 1) * VOCABULARY))));
}

// The scores of a decoder's feed, as numbers per sequence.
async function fed(decoder, steps) {
    const scores = await decoder.feed(steps);
    const values = await scores.data();
    scores.dispose();
    return TOKENS.map((_, sequence) => Array.from(values.subarray(sequence * VOCABULARY, (sequence + 1) * VOCABULARY)));
}

/**
 * Checks that the decoding pass of `model` gives what predict() gives at every position, within
 * `tolerance`: token by token, and with the first five tokens fed at once, then one, then two.
 */
export async function decodingAgrees(model, tolerance = 1e-5) {
    const expected = await predictedScores(model);
    const decoder = model.decoder();
    try {
        const compare = (actual, position, label) => TOKENS.forEach((_, sequence) => agree(actual[sequence], expected[sequence][position], "float32", tolerance, `${label} at ${position}, sequence ${sequence}`));
        for (let position = 0; position < STEPS; position++) {
            compare(await fed(decoder, TOKENS.map((tokens) => [tokens[position]])), position, "token by token");
        }
        check(decoder.position === STEPS, `position ${decoder.position} after ${STEPS} tokens`);
        await decoder.reset();
        compare(await fed(decoder, TOKENS.map((tokens) => tokens.slice(0, 5))), 4, "a prompt at once");
        compare(await fed(decoder, TOKENS.map((tokens) => [tokens[5]])), 5, "after the prompt");
        compare(await fed(decoder, TOKENS.map((tokens) => tokens.slice(6))), 7, "two tokens");
    } finally {
        await decoder.dispose();
    }
}

/**
 * Checks that models of attention and of recurrent layers decode on a GPU (a resource) as predict()
 * gives there, and predict there as on the CPU (`cpu`), within float32 precision.
 */
export async function generationAgrees(cpu, gpu) {
    const { tensors } = gw.memory();
    for (const kind of ["attention", "recurrent"]) {
        const scores = [];
        for (const resource of [cpu, gpu]) {
            const model = await generationModel(kind, { "resources": [resource] });
            try {
                await decodingAgrees(model, 1e-4);
                scores.push((await predictedScores(model)).flat(2));
            } finally {
                await model.dispose();
            }
        }
        agree(scores[1], scores[0], "float32", 1e-4, `${kind}: the scores of the GPU`);
    }
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
}
