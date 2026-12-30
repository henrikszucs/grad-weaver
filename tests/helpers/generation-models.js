// Small models that generate (`generation: true`), for the tests of generation on the CPU and on a
// GPU: free of Node. `decodingAgrees()` checks the decoding pass against predict() at every
// position, token by token and with a prompt at once; `movedScores()` a decoder whose rows are
// moved (decoder.reorder()) beside one fed those rows from the start; `generationAgrees()` those
// and the scores on a GPU beside the CPU's, of these models and of the translator of
// translator-models.js; `rotaryTrainingAgrees()` the training of the model with rotary positions
// and a tied output layer on a GPU beside the CPU's.

import gw from "../../src/index.js";
import { agree, check } from "../cases/webgpu/checks.js";
import { heldDecodingAgrees, SOURCES, TARGETS, translatedScores, translatorModel } from "./translator-models.js";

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
    // Rotary positions in place of a position embedding: attention with a base of its own, then
    // grouped query attention. Its scores come from a Dense tied to the embedding.
    "rotary": (L, x) => {
        const attended = new L.MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 6, "causal": true, "rotary": { "base": 100 } }).connect(x);
        const normal = new L.LayerNormalization({ "name": "normal" }).connect(new L.Add({ "name": "sum" }).connect(x, attended));
        const grouped = new L.GroupQueryAttention({ "name": "grouped", "queryHeads": 4, "keyValueHeads": 2, "headDim": 4, "causal": true, "rotary": true }).connect(normal);
        return new L.RMSNormalization({ "name": "scaled" }).connect(new L.Add({ "name": "both" }).connect(normal, grouped));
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
 * A model of `kind` (attention, grouped, rotary, recurrent, mixed) on tokens [batch, STEPS],
 * giving scores [batch, STEPS, VOCABULARY], with `generation: true`. `options` are
 * model.create()'s. The rotary model's output layer is tied to its embedding (`tiedTo`).
 */
export function generationModel(kind = "attention", options = {}) {
    const L = gw.layers;
    const input = new L.Input({ "name": "tokens", "shape": [STEPS], "dtype": "int32" });
    const embedding = new L.Embedding({ "name": "embedding", "inputDim": VOCABULARY, "outputDim": 16 });
    const embedded = embedding.connect(input);
    const scores = new L.Dense({ "name": "scores", "units": VOCABULARY, ...(kind === "rotary" ? { "tiedTo": embedding } : {}) }).connect(BODIES[kind](L, embedded));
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

// Feeds `decoder` the steps `from` to `to` of `sequences` (arrays of tokens), at once or token by
// token, the options `given` with the first: the scores after each feed, as arrays of numbers.
async function steps(decoder, sequences, from, to, atOnce, given) {
    const scores = [];
    for (let at = from; at < to; at = atOnce ? to : at + 1) {
        const result = await decoder.feed(sequences.map((tokens) => tokens.slice(at, atOnce ? to : at + 1)), at === from ? given : undefined);
        scores.push(Array.from(await result.data()));
        result.dispose();
    }
    return scores;
}

/**
 * The scores of a decoder of `model` fed the first `before` steps of `sequences` (at once where
 * `atOnce`, else token by token), its rows then moved to `rows` (decoder.reorder()) and fed those
 * rows' steps up to `after` token by token; beside those of a new decoder fed the moved sequences
 * from the start the same way: { moved, fresh }, the scores of each feed after the move.
 * `held(rows)` gives feed()'s options with the first steps of those rows (a translator's sources).
 */
export async function movedScores(model, { rows, before, after, atOnce = false, sequences = TOKENS, held = () => undefined }) {
    const [first, second] = [model.decoder(), model.decoder()];
    const order = rows.map((row) => sequences[row]);
    try {
        await steps(first, sequences, 0, before, atOnce, held(sequences.map((_, row) => row)));
        await first.reorder(rows);
        const moved = await steps(first, order, before, after, false);
        await steps(second, order, 0, before, atOnce, held(rows));
        return { moved, "fresh": await steps(second, order, before, after, false) };
    } finally {
        await first.dispose();
        await second.dispose();
    }
}

// What generate() writes after the first five tokens of each of TOKENS: the best tokens, tokens
// drawn from a seed among the k best and among every token, and by beam search (past the context,
// with a stop token too).
async function writtenBy(model) {
    const prompts = TOKENS.map((tokens) => tokens.slice(0, 5));
    return [
        await model.generate(prompts, { "length": 3, "temperature": 0 }),
        await model.generate(prompts, { "length": 3, "topK": 4, "seed": 5 }),
        await model.generate(prompts[0], { "length": 3, "seed": 9, "temperature": 0.8 }),
        await model.generate(prompts, { "length": 3, "beams": 3 }),
        await model.generate(prompts, { "length": 5, "beams": 2, "stop": [8], "earlyStopping": true })
    ];
}

// What the translator writes by beam search after the first two tokens of each target.
const translatedBy = (model) => model.generate(TARGETS.map((tokens) => tokens.slice(0, 2)), { "length": 4, "beams": 3, "inputs": [SOURCES, null] });

// feed()'s options with the first steps of the translator: the sources of `rows`.
const heldSources = (rows) => ({ "inputs": [rows.map((row) => SOURCES[row]), null] });

/**
 * Checks that models of attention, of rotary positions and of recurrent layers, and the translator
 * that writes one of its two inputs, decode on a GPU (a resource) as predict() gives there, and
 * predict there as on the CPU (`cpu`), within float32 precision; that a decoder whose rows are
 * moved goes on as one fed those rows' sequences from the start; and that generate() writes the
 * CPU's tokens there, drawn and by beam search.
 */
export async function generationAgrees(cpu, gpu) {
    const { tensors } = gw.memory();
    for (const kind of ["attention", "rotary", "recurrent", "translator"]) {
        const translator = kind === "translator";
        const scores = [];
        const written = [];
        for (const resource of [cpu, gpu]) {
            const model = await (translator ? translatorModel({ "resources": [resource] }) : generationModel(kind, { "resources": [resource] }));
            try {
                await (translator ? heldDecodingAgrees(model, 1e-4) : decodingAgrees(model, 1e-4));
                const { moved, fresh } = await movedScores(model, { "rows": [1, 0, 1], "before": 3, "after": 6, "atOnce": true, ...(translator ? { "sequences": TARGETS, "held": heldSources } : {}) });
                agree(moved.flat(), fresh.flat(), "float32", 1e-4, `${kind}: the rows moved`);
                scores.push((await (translator ? translatedScores(model) : predictedScores(model))).flat(2));
                written.push(await (translator ? translatedBy(model) : writtenBy(model)));
            } finally {
                await model.dispose();
            }
        }
        agree(scores[1], scores[0], "float32", 1e-4, `${kind}: the scores of the GPU`);
        check(JSON.stringify(written[1]) === JSON.stringify(written[0]), `${kind}: generate() wrote ${JSON.stringify(written[1])} on the GPU, ${JSON.stringify(written[0])} on the CPU`);
    }
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
}

/**
 * Checks that the rotary model (rotary positions, and an output layer tied to the embedding)
 * trains on a GPU (a resource) as on the CPU (`cpu`): the losses of each epoch and the scores
 * afterwards, within float32 precision.
 */
export async function rotaryTrainingAgrees(cpu, gpu) {
    const { tensors } = gw.memory();
    const results = [];
    for (const resource of [cpu, gpu]) {
        const model = await generationModel("rotary", { "resources": [resource], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
        // Each token is the one before it plus 3: the next token is the target.
        const dataset = new gw.data.Dataset(async (start) => {
            const tokens = Array.from({ "length": STEPS + 1 }, (_, step) => (start + 3 * step) % VOCABULARY);
            return { "x": new gw.data.Tensor(tokens.slice(0, STEPS), [STEPS], { "dtype": "int32" }), "y": new gw.data.Tensor(tokens.slice(1), [STEPS], { "dtype": "int32" }) };
        }, { "batch": 8 });
        dataset.add(...Array.from({ "length": 16 }, (_, index) => index));
        try {
            const logs = await model.fit(dataset, { "epochs": 3 });
            results.push({ "losses": logs.map((log) => log.losses.train[0]), "scores": (await predictedScores(model)).flat(2) });
        } finally {
            await model.dispose();
        }
    }
    check(results[0].losses.at(-1) < results[0].losses[0], "the loss falls");
    agree(results[1].losses, results[0].losses, "float32", 1e-3, "the losses of the GPU");
    agree(results[1].scores, results[0].scores, "float32", 1e-2, "the scores of the GPU");
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
}
