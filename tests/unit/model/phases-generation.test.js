// Generation of a model with phases (`generation: true`, src/model/build/index.js,
// decodingLayers()): the decoding pass goes through the layers the model's outputs depend on,
// from their one input, and not through the objectives' layers, which need not work a step at a
// time. A language model trained by an objective and against a judge decodes as predict() gives,
// and generates as the same network with a loss does; saved, in sections, with averages.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { decodingAgrees, predictedScores, STEPS, TOKENS, VOCABULARY } from "../../helpers/generation-models.js";
import { exportBytes } from "../../helpers/models.js";
import { resourcesOf } from "./phase-models.js";

const L = gw.layers;

// How far the scores are from the token wanted at every step: an objective, per sample.
class Wrong extends L.Layer {
    call([scores, wanted], ops) {
        const best = ops.sub(ops.reduceMax(scores, [2]), ops.reduceSum(ops.mul(scores, ops.oneHot(wanted, VOCABULARY)), [2]));
        return ops.reduceMean(best, [1]);
    }
}

// What a judge says of a whole sequence of scores: an objective, per sample.
class Fooled extends L.Layer {
    call([verdict], ops) {
        return ops.neg(ops.reduceMean(verdict, [1]));
    }
}

// The network: tokens to scores, with attention over the steps before.
function network() {
    const tokens = new L.Input({ "name": "tokens", "shape": [STEPS], "dtype": "int32" });
    const embedded = new L.PositionEmbedding({ "name": "positions" }).connect(new L.Embedding({ "name": "embedding", "inputDim": VOCABULARY, "outputDim": 16 }).connect(tokens));
    const attended = new L.MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 4, "causal": true }).connect(embedded);
    const scores = new L.Dense({ "name": "scores", "units": VOCABULARY }).connect(new L.Add({ "name": "sum" }).connect(embedded, attended));
    return { tokens, scores };
}

// The network with phases: its own objective against the tokens wanted (a second input), and a
// judge of whole sequences, which does not work a step at a time.
function phased(more = {}, optimizer = () => new gw.optimizers.Adam({ "learningRate": 0.01 })) {
    const { tokens, scores } = network();
    const wanted = new L.Input({ "name": "wanted", "shape": [STEPS], "dtype": "int32" });
    const verdict = new L.Dense({ "name": "judge", "units": 1 }).connect(new L.Reshape({ "name": "flat", "targetShape": [STEPS * VOCABULARY] }).connect(scores));
    return gw.model.create({
        "inputs": [tokens, wanted],
        "outputs": [scores],
        "generation": true,
        "phases": [
            { "name": "writer", "objectives": [new Wrong({ "name": "wrong" }).connect(scores, wanted), new Fooled({ "name": "fooled" }).connect(verdict)], "objectiveWeights": [1, 0.1], "trains": (name) => !name.startsWith("judge/"), "optimizer": optimizer() },
            { "name": "judge", "objectives": [verdict], "trains": (name) => name.startsWith("judge/"), "optimizer": optimizer() }
        ],
        ...more
    });
}

function plain() {
    const { tokens, scores } = network();
    return gw.model.create({ "inputs": [tokens], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam(), "generation": true });
}

function sequences() {
    const dataset = new gw.data.Dataset(async (index) => {
        const tokens = TOKENS[index % 2].map((token) => (token + index) % VOCABULARY);
        return { "x": [new gw.data.Tensor(tokens, [STEPS], { "dtype": "int32" }), new gw.data.Tensor([...tokens.slice(1), 0], [STEPS], { "dtype": "int32" })] };
    }, { "batch": 4 });
    dataset.add(...Array.from({ "length": 8 }, (_, index) => index));
    return dataset;
}

const options = { "length": 12, "seed": 2, "temperature": 0.7 };

test("a model with phases decodes as predict() gives, and generates as the same network with a loss", async () => {
    const model = await phased();
    const same = await plain();
    await decodingAgrees(model);
    assert.deepEqual(await predictedScores(model), await predictedScores(same));
    assert.deepEqual(await model.generate([3, 1, 4], options), await same.generate([3, 1, 4], options));
    const decoders = [model.decoder(), same.decoder()];
    const scores = await Promise.all(decoders.map((decoder) => decoder.feed(TOKENS.map((tokens) => tokens.slice(0, 3)))));
    assert.deepEqual(Array.from(await scores[0].data()), Array.from(await scores[1].data()));
    scores.forEach((tensor) => tensor.dispose());
    await Promise.all(decoders.map((decoder) => decoder.dispose()));
    // Trained, it still decodes as it predicts, and writes other tokens than before.
    const before = await model.generate([3, 1, 4], options);
    const logs = await model.fit(sequences(), { "epochs": 20 });
    assert.ok(logs.at(-1).losses.train[0] < logs[0].losses.train[0]);
    await decodingAgrees(model);
    assert.notDeepEqual(await model.generate([3, 1, 4], options), before);
    await Promise.all([model, same].map((each) => each.dispose()));
});

test("saved, as a checkpoint, with a precision plan, with averaged weights and in sections it generates as it did", async () => {
    const model = await phased({}, () => new gw.optimizers.Adam({ "learningRate": 0.01, "ema": { "decay": 0.5 } }));
    await model.fit(sequences(), { "epochs": 3 });
    const expected = await model.generate([3, 1, 4], options);
    const averaged = await model.generate([3, 1, 4], { ...options, "weights": "average" });
    const loaded = await gw.model.import(await exportBytes(model));
    assert.deepEqual(await loaded.generate([3, 1, 4], options), expected);
    await decodingAgrees(loaded);
    const checkpoint = await gw.model.import(await exportBytes(model, { "optimizer": true }));
    assert.deepEqual(await checkpoint.generate([3, 1, 4], options), expected);
    assert.deepEqual(await checkpoint.generate([3, 1, 4], { ...options, "weights": "average" }), averaged);
    await checkpoint.fit(sequences(), { "epochs": 1 });
    const planned = await gw.precision.apply(model, { "weights": { "attention/query/kernel": "bfloat16" } });
    await decodingAgrees(planned, 1e-2);
    const ids = await resourcesOf(2);
    const cut = await phased({ "resources": ids, "distribution": { "mode": "sections", "layers": { "embedding": ids[0], "scores": ids[1] } } });
    const whole = await phased();
    assert.equal(cut.distribution().mode, "sections");
    await decodingAgrees(cut);
    assert.deepEqual(await cut.generate([3, 1, 4], options), await whole.generate([3, 1, 4], options));
    const two = await phased({ "resources": ids });
    await decodingAgrees(two);
    await Promise.all([model, loaded, checkpoint, planned, cut, whole, two].map((each) => each.dispose()));
});

test("the outputs depend on one input of steps; a layer among them that is not stepwise is refused by name", async () => {
    // The judge's verdict as an output: its layers are then among those generation goes through.
    const { tokens, scores } = network();
    const verdict = new L.Dense({ "name": "judge", "units": 1 }).connect(new L.Reshape({ "name": "flat", "targetShape": [STEPS * VOCABULARY] }).connect(scores));
    const phases = [{ "name": "all", "objectives": [verdict], "trains": () => true, "optimizer": new gw.optimizers.SGD() }];
    await assert.rejects(gw.model.create({ "inputs": [tokens], "outputs": [scores, verdict], phases, "generation": true }), /with "generation", every layer must work one step at a time, but layer "flat" \(reshape\) does not/);
    // Two inputs behind the outputs.
    const [first, second] = [new L.Input({ "name": "first", "shape": [STEPS, 2] }), new L.Input({ "name": "second", "shape": [STEPS, 2] })];
    const sum = new L.Add({}).connect(first, second);
    const both = [{ "name": "all", "objectives": [new Fooled().connect(new L.Dense({ "units": 1 }).connect(sum))], "trains": () => true, "optimizer": new gw.optimizers.SGD() }];
    await assert.rejects(gw.model.create({ "inputs": [first, second], "outputs": [sum], "phases": both, "generation": true }), /with "generation", the model's outputs depend on one input \(its sequences\), but they depend on 2: "first", "second"/);
    // Without generation, such a model does not generate.
    const model = await phased({ "generation": false });
    await assert.rejects(model.generate([1], { "length": 2 }), /This model does not generate/);
    await model.dispose();
});
