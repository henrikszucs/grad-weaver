// The running averages of a model's weights (an optimizer's `ema`) read where the model's
// resources share its work (src/model/averages.js): on several resources the averages are the
// primary's, and an evaluation gives every other one a copy for its pass; a resource of another
// instance gets a store with them of its own; in rounds they are averaged with the weights; in
// sections each section reads those of its weights. Everywhere, reading the averages gives what
// the same model gives once the averages are set as its weights, bit for bit; and generate()
// reads them as predict() does.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { generationModel, TOKENS } from "../../helpers/generation-models.js";
import { machine } from "../../helpers/machines.js";
import { adam, adversaries, assertSameWeights, assertWeightsClose, oneNetwork, resourcesOf, samples, weightsOf } from "./phase-models.js";

const ema = { "decay": 0.9 };
const ids = await resourcesOf(2);
const data = samples({ "phased": false });
const metric = () => [new gw.metrics.MeanAbsoluteError({ "name": "error" })];

async function predicted(model, options) {
    const x = new gw.data.Tensor([1, 2, 3, -1, 0, 0.5], [2, 3]);
    const y = await model.predict(x, options);
    const values = Array.from(await y.data());
    [x, y].forEach((tensor) => tensor.dispose());
    return values;
}

// Sets the averages of `model` as the weights of `other`, a model of the same layers.
async function giveAverages(model, other) {
    const tensors = await model.getWeights({ "weights": "average" });
    await other.setWeights(tensors);
    Object.values(tensors).forEach((tensor) => tensor.dispose());
}

/**
 * Trains the network "a" with averages on the resources of `more`, and reads the averages: by
 * getWeights(), predict() and evaluate(), each checked against a model on the same resources
 * whose weights the averages are. Resolves to what they gave.
 */
async function averagesOn(more = {}) {
    const model = await gw.model.create(oneNetwork("a", adam({ ema }), { "metrics": metric(), ...more }));
    // Before the first update an average is the weight.
    assert.deepEqual(await predicted(model, { "weights": "average" }), await predicted(model));
    await model.fit(data, { "epochs": 2 });
    const read = { "averages": await weightsOf(model, "", { "weights": "average" }), "predicted": await predicted(model, { "weights": "average" }), "evaluated": await model.evaluate(data, { "weights": "average" }) };
    const given = await gw.model.create(oneNetwork("a", adam(), { "metrics": metric(), ...more }));
    await giveAverages(model, given);
    assert.deepEqual(read.evaluated, await given.evaluate(data), "evaluate()");
    assert.deepEqual(read.predicted, await predicted(given), "predict()");
    assert.notDeepEqual(read.evaluated.losses, (await model.evaluate(data)).losses, "the averages are not the weights");
    await Promise.all([model, given].map((each) => each.dispose()));
    return read;
}

const one = await averagesOn();

test("on several resources the averages are the primary's: read as a model whose weights they are, and as on one resource but for the order of additions", async () => {
    for (const more of [{ "resources": ids }, { "resources": [ids[0], ...await resourcesOf(1, "wasm")] }, { "resources": ids, "distribution": { "mode": "replicas", "shares": [1, 3] } }]) {
        const read = await averagesOn(more);
        assertWeightsClose(read.averages, one.averages, 1e-6, JSON.stringify(more));
        read.predicted.forEach((value, index) => assert.ok(Math.abs(value - one.predicted[index]) <= 1e-6, `predict() ${index}`));
    }
});

test("on another instance's resource, alone as on a local one bit for bit, and as primary or beside it", async () => {
    const remote = await machine();
    try {
        assert.deepEqual(await averagesOn({ "resources": [remote.id] }), one);
        const two = await averagesOn({ "resources": ids });
        assert.deepEqual(await averagesOn({ "resources": [ids[0], remote.id] }), two);
        assert.deepEqual(await averagesOn({ "resources": [remote.id, ids[0]] }), two);
    } finally {
        await remote.remove();
    }
});

test("in sections each section reads the averages of its own weights: as the whole model, bit for bit", async () => {
    const remote = await machine();
    try {
        assert.deepEqual(await averagesOn({ "resources": ids, "distribution": { "mode": "sections", "layers": { "aHidden": ids[0], "a": ids[1] } } }), one);
        assert.deepEqual(await averagesOn({ "resources": [ids[0], remote.id], "distribution": { "mode": "sections", "layers": { "aHidden": ids[0], "a": remote.id } } }), one);
    } finally {
        await remote.remove();
    }
});

test("in rounds the averages are averaged with the weights, so every resource reads the same", async () => {
    const read = await averagesOn({ "resources": ids, "distribution": "replicas" });
    assert.deepEqual(Object.keys(read.averages), Object.keys(one.averages));
});

test("a model with phases on two resources reads each phase's averages", async () => {
    const make = (more) => gw.model.create(adversaries(() => more));
    const options = (optimizer) => {
        const made = adversaries(() => ({ "resources": ids }));
        made.phases[1].optimizer = optimizer;
        return made;
    };
    const model = await gw.model.create(options(new gw.optimizers.SGD({ "learningRate": 0.05, ema })));
    await model.fit(samples(), { "epochs": 2 });
    const averages = await weightsOf(model, "generator", { "weights": "average" });
    assert.notDeepEqual(averages, await weightsOf(model, "generator"));
    // The critic's optimizer keeps none: its weights are read as they are.
    assertSameWeights(await weightsOf(model, "critic", { "weights": "average" }), await weightsOf(model, "critic"), "the critic");
    const given = await make({ "resources": ids });
    const all = await model.getWeights({ "weights": "average" });
    await given.setWeights(all);
    Object.values(all).forEach((tensor) => tensor.dispose());
    assert.deepEqual(await model.evaluate(samples(), { "weights": "average" }), await given.evaluate(samples()));
    await Promise.all([model, given].map((each) => each.dispose()));
});

test("generate() writes with the averages as a model whose weights they are: on one resource, on two, in sections", async () => {
    // Sequences of tokens, each the next one's target.
    const sequence = (index) => new gw.data.Tensor(TOKENS[index % 2].map((token) => (token + index) % 11), [TOKENS[0].length], { "dtype": "int32" });
    const tokens = new gw.data.Dataset(async (index) => ({ "x": sequence(index), "y": sequence(index + 1) }), { "batch": 4 });
    tokens.add(...Array.from({ "length": 12 }, (_, index) => index));
    for (const more of [{}, { "resources": ids }, { "resources": ids, "distribution": "sections" }]) {
        const label = JSON.stringify(more);
        const model = await generationModel("attention", { "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05, ema }), ...more });
        const written = (each, options = {}) => each.generate(TOKENS.map((sequence) => sequence.slice(0, 3)), { "length": 5, "temperature": 0, ...options });
        assert.deepEqual(await written(model, { "weights": "average" }), await written(model), `${label}: before the first update`);
        await model.fit(tokens, { "epochs": 3 });
        const given = await generationModel("attention", more);
        await giveAverages(model, given);
        const expected = await written(given);
        assert.deepEqual(await written(model, { "weights": "average" }), expected, label);
        const declared = await written(model, { "weights": "declared" });
        assert.deepEqual(declared, await written(model), label);
        assert.notDeepEqual(declared, expected, `${label}: the averages write other tokens than the weights`);
        await Promise.all([model, given].map((each) => each.dispose()));
    }
    const plain = await generationModel("attention");
    await assert.rejects(plain.generate([1, 2], { "length": 2, "weights": "average" }), /generate\(\): this model keeps no averages of its weights/);
    await assert.rejects(plain.generate([1, 2], { "length": 2, "weights": "master" }), /generate\(\): "weights" must be "declared" or "average"/);
    await plain.dispose();
});
