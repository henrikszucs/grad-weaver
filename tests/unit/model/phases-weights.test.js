// The samples' weights of a model with phases (`sampleWeights`, src/model/build/phases.js): each
// sample's value of every objective is multiplied by its weight, and the objective's mean is the
// sum over the sum of the weights, as a loss's is. Two phases that share nothing train as two
// models with weighted losses do, bit for bit, on one resource, on several and with accumulated
// gradients; the logs are the weighted means; the steps agree with the interpreter; sections,
// rounds and a checkpoint.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { exportBytes } from "../../helpers/models.js";
import { adam, adversaries, assertSameWeights, assertWeightsClose, oneNetwork, resourcesOf, samples, sgd, twoNetworks, wantedOf, weightFeeds, weightsOf, xOf } from "./phase-models.js";

const ids = await resourcesOf(2);
const device = await CPU.module.createDevice({ "resource": "test-device" });
const weight = (index) => [0, 1, 2.5, 0.25][index % 4] + (index === 5 ? 3 : 0);
const weighted = { "sampleWeights": true };

test("two weighted phases train as two models with weighted losses do, bit for bit: one resource, several, accumulated", async () => {
    const remote = await machine();
    try {
        for (const steps of [{}, { "accumulationSteps": 2 }]) {
            for (const more of [{}, { "resources": ids }, { "resources": [remote.id] }, { "resources": [ids[0], remote.id], "distribution": { "mode": "replicas", "shares": [1, 3] } }]) {
                const label = JSON.stringify({ ...steps, ...more });
                const data = (phased) => samples({ "count": 14, "batch": 4, phased, weight });
                const phased = await gw.model.create(twoNetworks([sgd(steps), adam(steps)], { ...weighted, ...more }));
                const logs = await phased.fit(data(true), { "epochs": 2 });
                const first = await gw.model.create(oneNetwork("a", sgd(steps), { ...weighted, ...more }));
                const second = await gw.model.create(oneNetwork("b", adam(steps), { ...weighted, ...more }));
                const alone = [await first.fit(data(false), { "epochs": 2 }), await second.fit(data(false), { "epochs": 2 })];
                assertSameWeights(await weightsOf(phased, "a"), await weightsOf(first), `the first phase, ${label}`);
                assertSameWeights(await weightsOf(phased, "b/"), await weightsOf(second), `the second phase, ${label}`);
                assert.deepEqual(logs.map((epoch) => epoch.losses.train), alone[0].map((epoch, index) => [epoch.losses.train[0], alone[1][index].losses.train[0]]), label);
                assert.deepEqual((await phased.evaluate(data(true))).losses, [(await first.evaluate(data(false))).losses[0], (await second.evaluate(data(false))).losses[0]], label);
                await Promise.all([phased, first, second].map((model) => model.dispose()));
            }
        }
    } finally {
        await remote.remove();
    }
});

test("an objective's mean is the sum of its weighted values over the sum of the weights; weights of 1 change nothing", async () => {
    // A learning rate of 0: the logs are the objectives of the starting weights.
    const still = () => [sgd({ "learningRate": 0 }), sgd({ "learningRate": 0 })];
    const plain = await gw.model.create(twoNetworks(still()));
    const rows = Array.from({ "length": 12 }, (_, index) => index);
    using inputs = new gw.data.Tensor(rows.flatMap(xOf), [12, 3]);
    const outputs = await plain.predict([inputs, null]);
    const values = await Promise.all(outputs.map((output) => output.data()));
    outputs.forEach((output) => output.dispose());
    const perSample = (network, index) => wantedOf(index).reduce((sum, wanted, at) => sum + (values[network][index * 2 + at] - wanted) ** 2, 0) / 2;
    const expected = [0, 1].map((network) => rows.reduce((sum, index) => sum + weight(index) * perSample(network, index), 0) / rows.reduce((sum, index) => sum + weight(index), 0));
    const model = await gw.model.create(twoNetworks(still(), weighted));
    const [logs] = await model.fit(samples({ weight }), { "epochs": 1 });
    logs.losses.train.forEach((loss, index) => assert.ok(Math.abs(loss - expected[index]) < 1e-6, `${loss} against ${expected[index]}`));
    // Every weight 0: the losses are 0, and nothing trains.
    const none = await gw.model.create(twoNetworks(undefined, weighted));
    const before = await weightsOf(none);
    assert.deepEqual((await none.fit(samples({ "weight": () => 0 }), { "epochs": 1 }))[0].losses.train, [0, 0]);
    assertSameWeights(await weightsOf(none), before, "weights of 0");
    // No weights from the loader are weights of 1, and those train as a model without them.
    const ones = await gw.model.create(twoNetworks(undefined, weighted));
    const unweighted = await gw.model.create(twoNetworks());
    assert.deepEqual(await ones.fit(samples(), { "epochs": 2 }), await unweighted.fit(samples(), { "epochs": 2 }));
    assertSameWeights(await weightsOf(ones), await weightsOf(unweighted), "weights of 1");
    await assert.rejects(unweighted.fit(samples({ weight }), { "epochs": 1 }), /The dataset's samples have a "weight", but the model takes none/);
    await Promise.all([plain, model, none, ones, unweighted].map((each) => each.dispose()));
});

test("each weighted phase's step agrees with the interpreter bit for bit, fused, split and accumulated", () => {
    const rows = [0, 1, 2, 3, 4, 5];
    const feedsOf = (built) => ({
        [built.inputNames[0]]: [rows.flatMap(xOf), [6, 3]],
        [built.inputNames[1]]: [rows.flatMap(wantedOf), [6, 2]],
        [built.sampleWeight]: [rows.map(weight), [6]],
        ...weightFeeds(built)
    });
    const rate = { "optimizer:learningRate": [[0.1], [], "float64"] };
    const options = { "backend": CPU.name, device };
    const fused = buildModel(adversaries(() => weighted));
    fused.phases.forEach((phase) => compareWithInterpreter(fused.graph, phase.train, { ...feedsOf(fused), ...rate }, options));
    compareWithInterpreter(fused.graph, fused.evaluate, feedsOf(fused), options);
    assert.deepEqual(fused.lossDivisors, [2, 3]);
    assert.deepEqual(fused.phases.map((phase) => [phase.positions, phase.weightAt]), [[[0, 2], 1], [[1, 3], 1]]);
    fused.release();
    const split = buildModel(adversaries(() => weighted), { "parallel": true });
    for (const phase of split.phases) {
        assert.deepEqual(phase.split.divisorInputs, ["divisor:0"]);
        compareWithInterpreter(split.graph, phase.split.divisors, feedsOf(split), options);
        compareWithInterpreter(split.graph, phase.split.gradients, { ...feedsOf(split), "divisor:0": [[0.75], [], "float32"] }, options);
    }
    split.release();
    const adding = adversaries(() => weighted);
    adding.phases.forEach((phase) => {
        phase.optimizer = sgd({ "accumulationSteps": 2 });
    });
    const accumulated = buildModel(adding);
    accumulated.phases.forEach((phase) => {
        compareWithInterpreter(accumulated.graph, phase.train, feedsOf(accumulated), options);
        compareWithInterpreter(accumulated.graph, phase.apply, rate, options);
    });
    assert.ok(!accumulated.graph.inputs.has("optimizer:batchWeight"), "a batch weighs the sum of its weights, in the graph");
    accumulated.release();
});

test("a weighted GAN: on two resources and in sections as on one; rounds; a checkpoint resumes bit for bit", async () => {
    const trained = async (more = {}, epochs = 3) => {
        const model = await gw.model.create(adversaries(() => ({ ...weighted, ...more })));
        const logs = await model.fit(samples({ weight }), { epochs });
        return { model, "weights": await weightsOf(model), "losses": logs.map((epoch) => epoch.losses.train) };
    };
    const one = await trained();
    const two = await trained({ "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 1 } });
    assertWeightsClose(two.weights, one.weights, 1e-5, "two resources");
    const layers = { "generatorHidden": ids[0], "generator": ids[1], "critic": ids[1] };
    const cut = await trained({ "resources": ids, "distribution": { "mode": "sections", layers } });
    assertSameWeights(cut.weights, one.weights, "sections");
    assert.deepEqual(cut.losses, one.losses);
    const parts = await trained({ "resources": ids, "distribution": { "mode": "sections", layers, "microbatches": 2 } });
    assertWeightsClose(parts.weights, one.weights, 1e-5, "sections in parts");
    const rounds = await trained({ "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 2 } });
    assert.ok(Object.values(rounds.weights).flat().every(Number.isFinite));

    const stopped = await trained({}, 1);
    const resumed = await gw.model.import(await exportBytes(stopped.model, { "optimizer": true }));
    await resumed.fit(samples({ weight }), { "epochs": 2 });
    // The counted epochs differ (the dataset is not shuffled), the weights do not.
    assertSameWeights(await weightsOf(resumed), one.weights, "resumed");
    await Promise.all([one, two, cut, parts, rounds, stopped].map(({ model }) => model.dispose()));
    await resumed.dispose();
});
