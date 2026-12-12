// Gradient accumulation (the optimizer's accumulationSteps, src/model/build/accumulate.js): several
// batches train as one that many times as large, the learning rate follows the updates, a group
// goes on over epochs and checkpoints, and on several resources and another instance.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose, assertSameValues, CPU } from "../../helpers/helpers.js";
import { trainAccumulated } from "../../helpers/accumulated-models.js";
import { machine } from "../../helpers/machines.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";
import { weightedDataset, weightedModel, weightedSamples } from "../../helpers/weighted-models.js";
import { freeAll, numbersOf } from "../../helpers/weight-models.js";

function assertWeightsClose(actual, expected, tolerance) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected));
    Object.keys(expected).forEach((name) => assertClose(actual[name], expected[name], tolerance));
}

function assertSameWeights(actual, expected) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected));
    Object.keys(expected).forEach((name) => assertSameValues(actual[name], expected[name], name));
}

test("four batches to an update train as one batch four times as large", async () => {
    for (const optimizer of [
        (given) => new gw.optimizers.SGD({ "learningRate": 0.1, "momentum": 0.9, ...given }),
        (given) => new gw.optimizers.Adam({ "learningRate": 0.02, "clipNorm": 0.5, ...given }),
        (given) => new gw.optimizers.AdamW({ "learningRate": new gw.optimizers.schedules.ExponentialDecay({ "initialLearningRate": 0.05, "decaySteps": 1, "decayRate": 0.5 }), ...given })
    ]) {
        const large = await trainAccumulated({ "batch": 32, optimizer });
        const accumulated = await trainAccumulated({ "steps": 4, optimizer });
        assertWeightsClose(accumulated.weights, large.weights, 1e-5);
        accumulated.history.forEach((logs, epoch) => assert.equal(logs.learningRate, large.history[epoch].learningRate));
        // Batches of their own train otherwise.
        const separate = await trainAccumulated({ optimizer });
        assert.notDeepEqual(separate.weights, large.weights);
    }
});

test("a smaller last batch weighs less, as in one large batch", async () => {
    const large = await trainAccumulated({ "batch": 30, "count": 30 });
    const accumulated = await trainAccumulated({ "steps": 4, "count": 30 });
    assertWeightsClose(accumulated.weights, large.weights, 1e-5);
});

test("with weights, a batch weighs as much as its samples' weights, on one resource and on two", async () => {
    // One loss that divides by the weights; the first batch's weigh nothing at all.
    const samples = weightedSamples(20).map((sample, index) => ({ ...sample, "weight": index < 5 ? 0 : sample.weight }));
    const train = async (batch, accumulationSteps, resources) => {
        const options = weightedModel({ "sampleWeights": true, resources, "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05, accumulationSteps }) });
        const model = await gw.model.create({ ...options, "outputs": [options.outputs[0]], "losses": [options.losses[0]], "lossWeights": [1] });
        const dataset = new gw.data.Dataset(async ({ x, y, weight }) => ({ "x": new gw.data.Tensor(x, [4]), "y": new gw.data.Tensor([y[0]], [], { "dtype": "int32" }), weight }), { batch });
        dataset.add(...samples);
        await model.fit(dataset, { "epochs": 2 });
        const kept = await model.getWeights({ "weights": "master" });
        const weights = await numbersOf(kept);
        freeAll(kept);
        await model.dispose();
        return weights;
    };
    const large = await train(20, 1);
    assertWeightsClose(await train(5, 4), large, 1e-5);
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    try {
        assertWeightsClose(await train(5, 4, ids), large, 1e-5);
    } finally {
        await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
    }
    // Several losses: the batches weigh by their sizes, close to one large batch, not equal to it.
    const both = async (batch, accumulationSteps) => {
        const model = await gw.model.create(weightedModel({ "sampleWeights": true, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05, accumulationSteps }) }));
        await model.fit(weightedDataset(samples, { batch }), { "epochs": 1 });
        const kept = await model.getWeights();
        const weights = await numbersOf(kept);
        freeAll(kept);
        await model.dispose();
        return weights;
    };
    assertWeightsClose(await both(5, 4), await both(20, 1), 0.05);
});

test("the learning rate and Adam's corrections follow the updates, the random numbers the batches", async () => {
    const asked = [];
    const { history } = await trainAccumulated({ "steps": 2, "epochs": 2, "optimizer": (given) => new gw.optimizers.SGD({ "learningRate": (step) => asked.push(step) && 0.1, ...given }) });
    // 8 batches, 4 updates: each batch asks for its group's rate.
    assert.deepEqual(asked, [0, 0, 1, 1, 2, 2, 3, 3]);
    assert.deepEqual(history.map((logs) => logs.learningRate), [0.1, 0.1]);
    // Dropout draws numbers of its own for every batch: two batches of 4 are not one of 8.
    const dropped = async (steps, batch) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.Ones() }).connect(new gw.layers.Dropout({ "rate": 0.5, "seed": 3 }).connect(input));
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "accumulationSteps": steps }) });
        await model.fit(arrayDataset(waveSamples(8), { batch }), { "epochs": 1 });
        const kept = await model.getWeights();
        const weights = await numbersOf(kept);
        freeAll(kept);
        await model.dispose();
        return weights;
    };
    assert.notDeepEqual(await dropped(2, 4), await dropped(1, 8));
});

test("a group goes on in the next epoch, and a checkpoint in the middle of one resumes bit for bit", async () => {
    const make = async () => {
        const input = new gw.layers.Input({ "name": "values", "shape": [8] });
        const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": 4 }) }).connect(input);
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05, "accumulationSteps": 2 }) });
    };
    const masters = async (model) => {
        const kept = await model.getWeights({ "weights": "master" });
        const weights = await numbersOf(kept);
        freeAll(kept);
        return weights;
    };
    // 3 batches an epoch, 2 to an update: the second epoch's first batch ends the first's group.
    const dataset = () => arrayDataset(waveSamples(24), { "batch": 8 });
    const whole = await make();
    await whole.fit(dataset(), { "epochs": 3 });
    const halves = await make();
    await halves.fit(dataset(), { "epochs": 1 });
    const before = await masters(halves);
    const resumed = await gw.model.import(await exportBytes(halves, { "optimizer": true }));
    await halves.fit(dataset(), { "epochs": 2 });
    await resumed.fit(dataset(), { "epochs": 2 });
    assertSameWeights(await masters(halves), await masters(whole));
    assertSameWeights(await masters(resumed), await masters(whole));
    // The batch left over had added its gradients up, and changed no weight.
    const single = await make();
    await single.fit(arrayDataset(waveSamples(16), { "batch": 8 }), { "epochs": 1 });
    assertSameWeights(before, await masters(single));
    await Promise.all([whole, halves, resumed, single].map((model) => model.dispose()));
});

test("on several resources, balanced or not, and on another instance, as on one", async () => {
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    const remote = await machine();
    try {
        const large = await trainAccumulated({ "batch": 32 });
        for (const options of [
            { "resources": ids },
            { "resources": ids, "distribution": { "mode": "replicas", "shares": [1, 3] } },
            { "resources": [remote.id] },
            { "resources": [ids[0], remote.id] }
        ]) {
            const accumulated = await trainAccumulated({ "steps": 4, ...options });
            assertWeightsClose(accumulated.weights, large.weights, 1e-5);
        }
        await assert.rejects(trainAccumulated({ "steps": 2, "resources": ids, "distribution": { "mode": "sections", "layers": { "hidden": ids[0], "scores": ids[1] } } }), /A model in sections .* cannot accumulate gradients yet/);
    } finally {
        await remote.remove();
        await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
    }
});

test("accumulationSteps is checked, saved with the optimizer, and 1 changes nothing", async () => {
    for (const accumulationSteps of [0, 1.5, "2", Infinity]) {
        assert.throws(() => new gw.optimizers.Adam({ accumulationSteps }), /"accumulationSteps" must be a positive integer/);
    }
    assert.deepEqual(new gw.optimizers.SGD({ "accumulationSteps": 3 }).settings(), { "learningRate": 0.01, "accumulationSteps": 3, "momentum": 0, "nesterov": false });
    assert.equal("accumulationSteps" in new gw.optimizers.SGD({ "accumulationSteps": 1 }).settings(), false);
    // Loaded again, a model accumulates as it did.
    const input = new gw.layers.Input({ "shape": [8] });
    const output = new gw.layers.Dense({ "units": 2 }).connect(input);
    const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "accumulationSteps": 3 }) });
    const loaded = await gw.model.import(await exportBytes(model));
    assert.deepEqual(loaded.summary().layers.length, model.summary().layers.length);
    const [logs] = await loaded.fit(arrayDataset(waveSamples(8), { "batch": 2 }), { "epochs": 1 });
    assert.equal(logs.learningRate, 0.001);
    const plain = await trainAccumulated({ "steps": 1 });
    const once = await trainAccumulated({ "optimizer": (given) => new gw.optimizers.Adam({ "learningRate": 0.02, "accumulationSteps": 1, ...given }) });
    assertSameWeights(once.weights, plain.weights);
    await Promise.all([model.dispose(), loaded.dispose()]);
});
