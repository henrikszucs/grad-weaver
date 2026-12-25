// fit()'s options that watch a value (src/model/monitor.js): `earlyStopping`, which ends training
// and puts the best epoch's weights back, and `reduceOnPlateau`, which lowers the learning rate, and
// what a checkpoint keeps of it.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose, assertSameValues, CPU } from "../../helpers/helpers.js";
import { machine } from "../../helpers/machines.js";
import { arrayDataset, exportBytes } from "../../helpers/models.js";
import { bestWeightsRestored, scriptedValidation } from "../../helpers/watched-models.js";
import { freeAll, numbersOf, weightsDataset, weightsModel } from "../../helpers/weight-models.js";

async function mastersOf(model) {
    const weights = await model.getWeights({ "weights": "master" });
    const numbers = await numbersOf(weights);
    freeAll(weights);
    return numbers;
}

function assertSameWeights(actual, expected) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected));
    Object.keys(expected).forEach((name) => assertSameValues(actual[name], expected[name], name));
}

/**
 * Trains a model with one scripted value per epoch, and resolves to { epochs, rates, best }: the
 * epochs it ran, their learning rates, and the epoch (from 0) whose weights it ended with. The
 * value is the metric "watched" on the validation data, or with `on: "train"` on the training data.
 */
async function trainScripted(values, options, { on = "val", optimizer = new gw.optimizers.SGD({ "learningRate": 0.5 }) } = {}) {
    const input = new gw.layers.Input({ "shape": [1] });
    const told = new gw.layers.Input({ "shape": [1] });
    const output = new gw.layers.Dense({ "units": 1, "name": "line" }).connect(input);
    // The scripted value goes through the model unchanged: its mean absolute error from 0.
    const script = new gw.layers.Reshape({ "targetShape": [1] }).connect(told);
    const model = await gw.model.create({
        "inputs": [input, told], "outputs": [output, script], "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()], "lossWeights": [1, 0],
        "metrics": [new gw.metrics.MeanAbsoluteError({ "name": "line" }), new gw.metrics.MeanAbsoluteError({ "name": "watched", "output": 1 })], optimizer
    });
    const datasetOf = (scripted) => {
        let epoch = 0;
        const dataset = new gw.data.Dataset(async () => ({
            "x": [new gw.data.Tensor([1], [1]), new gw.data.Tensor([scripted ? values[epoch++] : 0], [1])],
            "y": [new gw.data.Tensor([1000], [1]), new gw.data.Tensor([0], [1])]
        }), { "batch": 1 });
        dataset.add(0);
        return dataset;
    };
    const states = [];
    const history = await model.fit(datasetOf(on === "train"), {
        "epochs": values.length,
        ...(on === "val" ? { "validationData": datasetOf(true) } : {}),
        ...options,
        "callbacks": { "onEpochEnd": async () => states.push((await mastersOf(model))["line/kernel"][0]) }
    });
    const kernel = (await mastersOf(model))["line/kernel"][0];
    await model.dispose();
    return { "epochs": history.length, "rates": history.map((logs) => logs.learningRate), "best": states.indexOf(kernel) };
}

// A rate small enough that every epoch moves the weight towards its target, to a value of its own.
const slow = () => ({ "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01 }) });
// The epochs a scripted training ran, and the one whose weights it ended with.
const stoppedAt = async (...args) => {
    const { epochs, best } = await trainScripted(...args);
    return [epochs, best];
};
const stopOn = (options) => ({ "earlyStopping": { "monitor": "watched", "mode": "min", ...options } });

async function assertBestRestored(options) {
    const tensors = gw.memory().tensors;
    const { epochs, equal, moved } = await bestWeightsRestored(options);
    assert.equal(epochs, 5);
    equal.forEach(([what, best, after]) => assertSameValues(after, best, what));
    moved.forEach(([what, last, after]) => assert.notDeepEqual(after, last, `${what}: training moved it`));
    assert.equal(gw.memory().tensors, tensors, "no tensor is left");
}

test("early stopping ends with the best epoch's weights, bit for bit", async () => {
    await assertBestRestored({ "plan": false });
    await assertBestRestored({ "plan": true });
});

test("early stopping restores the weights on several resources, in sections and on another instance", async () => {
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    const remote = await machine();
    try {
        for (const plan of [false, true]) {
            await assertBestRestored({ plan, "resources": ids });
            await assertBestRestored({ plan, "resources": ids, "distribution": { "mode": "sections", "layers": { "hidden": ids[0], "normal": ids[0], "middle": ids[1], "scores": ids[1] } } });
            await assertBestRestored({ plan, "resources": [remote.id] });
            await assertBestRestored({ plan, "resources": [ids[0], remote.id] });
        }
    } finally {
        await remote.remove();
        await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
    }
});

test("patience counts the epochs in a row that brought nothing better", async () => {
    assert.deepEqual(await stoppedAt([5, 4, 4, 3, 3, 3, 1], stopOn({ "patience": 2 }), slow()), [6, 3]);
    assert.deepEqual(await stoppedAt([5, 6, 1], stopOn({ "patience": 1 }), slow()), [2, 0]);
    // Never stopped: the best epoch's weights all the same.
    assert.deepEqual(await stoppedAt([5, 1, 2, 3], stopOn({ "patience": 9 }), slow()), [4, 1]);
    // A metric that should grow.
    assert.deepEqual(await stoppedAt([1, 3, 2, 2, 9], stopOn({ "patience": 2, "mode": "max" }), slow()), [4, 1]);
    // Without validation data, the values of training.
    assert.deepEqual(await stoppedAt([5, 4, 6, 7, 1], stopOn({ "patience": 2 }), { "on": "train", ...slow() }), [4, 1]);
});

test("minDelta is what patience asks for; the weights are of the best value all the same", async () => {
    // 4.5 and 4.2 are better than 5, but not by 1: training stops, with the weights of 4.2.
    assert.deepEqual(await stoppedAt([5, 4.5, 4.2, 1], stopOn({ "patience": 2, "minDelta": 1 }), slow()), [3, 2]);
    // Small steps add up: 3.9 is more than 1 better than 5.
    assert.deepEqual(await stoppedAt([5, 4.5, 3.9, 3.8, 3.7, 1], stopOn({ "patience": 2, "minDelta": 1 }), slow()), [5, 4]);
});

test("NaN and infinity are never better", async () => {
    assert.deepEqual(await stoppedAt([NaN, 5, NaN, NaN, 1], stopOn({ "patience": 2 }), slow()), [4, 1]);
    // No epoch was good: the weights of the last stay.
    assert.deepEqual(await stoppedAt([NaN, Infinity, NaN, 1], stopOn({ "patience": 3 }), slow()), [3, 2]);
    // A fixed bug: an infinity in the better direction was the best, and nothing after it could be.
    assert.deepEqual(await stoppedAt([5, -Infinity, 4, 4, 4, 1], stopOn({ "patience": 2 }), slow()), [5, 2]);
});

test("restoreBestWeights: false keeps the weights of the last step", async () => {
    assert.deepEqual(await stoppedAt([5, 1, 2, 3, 4], stopOn({ "patience": 2, "restoreBestWeights": false }), slow()), [4, 3]);
});

test("the loss that is watched is the losses times their weights", async () => {
    const input = new gw.layers.Input({ "shape": [1] });
    const outputs = [1, 2].map(() => new gw.layers.Dense({ "units": 1, "trainable": false, "kernelInitializer": new gw.initializers.Zeros() }).connect(input));
    const model = await gw.model.create({
        "inputs": [input], outputs, "losses": outputs.map(() => new gw.losses.MeanSquaredError()), "lossWeights": [1, 10],
        "optimizer": new gw.optimizers.SGD({ "learningRate": 0 })
    });
    // The outputs are 0. The first loss falls, 9, 4, 1, and the second grows, 1, 4, 9.
    let loaded = 0;
    const validationData = new gw.data.Dataset(async () => {
        const epoch = loaded++;
        return { "x": new gw.data.Tensor([0], [1]), "y": [new gw.data.Tensor([3 - epoch], [1]), new gw.data.Tensor([1 + epoch], [1])] };
    });
    validationData.add(0);
    const dataset = new gw.data.Dataset(async () => ({ "x": new gw.data.Tensor([0], [1]), "y": [new gw.data.Tensor([0], [1]), new gw.data.Tensor([0], [1])] }));
    dataset.add(0);
    const history = await model.fit(dataset, { "epochs": 3, validationData, "earlyStopping": { "patience": 1 } });
    assert.equal(history.length, 2);
    await model.dispose();
});

test("a signal that stops training, in an epoch or between two, leaves the best weights too", async () => {
    for (const when of ["onBatchEnd", "onEpochEnd"]) {
        const model = await weightsModel();
        const stop = new AbortController();
        const states = [];
        let batches = 0;
        const history = await model.fit(weightsDataset(), {
            "epochs": 8, "validationData": scriptedValidation([40, 10, 20, 30, 40]), "earlyStopping": { "patience": 8 }, "signal": stop.signal,
            "callbacks": {
                "onBatchEnd": () => {
                    batches++;
                    if (when === "onBatchEnd" && batches === 10) {   // the first of 3 in epoch 4
                        stop.abort();
                    }
                },
                "onEpochEnd": async (epoch) => {
                    states.push(await mastersOf(model));
                    if (when === "onEpochEnd" && epoch === 2) {
                        stop.abort();
                    }
                }
            }
        });
        assert.equal(history.length, 3);
        assertSameWeights(await mastersOf(model), states[1]);
        await model.dispose();
    }
});

test("a model disposed from a callback ends quietly, and a failing one keeps its weights", async () => {
    const disposed = await weightsModel({ "plan": false });
    const history = await disposed.fit(weightsDataset(), { "epochs": 5, "earlyStopping": { "patience": 5 }, "callbacks": { "onEpochEnd": () => disposed.dispose() } });
    assert.equal(history.length, 1);

    const model = await weightsModel({ "plan": false });
    const states = [];
    const failing = model.fit(weightsDataset(), {
        "epochs": 5, "validationData": scriptedValidation([10, 20, 30]), "earlyStopping": { "patience": 5 },
        "callbacks": {
            "onEpochEnd": async (epoch) => {
                states.push(await mastersOf(model));
                if (epoch === 1) {
                    throw new Error("the callback's");
                }
            }
        }
    });
    await assert.rejects(failing, /the callback's/);
    assertSameWeights(await mastersOf(model), states[1]);
    await model.dispose();
});

test("reduceOnPlateau multiplies the learning rate, down to minLearningRate", async () => {
    const reduce = (options) => ({ "reduceOnPlateau": { "monitor": "watched", "mode": "min", ...options } });
    const ratesOf = async (values, options, optimizer) => (await trainScripted(values, options, optimizer)).rates;
    // Not better in epochs 3 and 4 (from 1): the fifth has half the rate. Then counted afresh.
    assert.deepEqual(await ratesOf([5, 4, 4, 4, 4, 4, 4, 3], reduce({ "factor": 0.5, "patience": 2 })), [0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.125, 0.125]);
    assertClose(await ratesOf([1, 1, 1, 1, 1], reduce({ "patience": 1, "minLearningRate": 0.02 })), [0.5, 0.5, 0.05, 0.02, 0.02], 1e-12);
    // The default patience is 10 and the default factor 0.1.
    assertClose((await ratesOf(new Array(12).fill(1), reduce({}))).slice(10), [0.5, 0.05], 1e-12);
    // A rate that is a function of the step, or a schedule, is scaled.
    const schedule = new gw.optimizers.schedules.ExponentialDecay({ "initialLearningRate": 1, "decaySteps": 1, "decayRate": 0.5 });
    for (const learningRate of [(step) => 0.5 ** step, schedule]) {
        assert.deepEqual(await ratesOf([1, 1, 1, 1], reduce({ "factor": 0.25, "patience": 1 }), { "optimizer": new gw.optimizers.SGD({ learningRate }) }), [1, 0.5, 0.0625, 0.0078125]);
    }
});

test("both helpers work together, each with its own count", async () => {
    const options = { "monitor": "watched", "mode": "min" };
    const { epochs, rates, best } = await trainScripted([5, 4, 4, 4, 4, 4, 1], { "earlyStopping": { ...options, "patience": 4 }, "reduceOnPlateau": { ...options, "patience": 2, "factor": 0.5 } }, { "optimizer": new gw.optimizers.SGD({ "learningRate": 0.0625 }) });
    assert.deepEqual([epochs, best], [6, 1]);
    assert.deepEqual(rates, [0.0625, 0.0625, 0.0625, 0.0625, 0.03125, 0.03125]);
});

// The epochs of `offsets` from a model, its rate halved whenever the loss was not better.
const reduced = (offsets) => ({ "epochs": offsets.length, "validationData": scriptedValidation(offsets), "reduceOnPlateau": { "patience": 1, "factor": 0.5 } });

test("a reduced rate trains as a schedule with the same rates", async () => {
    const model = await weightsModel({ "plan": false });
    const history = await model.fit(weightsDataset(), reduced([10, 20, 30, 40]));
    const rates = history.map((logs) => logs.learningRate);
    assert.deepEqual(rates, [0.05, 0.05, 0.025, 0.0125]);
    const scheduled = await weightsModel({ "plan": false, "optimizer": new gw.optimizers.Adam({ "learningRate": (step) => rates[Math.floor(step / 3)] }) });
    await scheduled.fit(weightsDataset(), { "epochs": 4 });
    assertSameWeights(await mastersOf(model), await mastersOf(scheduled));
    await Promise.all([model.dispose(), scheduled.dispose()]);
});

test("a checkpoint keeps the reduced rate, and so does the next fit()", async () => {
    const model = await weightsModel();
    let checkpoint;
    await model.fit(weightsDataset(), {
        ...reduced([10, 20]),
        // Saved in the callback of the epoch that reduced it.
        "callbacks": {
            "onEpochEnd": async (epoch) => {
                checkpoint = epoch === 1 ? await exportBytes(model, { "optimizer": true }) : null;
            }
        }
    });
    const resumed = await gw.model.import(checkpoint);
    const histories = await Promise.all([model, resumed].map((each) => each.fit(weightsDataset(), { "epochs": 2 })));
    histories.forEach((history) => assert.deepEqual(history.map((logs) => logs.learningRate), [0.025, 0.025]));
    assertSameWeights(await mastersOf(resumed), await mastersOf(model));

    // A model file is not a checkpoint, and an optimizer that replaces the file's has its own rate.
    const plain = await gw.model.import(await exportBytes(model));
    const replaced = await gw.model.import(checkpoint, { "optimizer": new gw.optimizers.Adam({ "learningRate": 0.1 }) });
    const narrow = await gw.model.import(checkpoint, { "compile": { "precision": "bfloat16" } });
    for (const [each, rate] of [[plain, 0.05], [replaced, 0.1], [narrow, 0.025]]) {
        const [logs] = await each.fit(weightsDataset(), { "epochs": 1 });
        assert.equal(logs.learningRate, rate);
    }
    await Promise.all([model, resumed, plain, replaced, narrow].map((each) => each.dispose()));
});

test("an optimizer that a file cannot hold, given again, goes on with the reduced rate", async () => {
    const optimizer = () => new gw.optimizers.Adam({ "learningRate": () => 0.05 });
    const model = await weightsModel({ "plan": false, "optimizer": optimizer() });
    await model.fit(weightsDataset(), reduced([10, 20]));
    const resumed = await gw.model.import(await exportBytes(model, { "optimizer": true }), { "optimizer": optimizer() });
    const [logs] = await resumed.fit(weightsDataset(), { "epochs": 1 });
    assert.equal(logs.learningRate, 0.025);
    await Promise.all([model.dispose(), resumed.dispose()]);
});

test("a checkpoint of a rate that was never reduced has the counters it always had", async () => {
    const model = await weightsModel({ "plan": false });
    const headerOf = (bytes) => JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer).getUint32(8, true))));
    await model.fit(weightsDataset(), { "epochs": 1 });
    assert.deepEqual(headerOf(await exportBytes(model, { "optimizer": true })).training, { "step": 3, "epoch": 1 });
    await model.fit(weightsDataset(), reduced([10, 20]));
    const bytes = await exportBytes(model, { "optimizer": true });
    assert.deepEqual(headerOf(bytes).training, { "step": 9, "epoch": 3, "rateScale": 0.5 });
    // A scale that cannot be one is refused: 0.5 written as 5.5.
    const at = Buffer.from(bytes).indexOf("\"rateScale\":0.5") + "\"rateScale\":".length;
    bytes[at] = "5".charCodeAt(0);
    await assert.rejects(gw.model.import(bytes), /damaged: the scale of its learning rate is not from 0 to 1/);
    await model.dispose();
});

test("options that do not fit are refused before anything trains", async () => {
    const model = await weightsModel({ "plan": false, "metrics": [new gw.metrics.MeanAbsoluteError({ "name": "error" })] });
    const before = await mastersOf(model);
    const refused = (options, pattern) => assert.rejects(model.fit(weightsDataset(), { "epochs": 1, ...options }), (error) => error instanceof TypeError && pattern.test(error.message), String(pattern));
    await refused({ "earlyStopping": true }, /"earlyStopping" must be an object/);
    await refused({ "earlyStopping": {} }, /"earlyStopping": "patience" must be a positive integer/);
    await refused({ "earlyStopping": { "patience": 0 } }, /"patience" must be a positive integer/);
    await refused({ "earlyStopping": { "patience": 1.5 } }, /"patience" must be a positive integer/);
    await refused({ "earlyStopping": { "patience": 1, "minDelta": -1 } }, /"earlyStopping": "minDelta" must be a non-negative number/);
    await refused({ "earlyStopping": { "patience": 1, "restoreBest": true } }, /"earlyStopping": there is no option "restoreBest"/);
    await refused({ "earlyStopping": { "patience": 1, "restoreBestWeights": 1 } }, /"restoreBestWeights" must be true or false/);
    await refused({ "earlyStopping": { "patience": 1, "monitor": "accuracy" } }, /"monitor" must be "loss" or the name of one of the model's metrics \("error"\)/);
    await refused({ "earlyStopping": { "patience": 1, "monitor": "error" } }, /"mode" must be "min" or "max": whether a smaller or a larger "error" is better/);
    await refused({ "earlyStopping": { "patience": 1, "mode": "auto" } }, /"mode" must be "min" or "max"\./);
    await refused({ "reduceOnPlateau": { "factor": 1 } }, /"reduceOnPlateau": "factor" must be above 0 and below 1/);
    await refused({ "reduceOnPlateau": { "minLearningRate": -1 } }, /"minLearningRate" must be a non-negative number/);
    await refused({ "reduceOnPlateau": { "cooldown": 1 } }, /"reduceOnPlateau": there is no option "cooldown"/);
    assertSameWeights(await mastersOf(model), before);
    await model.dispose();
});

test("a metric's name that two metrics have is refused, and a loaded model is watched by name", async () => {
    const input = new gw.layers.Input({ "shape": [2] });
    const output = new gw.layers.Dense({ "units": 1 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()],
        "metrics": ["error", "error", "other"].map((name) => new gw.metrics.MeanAbsoluteError({ name })), "optimizer": new gw.optimizers.SGD({ "learningRate": 0 })
    });
    const dataset = arrayDataset([{ "x": [1, 2], "y": [3] }]);
    await assert.rejects(model.fit(dataset, { "epochs": 1, "earlyStopping": { "patience": 1, "monitor": "error", "mode": "min" } }), /several metrics named "error"/);
    const loaded = await gw.model.import(await exportBytes(model));
    // With a rate of 0 nothing gets better: the second epoch is the last.
    const history = await loaded.fit(dataset, { "epochs": 5, "earlyStopping": { "patience": 1, "monitor": "other", "mode": "min" } });
    assert.equal(history.length, 2);
    await Promise.all([model.dispose(), loaded.dispose()]);
});
