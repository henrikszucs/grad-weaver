// A training loop of one's own over a model in a Computation (src/ops/eager/predict.js, weights.js,
// loss.js, update.js; docs/plans/done/2026-12-30-training-loops-over-models.md), on the CPU: a loop that
// writes fit()'s step out leaves every variable that fit() leaves (weights, batch normalization's
// statistics, masters, the optimizer's state) and the same count of training steps, bit for bit,
// for every kind of layer at batches 1, 3 and 7, every optimizer in both forms with a schedule,
// clipping, weight decay and averages, in bfloat16 and float16, with sample weights and loss
// weights; fit() and a checkpoint go on from where a loop left the model; and a model imported
// with an optimizer but no losses trains with a loss of one's own.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { batchesOf, disposeBatches, fitOn, inputsFor, loopOn, modelOf, NETWORKS, trainingState, twins } from "../../helpers/training-loops.js";

const { optimizers } = gw;

// Whether two copies of a model keep the same: every variable bit for bit, and the count of steps.
async function sameTraining(fitted, looped, label) {
    const [a, b] = [await trainingState(fitted), await trainingState(looped)];
    assert.equal(b.step, a.step, `${label}: the count of training steps`);
    assert.deepEqual(Object.keys(b.variables), Object.keys(a.variables), `${label}: the variables`);
    for (const [name, values] of Object.entries(a.variables)) {
        assertSameValues(b.variables[name], values, `${label}: "${name}"`);
    }
}

// Two copies of the model that `made` resolves to, trained on `count` batches of `batch` samples
// by fit() and by a loop; asserts that they agree, and frees them.
async function loopsAsFit(made, kind, { count = 3, batch = 3, label = kind, options = {}, dtype = "float32" } = {}) {
    const { fitted, looped } = await twins(await made, options);
    const batches = await batchesOf(fitted, kind, { count, batch, dtype });
    try {
        await fitOn(fitted, batches);
        const losses = await loopOn(looped, batches);
        assert.ok(losses.every(Number.isFinite), `${label}: finite losses`);
        await sameTraining(fitted, looped, label);
    } finally {
        disposeBatches(batches);
        await Promise.all([fitted.dispose(), looped.dispose()]);
    }
}

test("a loop that writes fit()'s step out leaves fit()'s every variable and count, bit for bit: every kind of layer (batch normalization, attention, an LSTM, dropout, regularizers and a layer's own loss term, a layer shared by two inputs, two outputs), at batches 1, 3 and 7", async () => {
    for (const kind of Object.keys(NETWORKS)) {
        for (const batch of [1, 3, 7]) {
            await loopsAsFit(modelOf(kind), kind, { batch, "label": `${kind} at batch ${batch}` });
        }
    }
});

test("for every optimizer, in forms \"keras\" and \"pytorch\", with a schedule, clipNorm, clipValue, weight decay and averages (ema)", async () => {
    const schedule = () => new optimizers.schedules.ExponentialDecay({ "initialLearningRate": 0.02, "decaySteps": 2, "decayRate": 0.5 });
    const cases = [];
    for (const form of ["keras", "pytorch"]) {
        cases.push(
            [`SGD, ${form}`, () => new optimizers.SGD({ "learningRate": 0.05, form })],
            [`SGD with Nesterov's momentum, ${form}`, () => new optimizers.SGD({ "learningRate": 0.05, "momentum": 0.9, "nesterov": true, form })],
            [`RMSprop, ${form}`, () => new optimizers.RMSprop({ "learningRate": 0.01, form })],
            [`Adagrad, ${form}`, () => new optimizers.Adagrad({ "learningRate": 0.05, form })],
            [`Adadelta, ${form}`, () => new optimizers.Adadelta({ "learningRate": 1, form })],
            [`Adam on a schedule, ${form}`, () => new optimizers.Adam({ "learningRate": schedule(), form })],
            [`AdamW, ${form}`, () => new optimizers.AdamW({ "learningRate": 0.01, "weightDecay": 0.1, form })],
            [`Adamax, ${form}`, () => new optimizers.Adamax({ "learningRate": 0.01, form })],
            [`Nadam, ${form}`, () => new optimizers.Nadam({ "learningRate": 0.01, form })]
        );
    }
    cases.push(
        ["Lion", () => new optimizers.Lion({ "learningRate": 0.001 })],
        ["clipNorm", () => new optimizers.Adam({ "learningRate": 0.01, "clipNorm": 0.5 })],
        ["clipValue", () => new optimizers.SGD({ "learningRate": 0.05, "clipValue": 0.1 })],
        ["weight decay, biases excluded", () => new optimizers.SGD({ "learningRate": 0.05, "weightDecay": 0.01, "excludeFromWeightDecay": ["bias"] })],
        ["averages (ema)", () => new optimizers.Adam({ "learningRate": 0.01, "ema": { "decay": 0.9 } })]
    );
    for (const [label, optimizer] of cases) {
        await loopsAsFit(modelOf("convolution", { "optimizer": optimizer() }), "convolution", { label });
    }
});

test("in bfloat16 with float32 masters, and in float16 without loss scaling; with sample weights, loss weights and two outputs", async () => {
    for (const kind of ["convolution", "attention", "dropout", "recurrent"]) {
        const compile = { "precision": "bfloat16" };
        await loopsAsFit(modelOf(kind, { compile }), kind, { "label": `bfloat16, ${kind}`, "options": { compile } });
    }
    const compile = { "precision": "float16" };
    await loopsAsFit(modelOf("dense", { compile, "optimizer": new optimizers.Adam({ "learningRate": 0.01, "lossScale": false }) }), "dense", { "label": "float16", "options": { compile } });
    await loopsAsFit(modelOf("two", { "lossWeights": [1, 0.25] }), "two", { "label": "loss weights" });
    await loopsAsFit(modelOf("convolution", { "dtype": "float64" }), "convolution", { "label": "float64", "dtype": "float64" });
});

test("sample weights: a loop that gives fit()'s weights to ops.loss() leaves fit()'s variables; without them, each weighs 1", async () => {
    const { fitted, looped } = await twins(await modelOf("dense", { "sampleWeights": true }));
    const [x] = inputsFor("dense", 4, 7);
    const y = new gw.data.Tensor(Array.from({ "length": 12 }, (_, k) => Math.cos(k)), [4, 3]);
    const weights = [2, 0.5, 0, 1];
    try {
        const dataset = new gw.data.Dataset(async (k) => ({
            "x": new gw.data.Tensor((await x.data()).slice(k * 6, k * 6 + 6), [6]),
            "y": new gw.data.Tensor((await y.data()).slice(k * 3, k * 3 + 3), [3]),
            "weight": weights[k]
        }), { "batch": 4 });
        dataset.add(0, 1, 2, 3);
        await fitted.fit(dataset, { "epochs": 2 });
        using loop = new gw.ops.Computation({
            "models": [looped],
            "call": (ops, inputs, targets, sampleWeight) => {
                const loss = ops.loss(looped, ops.predict(looped, inputs, { "training": true }), targets, { sampleWeight });
                ops.update(looped, ops.gradients(loss, ops.weights(looped)));
                return [loss];
            }
        });
        using given = new gw.data.Tensor(weights, [4]);
        for (let epoch = 0; epoch < 2; epoch++) {
            (await loop.run([x, y, given])).forEach((tensor) => tensor.dispose());
        }
        const fittedState = await trainingState(fitted);
        const loopedState = await trainingState(looped);
        for (const [name, values] of Object.entries(fittedState.variables)) {
            assertSameValues(loopedState.variables[name], values, `"${name}"`);
        }
        // Without weights, ops.loss() weighs each sample 1: as a dataset without them.
        using unweighted = new gw.ops.Computation({ "models": [looped], "call": (ops, inputs, targets) => ops.loss(looped, ops.predict(looped, inputs, { "training": true }), targets) });
        using ones = new gw.ops.Computation({ "models": [looped], "call": (ops, inputs, targets, w) => ops.loss(looped, ops.predict(looped, inputs, { "training": true }), targets, { "sampleWeight": w }) });
        using one = new gw.data.Tensor([1, 1, 1, 1], [4]);
        using a = await unweighted.run([x, y]);
        using b = await ones.run([x, y, one]);
        assertSameValues(await a.data(), await b.data(), "no weights, and a weight of 1 each");
    } finally {
        [x, y].forEach((tensor) => tensor.dispose());
        await Promise.all([fitted.dispose(), looped.dispose()]);
    }
});

test("fit() goes on from where a loop left the model, and a loop from where fit() did; a checkpoint of a loop resumes either", async () => {
    const { fitted, looped } = await twins(await modelOf("dropout", { "optimizer": new optimizers.Adam({ "learningRate": new optimizers.schedules.ExponentialDecay({ "initialLearningRate": 0.02, "decaySteps": 1, "decayRate": 0.7 }) }) }));
    const batches = await batchesOf(fitted, "dropout", { "count": 6, "batch": 3 });
    try {
        await fitOn(fitted, batches);
        // Two runs, two steps of fit(), a checkpoint, then two runs of a loop of the checkpoint's model.
        await loopOn(looped, batches.slice(0, 2));
        await fitOn(looped, batches.slice(2, 4));
        const resumed = await gw.model.import(await exportBytes(looped, { "optimizer": true }));
        try {
            await loopOn(resumed, batches.slice(4));
            await sameTraining(fitted, resumed, "a loop, fit(), a checkpoint, a loop");
        } finally {
            await resumed.dispose();
        }
    } finally {
        disposeBatches(batches);
        await Promise.all([fitted.dispose(), looped.dispose()]);
    }
});

test("a model imported with an optimizer and no losses keeps the optimizer's state from its build: a loop trains it with a loss of one's own, and its checkpoint keeps the state", async () => {
    // A model created to predict, without losses or an optimizer, saved and imported with one.
    const network = NETWORKS.dense("float32");
    const predicting = await gw.model.create({ "inputs": network.inputs, "outputs": network.outputs });
    const bytes = await exportBytes(predicting);
    await predicting.dispose();
    const model = await gw.model.import(bytes, { "optimizer": new optimizers.Adam({ "learningRate": 0.01 }) });
    const [x] = inputsFor("dense", 4, 8);
    try {
        const samples = new gw.data.Dataset(async () => ({ "x": new gw.data.Tensor([1, 2, 3, 4, 5, 6], [6]), "y": new gw.data.Tensor([1, 2, 3], [3]) }), { "batch": 1 });
        samples.add(0);
        await assert.rejects(model.fit(samples, { "epochs": 1 }), /no losses/);
        using loop = new gw.ops.Computation({
            "models": [model],
            "call": (ops, inputs) => {
                const outputs = ops.predict(model, [inputs], { "training": true });
                // A loss of one's own: the outputs' mean square, plus the model's own terms (none here: 0).
                const loss = ops.add(ops.reduceMean(ops.square(outputs[0])), ops.loss(model, outputs));
                ops.update(model, ops.gradients(loss, ops.weights(model)));
                return [loss];
            }
        });
        const losses = [];
        for (let step = 0; step < 4; step++) {
            const [loss] = await loop.run([x]);
            losses.push((await loss.data())[0]);
            loss.dispose();
        }
        assert.ok(losses[3] < losses[0], `the loss falls: ${losses.join(", ")}`);
        const state = await trainingState(model);
        assert.equal(state.step, 4);
        assert.ok(Object.keys(state.variables).some((name) => name.startsWith("optimizer/") && name.endsWith("/m")), "Adam's state is the model's");
        const resumed = await gw.model.import(await exportBytes(model, { "optimizer": true }));
        try {
            const again = await trainingState(resumed);
            assert.equal(again.step, 4);
            for (const [name, values] of Object.entries(state.variables)) {
                assertSameValues(again.variables[name], values, `the checkpoint's "${name}"`);
            }
        } finally {
            await resumed.dispose();
        }
    } finally {
        x.dispose();
        await model.dispose();
    }
});
