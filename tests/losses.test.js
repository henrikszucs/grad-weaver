// The built-in losses and metrics for classes and for errors: their values on known
// predictions, their names and errors, and a classifier that trains with them and is saved and
// loaded without their classes.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import { Random } from "../src/core/random.js";
import { assertClose } from "./helpers.js";

/**
 * A model whose output is its input, so that its losses and metrics see exactly the predictions
 * a sample gives them: x is the prediction, y the target. Resolves to what evaluate() reports.
 */
async function measure({ losses = [new gw.losses.MeanSquaredError()], metrics = [], samples, shape }) {
    const input = new gw.layers.Input({ shape });
    const model = await gw.model.create({ "inputs": [input], "outputs": [input], losses, metrics, "optimizer": new gw.optimizers.Adam() });
    try {
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, shape), "y": new gw.data.Tensor(y, shape) }), { "batch": 2 });
        dataset.add(...samples);
        return await model.evaluate(dataset);
    } finally {
        await model.dispose();
    }
}

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
// -log(softmax(scores)) of each class, calculated in double precision.
const softmaxCrossEntropy = (scores, targets) => {
    const largest = Math.max(...scores);
    const logSum = largest + Math.log(scores.reduce((sum, score) => sum + Math.exp(score - largest), 0));
    return targets.reduce((sum, target, index) => sum + target * (logSum - scores[index]), 0);
};
// log(1 + e^s) without overflow; binary cross-entropy is that minus s times the target.
const softplus = (score) => Math.max(score, 0) + Math.log1p(Math.exp(-Math.abs(score)));

test("softmax cross-entropy: one-hot and probability targets, and scores of any size", async () => {
    const samples = [
        { "x": [1, 5, 2], "y": [0, 1, 0] },
        { "x": [3, 1, 2], "y": [0, 0, 1] },
        { "x": [2, 2, 1], "y": [0.5, 0.5, 0] },
        // A confident mistake: a large loss, but a finite one.
        { "x": [1000, 0, -1000], "y": [0, 0, 1] }
    ];
    const { losses } = await measure({ "losses": [new gw.losses.SoftmaxCrossEntropy()], samples, "shape": [3] });
    assertClose(losses, [mean(samples.map(({ x, y }) => softmaxCrossEntropy(x, y)))]);
    assertClose([softmaxCrossEntropy([1000, 0, -1000], [0, 0, 1])], [2000]);
});

test("softmax cross-entropy with a class per position: the mean over the positions", async () => {
    const samples = [
        { "x": [1, 5, 2, 0, 0, 3], "y": [0, 1, 0, 1, 0, 0] },
        { "x": [3, 1, 2, -1, 4, 0], "y": [0, 0, 1, 0, 1, 0] }
    ];
    const { losses } = await measure({ "losses": [new gw.losses.SoftmaxCrossEntropy()], samples, "shape": [2, 3] });
    const perSample = samples.map(({ x, y }) => (softmaxCrossEntropy(x.slice(0, 3), y.slice(0, 3)) + softmaxCrossEntropy(x.slice(3), y.slice(3))) / 2);
    assertClose(losses, [mean(perSample)]);
});

test("binary cross-entropy: the mean over a sample's values, also for extreme scores", async () => {
    const samples = [
        { "x": [2, -1], "y": [1, 0] },
        { "x": [-3, 0.5], "y": [1, 1] },
        { "x": [1000, -1000], "y": [0, 0] },
        // Probabilities as targets.
        { "x": [0, 0], "y": [0.5, 0.5] }
    ];
    const { losses } = await measure({ "losses": [new gw.losses.BinaryCrossEntropy()], samples, "shape": [2] });
    const perSample = samples.map(({ x, y }) => mean(x.map((score, index) => softplus(score) - score * y[index])));
    assertClose(losses, [mean(perSample)]);
});

test("categorical accuracy: the highest score must be the true class's, and a tie counts as right", async () => {
    const samples = [
        { "x": [1, 5, 2], "y": [0, 1, 0] },          // right
        { "x": [3, 1, 2], "y": [0, 0, 1] },          // wrong
        { "x": [2, 2, 1], "y": [1, 0, 0] },          // a tie with the true class: right
        { "x": [0, 0, 9], "y": [0, 0, 1] },          // right
        { "x": [1, 2, 3], "y": [0.1, 0.7, 0.2] }     // the true class is the largest target: wrong
    ];
    const { metrics } = await measure({ "metrics": [new gw.metrics.CategoricalAccuracy()], samples, "shape": [3] });
    assertClose(metrics, [3 / 5], 1e-12);
});

test("binary accuracy: a score above the threshold means yes, and every value counts", async () => {
    const scores = [
        { "x": [2, -1], "y": [1, 0] },               // right, right
        { "x": [-3, 0.5], "y": [1, 1] },             // wrong, right
        { "x": [0, 0.2], "y": [0, 1] }               // 0 is not above 0: right, right
    ];
    const { metrics } = await measure({ "metrics": [new gw.metrics.BinaryAccuracy()], "samples": scores, "shape": [2] });
    assertClose(metrics, [5 / 6], 1e-12);
    const probabilities = [{ "x": [0.9, 0.4], "y": [1, 0] }, { "x": [0.2, 0.7], "y": [1, 1] }];
    const withThreshold = await measure({ "metrics": [new gw.metrics.BinaryAccuracy({ "threshold": 0.5 })], "samples": probabilities, "shape": [2] });
    assertClose(withThreshold.metrics, [3 / 4], 1e-12);
});

test("mean absolute error over every value of the epoch", async () => {
    const samples = [{ "x": [1, 2], "y": [0, 4] }, { "x": [5, 5], "y": [5, 0] }, { "x": [-1, 0], "y": [1, 0] }];
    const { metrics } = await measure({ "metrics": [new gw.metrics.MeanAbsoluteError()], samples, "shape": [2] });
    assertClose(metrics, [(1 + 2 + 0 + 5 + 2 + 0) / 6], 1e-12);
});

test("the built-ins name themselves, and refuse what they cannot measure", async () => {
    assert.match(new gw.losses.SoftmaxCrossEntropy().name, /^softmaxCrossEntropy_\d+$/);
    assert.match(new gw.losses.BinaryCrossEntropy().name, /^binaryCrossEntropy_\d+$/);
    assert.match(new gw.metrics.CategoricalAccuracy().name, /^categoricalAccuracy_\d+$/);
    assert.match(new gw.metrics.BinaryAccuracy().name, /^binaryAccuracy_\d+$/);
    assert.match(new gw.metrics.MeanAbsoluteError().name, /^meanAbsoluteError_\d+$/);
    assert.equal(new gw.metrics.BinaryAccuracy({ "threshold": 0.5 }).threshold, 0.5);
    assert.throws(() => new gw.metrics.BinaryAccuracy({ "threshold": "half" }), /"threshold" must be a number/);

    // An output with only the batch axis has no classes to pick from.
    for (const [losses, metrics] of [[[new gw.losses.SoftmaxCrossEntropy()], []], [[new gw.losses.MeanSquaredError()], [new gw.metrics.CategoricalAccuracy()]]]) {
        const input = new gw.layers.Input({ "shape": [] });
        await assert.rejects(
            gw.model.create({ "inputs": [input], "outputs": [input], losses, metrics, "optimizer": new gw.optimizers.Adam() }),
            /needs an output with an axis of classes/
        );
    }
});

test("a classifier trains with the built-ins, and loads without their classes", async () => {
    const random = new Random(3, "classes");
    // The class is the largest of the four inputs.
    const samples = Array.from({ "length": 200 }, () => {
        const x = Array.from({ "length": 4 }, () => random.uniform());
        return { x, "y": x.map((value) => (value === Math.max(...x) ? 1 : 0)) };
    });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [4]), "y": new gw.data.Tensor(y, [4]) }), { "batch": 20, "shuffle": true });
    dataset.add(...samples);
    const input = new gw.layers.Input({ "shape": [4] });
    const hidden = new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(input);
    const scores = new gw.layers.Dense({ "units": 4 }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.CategoricalAccuracy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const history = await model.fit(dataset, { "epochs": 30 });
    assert.ok(history.at(-1).losses.train[0] < history[0].losses.train[0] / 2, "the loss falls");
    const before = await model.evaluate(dataset);
    assert.ok(before.metrics[0] > 0.9, `accuracy ${before.metrics[0]}`);

    const chunks = [];
    await model.export((chunk) => {
        chunks.push(chunk);
    });
    await model.dispose();
    const loaded = await gw.model.load((async function* source() {
        yield* chunks;
    })());
    assert.deepEqual(await loaded.evaluate(dataset), before);
    await loaded.dispose();
});
