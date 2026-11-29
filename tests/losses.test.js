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

// --- Class numbers as targets -----------------------------------------------------------------

/**
 * As measure(), with class numbers as targets: x is the scores of a sample ([...positions,
 * classes]), y its class numbers ([...positions]) as int32.
 */
async function measureNumbers({ losses, metrics = [], samples, shape }) {
    const input = new gw.layers.Input({ shape });
    const model = await gw.model.create({ "inputs": [input], "outputs": [input], losses, metrics, "optimizer": new gw.optimizers.Adam() });
    try {
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({
            "x": new gw.data.Tensor(x, shape),
            "y": new gw.data.Tensor(y, shape.slice(0, -1), { "dtype": "int32" })
        }), { "batch": 2 });
        dataset.add(...samples);
        return await model.evaluate(dataset);
    } finally {
        await model.dispose();
    }
}

// The class numbers of one-hot rows of `classes` values.
const numbersOf = (oneHot, classes) => Array.from({ "length": oneHot.length / classes }, (_, row) => oneHot.slice(row * classes, (row + 1) * classes).indexOf(1));

test("sparse softmax cross-entropy and accuracy: those of one-hot targets, bit for bit", async () => {
    const random = new Random(5, "sparse");
    for (const shape of [[4], [3, 4]]) {
        const positions = shape.length === 1 ? 1 : shape[0];
        const oneHot = Array.from({ "length": 10 }, () => {
            const row = () => {
                const values = [0, 0, 0, 0];
                values[random.below(4)] = 1;
                return values;
            };
            const x = Array.from({ "length": positions * 4 }, () => random.normal() * 3);
            // A tie for the highest score now and then, which counts as right.
            if (random.below(3) === 0) {
                x[1] = x[0];
            }
            return { x, "y": Array.from({ "length": positions }, row).flat() };
        });
        const numbers = oneHot.map(({ x, y }) => ({ x, "y": numbersOf(y, 4) }));
        const dense = await measure({ "losses": [new gw.losses.SoftmaxCrossEntropy()], "metrics": [new gw.metrics.CategoricalAccuracy()], "samples": oneHot, shape });
        const sparse = await measureNumbers({ "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "metrics": [new gw.metrics.SparseCategoricalAccuracy()], "samples": numbers, shape });
        assert.deepEqual(sparse, dense);
    }
});

test("sparse softmax cross-entropy and accuracy: an ignored class, and class numbers that name no class", async () => {
    // Three positions of four classes per sample; class 9 is padding, -1 and 4 name no class.
    const samples = [
        { "x": [1, 5, 2, 0, 3, 1, 2, 0, 0, 0, 1, 2], "y": [1, 2, 9] },
        { "x": [2, 0, 1, 3, 1, 1, 1, 4, 5, 1, 1, 1], "y": [9, 4, -1] }
    ];
    const ignoring = { "ignoreClass": 9 };
    const result = await measureNumbers({
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy(ignoring)],
        "metrics": [new gw.metrics.SparseCategoricalAccuracy(ignoring), new gw.metrics.SparseCategoricalAccuracy()],
        samples,
        "shape": [3, 4]
    });
    const loss = (scores, target) => softmaxCrossEntropy(scores, [0, 1, 2, 3].map((index) => (index === target ? 1 : 0)));
    // Ignored positions and those that name no class count as 0, in the mean over all three.
    const first = (loss([1, 5, 2, 0], 1) + loss([3, 1, 2, 0], 2)) / 3;
    assertClose(result.losses, [(first + 0) / 2]);
    // Counted: right, wrong, (padding), (padding), never right, never right.
    assertClose(result.metrics, [1 / 4, 1 / 6], 1e-12);
});

test("class numbers as targets: errors when a metric or the data does not fit the loss", async () => {
    assert.match(new gw.losses.SparseSoftmaxCrossEntropy().name, /^sparseSoftmaxCrossEntropy_\d+$/);
    assert.match(new gw.metrics.SparseCategoricalAccuracy().name, /^sparseCategoricalAccuracy_\d+$/);
    for (const ignoreClass of [1.5, "0", 2 ** 31, NaN]) {
        assert.throws(() => new gw.losses.SparseSoftmaxCrossEntropy({ ignoreClass }), /"ignoreClass" must be a whole number that int32 holds, or null/);
        assert.throws(() => new gw.metrics.SparseCategoricalAccuracy({ ignoreClass }), /"ignoreClass" must be a whole number/);
    }
    const create = (shape, losses, metrics = []) => {
        const input = new gw.layers.Input({ shape });
        return gw.model.create({ "inputs": [input], "outputs": [input], losses, metrics, "optimizer": new gw.optimizers.Adam() });
    };
    await assert.rejects(create([], [new gw.losses.SparseSoftmaxCrossEntropy()]), /needs an output with an axis of classes/);
    await assert.rejects(create([3], [new gw.losses.SparseSoftmaxCrossEntropy({ "name": "sparse" })], [new gw.metrics.CategoricalAccuracy({ "name": "dense" })]),
        /Metric "dense" takes targets of \[batch, 3\] of float32 for output 0, but loss "sparse" takes \[batch\] of int32\. .*SparseCategoricalAccuracy/);
    await assert.rejects(create([3], [new gw.losses.SoftmaxCrossEntropy()], [new gw.metrics.SparseCategoricalAccuracy({ "name": "numbers" })]),
        /Metric "numbers" takes targets of \[batch\] of int32/);
    class Broken extends gw.losses.Loss {
        targetOf() {
            return { "shape": [5], "dtype": "int32" };
        }
    }
    await assert.rejects(create([3], [new Broken({ "name": "broken" })]), /Loss "broken": targetOf\(\) must give \{ shape, dtype \}, the shape with the batch dimension first/);

    // Data with one-hot targets for a model that takes class numbers.
    const model = await create([3], [new gw.losses.SparseSoftmaxCrossEntropy()]);
    const dataset = new gw.data.Dataset(async () => ({ "x": new gw.data.Tensor([1, 2, 3], [3]), "y": new gw.data.Tensor([0, 0, 1], [3]) }), { "batch": 1 });
    dataset.add(0);
    await assert.rejects(model.evaluate(dataset), /The target for model output 0 \("y"\) expects (shape|dtype)/);
    await model.dispose();
});

test("a classifier trains on class numbers, saves and loads with them, and changes its targets only with its losses and metrics", async () => {
    const random = new Random(4, "class numbers");
    // The class is the place of the largest of the four inputs.
    const samples = Array.from({ "length": 200 }, () => {
        const x = Array.from({ "length": 4 }, () => random.uniform());
        return { x, "y": x.indexOf(Math.max(...x)) };
    });
    const numbers = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [4]), "y": new gw.data.Tensor([y], [], { "dtype": "int32" }) }), { "batch": 20, "shuffle": true });
    numbers.add(...samples);
    const input = new gw.layers.Input({ "shape": [4] });
    const scores = new gw.layers.Dense({ "units": 4 }).connect(new gw.layers.Dense({ "units": 32, "activation": "relu" }).connect(input));
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.SparseCategoricalAccuracy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    await model.fit(numbers, { "epochs": 30 });
    const before = await model.evaluate(numbers);
    assert.ok(before.metrics[0] > 0.9, `accuracy ${before.metrics[0]}`);
    const chunks = [];
    await model.export((chunk) => {
        chunks.push(chunk);
    });
    await model.dispose();
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }

    const loaded = await gw.model.load(bytes);
    assert.deepEqual(await loaded.evaluate(numbers), before);
    await loaded.dispose();
    // A loss that takes other targets needs metrics that take them too, and the other way around.
    await assert.rejects(gw.model.load(bytes, { "losses": [new gw.losses.SoftmaxCrossEntropy({ "name": "dense" })] }),
        /Loss "dense" takes targets of \[batch, 4\] of float32 for output 0, but the loaded model's metrics take \[batch\] of int32\. Give "metrics" too/);
    await assert.rejects(gw.model.load(bytes, { "metrics": [new gw.metrics.CategoricalAccuracy({ "name": "dense" })] }),
        /Metric "dense" takes targets of \[batch, 4\] of float32 for output 0, but the loaded model's losses take \[batch\] of int32\. Give "losses" too/);
    // With both, the targets become one-hot, and the trained weights are kept.
    const oneHot = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [4]), "y": new gw.data.Tensor([0, 1, 2, 3].map((index) => (index === y ? 1 : 0)), [4]) }), { "batch": 20 });
    oneHot.add(...samples);
    const switched = await gw.model.load(bytes, { "losses": [new gw.losses.SoftmaxCrossEntropy()], "metrics": [new gw.metrics.CategoricalAccuracy()] });
    const after = await switched.evaluate(oneHot);
    assertClose(after.losses, before.losses, 1e-6);
    assert.equal(after.metrics[0], before.metrics[0]);
    await switched.dispose();
});
