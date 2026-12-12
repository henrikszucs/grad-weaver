// Weights in the losses: of classes (classWeights, positiveWeight) and of samples (a loader's
// `weight`, with `sampleWeights`), and what the mean divides by (divideBy). Their values against a
// float64 calculation of them; training with a weight of 2 against the same sample twice; weights of
// 1 against none; weights that are all 0; compiled against the interpreter; files; and what is
// refused. Several resources are in tests/unit/model/weighted-resources.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertClose, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { weightedDataset, weightedModel, weightedSamples } from "../../helpers/weighted-models.js";

const { BinaryCrossEntropy, BinaryFocalCrossEntropy, Loss, MeanSquaredError, SoftmaxCrossEntropy, SoftmaxFocalCrossEntropy, SparseSoftmaxCrossEntropy, SparseSoftmaxFocalCrossEntropy } = gw.losses;
const device = await CPU.module.createDevice({ "resource": "test-device" });
const CLASSES = 3;
const CLASS_WEIGHTS = [1, 5, 0.25];

// A model whose output is its input, [positions, CLASSES], so that a loss is calculated on given scores.
const identity = (losses, options = {}) => {
    const input = new gw.layers.Input({ "shape": [2, CLASSES] });
    return { "inputs": [input], "outputs": losses.map(() => input), losses, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }), ...options };
};

// Samples of scores for two positions each: { x, numbers, y (one-hot), weight }.
function scoreSamples(count, seed = 5) {
    const random = new Random(seed, "loss weights");
    return Array.from({ "length": count }, (_, index) => {
        const numbers = [random.below(CLASSES), random.below(CLASSES)];
        return {
            "x": Array.from({ "length": 2 * CLASSES }, () => Math.fround(random.normal())),
            numbers,
            "y": numbers.flatMap((number) => Array.from({ "length": CLASSES }, (__, each) => (each === number ? 1 : 0))),
            "weight": [1, 0.5, 3, 0][index % 4]
        };
    });
}

// The losses of samples' scores, from evaluate() in batches of 4: the last one is smaller.
async function measured(losses, samples, { sparse = [], weights = false, batch = 4 } = {}) {
    const model = await gw.model.create(identity(losses, { "sampleWeights": weights }));
    const dataset = new gw.data.Dataset(async ({ x, y, numbers, weight }) => ({
        "x": new gw.data.Tensor(x, [2, CLASSES]),
        "y": losses.map((_, index) => (sparse[index] ? new gw.data.Tensor(numbers, [2], { "dtype": "int32" }) : new gw.data.Tensor(y, [2, CLASSES]))),
        ...(weights ? { weight } : {})
    }), { batch });
    dataset.add(...samples);
    const result = await model.evaluate(dataset);
    await model.dispose();
    return result.losses;
}

// In float64: each position's loss and class weight, [{ loss, own }] per sample.
const logSoftmax = (scores) => {
    const total = Math.log(scores.reduce((sum, score) => sum + Math.exp(score), 0));
    return scores.map((score) => score - total);
};
const positionsOf = (kind) => ({ x, numbers, y }) => {
    if (kind.startsWith("binary")) {
        return x.map((score, index) => {
            const right = 1 / (1 + Math.exp(y[index] === 1 ? -score : score));
            return { "loss": -Math.log(right) * (kind === "binaryFocal" ? (1 - right) ** 2 : 1), "own": y[index] === 1 ? 4 : 1 };
        });
    }
    return numbers.map((number, position) => {
        const log = logSoftmax(x.slice(position * CLASSES, (position + 1) * CLASSES))[number];
        return { "loss": kind === "focal" ? -0.25 * (1 - Math.exp(log)) ** 2 * log : -log, "own": CLASS_WEIGHTS[number] };
    });
};

// The loss of all samples: the weighted sum over the weights' sum, or over the number of positions.
function expected(kind, samples, divideBy, weights) {
    const positions = samples.flatMap((sample) => positionsOf(kind)(sample).map(({ loss, own }) => ({ loss, "weight": own * (weights ? sample.weight : 1) })));
    const sum = (valueOf) => positions.reduce((total, position) => total + valueOf(position), 0);
    return sum(({ loss, weight }) => loss * weight) / (divideBy === "samples" ? positions.length : sum(({ weight }) => weight));
}

test("weights of classes and samples: the weighted sum, over the sum of the weights or the number of samples", async () => {
    const samples = scoreSamples(10);
    for (const divideBy of ["weights", "samples"]) {
        const losses = () => [
            new SoftmaxCrossEntropy({ "classWeights": CLASS_WEIGHTS, divideBy }), new SparseSoftmaxCrossEntropy({ "classWeights": CLASS_WEIGHTS, divideBy }),
            new SoftmaxFocalCrossEntropy({ "classWeights": CLASS_WEIGHTS, divideBy }), new SparseSoftmaxFocalCrossEntropy({ "classWeights": CLASS_WEIGHTS, divideBy }),
            new BinaryCrossEntropy({ "positiveWeight": 4, divideBy }), new BinaryFocalCrossEntropy({ "positiveWeight": 4, divideBy })
        ];
        for (const weights of [false, true]) {
            const wanted = ["softmax", "softmax", "focal", "focal", "binary", "binaryFocal"].map((kind) => expected(kind, samples, divideBy, weights));
            assertClose(await measured(losses(), samples, { "sparse": [false, true, false, true], weights }), wanted, 1e-6);
            // The means are over the whole pass, however it is cut into batches.
            assertClose(await measured(losses(), samples, { "sparse": [false, true, false, true], weights, "batch": 10 }), wanted, 1e-6);
        }
    }
});

test("the weights default to dividing by their sum, and one loss may divide by the samples beside another", async () => {
    const samples = scoreSamples(8, 6);
    const [byWeights, bySamples, unweighted] = await measured([
        new SparseSoftmaxCrossEntropy({ "classWeights": CLASS_WEIGHTS }), new SparseSoftmaxCrossEntropy({ "classWeights": CLASS_WEIGHTS, "divideBy": "samples" }), new SparseSoftmaxCrossEntropy()
    ], samples, { "sparse": [true, true, true] });
    assertClose([byWeights, bySamples], ["weights", "samples"].map((divideBy) => expected("softmax", samples, divideBy, false)), 1e-6);
    assertClose([unweighted], [samples.flatMap(positionsOf("softmax")).reduce((sum, { loss }) => sum + loss, 0) / 16], 1e-6);
});

test("with classWeights, an ignored position and a number that names no class weigh 0", async () => {
    const samples = scoreSamples(6, 7).map((sample, index) => ({ ...sample, "numbers": index === 2 ? [-1, 7] : sample.numbers }));
    const counted = samples.flatMap((sample, index) => (index === 2 ? [] : positionsOf("softmax")(sample).filter((_, position) => sample.numbers[position] !== 0)));
    const ones = counted.reduce((sum, { loss }) => sum + loss, 0) / counted.length;
    const own = counted.reduce((sum, position) => sum + position.loss * position.own, 0) / counted.reduce((sum, position) => sum + position.own, 0);
    assertClose(await measured([new SparseSoftmaxCrossEntropy({ "classWeights": [1, 1, 1], "ignoreClass": 0 }), new SparseSoftmaxCrossEntropy({ "classWeights": CLASS_WEIGHTS, "ignoreClass": 0 })], samples, { "sparse": [true, true] }), [ones, own], 1e-6);
});

// Trains a small model (weighted-models.js), and gives what it logs and then predicts.
async function trained(samples, options, { batch = samples.length, epochs = 5 } = {}) {
    const model = await gw.model.create(weightedModel(options));
    const logs = await model.fit(weightedDataset(samples, { batch }), { epochs });
    const probe = new gw.data.Tensor(Array.from({ "length": 16 }, (_, index) => Math.sin(index)), [4, 4]);
    const outputs = await model.predict([probe]);
    const values = [...logs.flatMap((log) => log.losses.train), ...(await Promise.all(outputs.map((output) => output.data()))).flatMap((data) => [...data])];
    [probe, ...outputs].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return values;
}

test("a sample of weight 2 trains as the same sample twice, and one of weight 0 as none", async () => {
    const samples = weightedSamples(8).map((sample, index) => ({ ...sample, "weight": [2, 1, 0, 3][index % 4] }));
    const repeated = samples.flatMap((sample) => Array(sample.weight).fill({ ...sample, "weight": undefined }));
    assertClose(await trained(samples, { "sampleWeights": true }), await trained(repeated, {}), 1e-5);
});

test("weights of 1 train bit for bit as none, for either divisor", async () => {
    const samples = weightedSamples(10);
    const plain = await trained(samples.map(({ x, y }) => ({ x, y })), {}, { "batch": 4 });
    const ones = samples.map((sample) => ({ ...sample, "weight": 1 }));
    for (const divideBy of ["weights", "samples"]) {
        assert.deepEqual(await trained(ones, { "sampleWeights": true, "loss": { "classWeights": [1, 1, 1], divideBy }, divideBy }, { "batch": 4 }), plain, divideBy);
    }
    // A sample without a weight counts 1, in a batch with weights and in one without.
    assert.deepEqual(await trained(samples.map(({ x, y }, index) => ({ x, y, ...(index === 0 ? { "weight": 1 } : {}) })), { "sampleWeights": true }, { "batch": 4 }), plain);
});

test("a batch whose weights are all 0 has a loss of 0 and changes no weight", async () => {
    const samples = weightedSamples(4).map((sample) => ({ ...sample, "weight": 0 }));
    const values = await trained(samples, { "sampleWeights": true, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.5 }) }, { "epochs": 1 });
    assert.deepEqual(values.slice(0, 2), [0, 0]);
    const longer = await trained(samples, { "sampleWeights": true, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.5 }) }, { "epochs": 3 });
    assert.deepEqual(longer.slice(6), values.slice(2));
});

test("onBatchEnd is given each batch's loss over its own weights", async () => {
    const samples = weightedSamples(6).map((sample, index) => ({ ...sample, "weight": index + 1 }));
    const model = await gw.model.create(weightedModel({ "sampleWeights": true, "optimizer": new gw.optimizers.SGD({ "learningRate": 0 }) }));
    const perBatch = [];
    const [log] = await model.fit(weightedDataset(samples, { "batch": 3 }), { "epochs": 1, "callbacks": { "onBatchEnd": (_, { losses }) => perBatch.push(losses[1]) } });
    // Weights 1 + 2 + 3 and 4 + 5 + 6.
    assertClose([(6 * perBatch[0] + 15 * perBatch[1]) / 21], [log.losses.train[1]], 1e-6);
    await model.dispose();
});

test("a loss of one's own gives its weights with weightOf()", async () => {
    // Squared errors, where the targets above 0 count three times.
    class Lopsided extends Loss {
        weights(yTrue, ops) {
            return ops.select(ops.greater(yTrue, 0), ops.constant(3, [], "float32"), 1);
        }

        call(yTrue, yPred, ops) {
            const difference = ops.sub(yTrue, yPred);
            return ops.reduceMean(ops.mul(ops.mul(difference, difference), this.weights(yTrue, ops)), [1, 2]);
        }

        weightOf(yTrue, ops) {
            return ops.reduceMean(this.weights(yTrue, ops), [1, 2]);
        }
    }
    const samples = scoreSamples(5);
    const values = samples.flatMap(({ x, y }) => x.map((score, index) => ({ "error": (score - y[index]) ** 2, "weight": y[index] > 0 ? 3 : 1 })));
    const sum = values.reduce((total, { error, weight }) => total + error * weight, 0);
    assertClose(await measured([new Lopsided(), new Lopsided({ "divideBy": "samples" })], samples), [sum / values.reduce((total, { weight }) => total + weight, 0), sum / values.length], 1e-5);
    class Wrong extends MeanSquaredError {
        weightOf(yTrue) {
            return yTrue;
        }
    }
    await assert.rejects(gw.model.create(identity([new Wrong({ "name": "wrong" })])), /Loss "wrong": weightOf\(\) must return one value per sample/);
});

test("compiled steps with weights agree with the interpreter bit for bit, in narrow and wide floats too", () => {
    const samples = weightedSamples(6);
    for (const dtype of ["float32", "float16", "float64"]) {
        const built = buildModel(weightedModel({ dtype, "sampleWeights": true, "loss": { "classWeights": CLASS_WEIGHTS, "ignoreClass": 2 } }));
        const feeds = {
            [built.inputNames[0]]: [samples.flatMap(({ x }) => x), [6, 4], dtype],
            [built.targetNames[0]]: [samples.map(({ y }) => y[0]), [6], "int32"],
            [built.targetNames[1]]: [samples.flatMap(({ y }) => y[1]), [6, 2], built.graph.inputs.get(built.targetNames[1]).dtype],
            [built.sampleWeight]: [samples.map(({ weight }) => weight), [6], "float32"],
            "optimizer:learningRate": [[0.1], [], "float64"]
        };
        compareWithInterpreter(built.graph, built.train, feeds, { "backend": CPU.name, device });
        compareWithInterpreter(built.graph, built.evaluate, feeds, { "backend": CPU.name, device });
        built.release();
    }
    // Losses calculated in the output's dtype itself.
    const scores = scoreSamples(6);
    for (const dtype of ["float16", "float64", "fp8_e4m3"]) {
        const input = new gw.layers.Input({ "shape": [2, CLASSES], dtype });
        const losses = [new SoftmaxCrossEntropy({ "classWeights": CLASS_WEIGHTS }), new BinaryCrossEntropy({ "positiveWeight": 4, "divideBy": "samples" })];
        const built = buildModel({ ...identity(losses, { "sampleWeights": true }), "inputs": [input], "outputs": [input, input] });
        const targets = [scores.flatMap(({ y }) => y), [6, 2, CLASSES], dtype];
        compareWithInterpreter(built.graph, built.evaluate, {
            [built.inputNames[0]]: [scores.flatMap(({ x }) => x), [6, 2, CLASSES], dtype],
            [built.targetNames[0]]: targets, [built.targetNames[1]]: targets, [built.sampleWeight]: [scores.map(({ weight }) => weight), [6], "float32"]
        }, { "backend": CPU.name, device });
        built.release();
    }
});

test("a file keeps the weights: a checkpoint resumes bit for bit, and new losses keep the samples'", async () => {
    const dataset = () => weightedDataset(weightedSamples(10), { "batch": 4 });
    const options = { "sampleWeights": true, "loss": { "classWeights": CLASS_WEIGHTS } };
    const whole = await gw.model.create(weightedModel(options));
    const logs = await whole.fit(dataset(), { "epochs": 4 });
    const half = await gw.model.create(weightedModel(options));
    await half.fit(dataset(), { "epochs": 2 });
    const bytes = await exportBytes(half, { "optimizer": true });
    const resumed = await gw.model.import(bytes);
    assert.deepEqual(await resumed.fit(dataset(), { "epochs": 2 }), logs.slice(2));
    assert.deepEqual(await exportBytes(resumed, { "optimizer": true }), await exportBytes(whole, { "optimizer": true }));
    const measure = async (model) => (await model.evaluate(dataset())).losses;
    const before = await measure(half);

    // A precision plan builds the model again from its saved form, here with a master pass.
    const narrow = await gw.precision.apply(half, { "weights": { "hidden/kernel": "float16" }, "activations": { "scores": "float16" } });
    assertClose(await measure(narrow), before, 1e-2);
    assertClose((await narrow.evaluate(dataset(), { "weights": "master" })).losses, before, 1e-2);

    const replaced = await gw.model.import(bytes, { "losses": [new SparseSoftmaxCrossEntropy({ "classWeights": CLASS_WEIGHTS }), new MeanSquaredError({ "divideBy": "samples" })], "metrics": [] });
    const [first, second] = await measure(replaced);
    assert.equal(first, before[0]);
    const total = weightedSamples(10).reduce((sum, { weight }) => sum + weight, 0);
    assertClose([second], [before[1] * total / 10], 1e-6);
    await Promise.all([whole, half, resumed, narrow, replaced].map((model) => model.dispose()));
});

test("samples keep their weights in a dataset's cache, and nothing is left in memory", async () => {
    const before = gw.memory().tensors;
    const model = await gw.model.create(weightedModel({ "sampleWeights": true }));
    const cached = weightedDataset(weightedSamples(6), { "batch": 4, "cacheMemory": "1MB" });
    const first = await model.evaluate(cached);
    assert.deepEqual(await model.evaluate(cached), first);
    cached.dispose();
    await model.dispose();
    assert.equal(gw.memory().tensors, before);
});

test("weights that do not fit are refused", async () => {
    const before = gw.memory().tensors;
    for (const classWeights of [2, [], [0, 0], [1, -1], [1, NaN], [1, Infinity], ["1", 1], { "0": 1 }]) {
        assert.throws(() => new SparseSoftmaxCrossEntropy({ classWeights }), /"classWeights" must be an array with a number of 0 or more for each class, not all 0/);
    }
    for (const positiveWeight of [0, -1, NaN, "2"]) {
        assert.throws(() => new BinaryCrossEntropy({ positiveWeight }), /"positiveWeight" must be a positive number/);
    }
    assert.throws(() => new MeanSquaredError({ "divideBy": "sum" }), /"divideBy" must be "weights" or "samples"/);
    assert.throws(() => new MeanSquaredError({ "classWeights": [1, 2] }), /has no option "classWeights"/);
    for (const type of [SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy]) {
        await assert.rejects(gw.model.create(identity([new type({ "name": "few", "classWeights": [1, 2] })])), /Loss "few": "classWeights" has 2 weights, but the output has 3 classes/);
    }
    await assert.rejects(gw.model.create(weightedModel({ "sampleWeights": [1, 2] })), /"sampleWeights" must be true or false/);

    const unweighted = await gw.model.create(weightedModel({}));
    await assert.rejects(unweighted.fit(weightedDataset(weightedSamples(4), { "batch": 2 }), { "epochs": 1 }), /samples have a "weight", but the model takes none: create it with "sampleWeights": true/);
    await unweighted.dispose();
    const model = await gw.model.create(weightedModel({ "sampleWeights": true }));
    for (const weight of [-1, NaN, Infinity, "1", [1]]) {
        await assert.rejects(model.evaluate(weightedDataset([{ ...weightedSamples(1)[0], weight }], {})), /a number of 0 or more as a sample's "weight"/);
    }
    await model.dispose();
    assert.equal(gw.memory().tensors, before);
});
