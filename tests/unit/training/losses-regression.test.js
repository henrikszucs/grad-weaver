// The regression losses: each one's value per sample against a loop in doubles written here from
// Keras's formula, in float64 and float32, in the interpreter and compiled (which agree bit for
// bit); outputs and targets of integers and bools; values of ±1e4; their options and names; and
// a model that trains with each and is saved and loaded without its class.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { assertClose, compareWithInterpreter, CPU, newGraph } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const { MeanSquaredError, MeanAbsoluteError, Huber, LogCosh, MeanSquaredLogarithmicError, MeanAbsolutePercentageError, CosineSimilarity, Poisson } = gw.losses;

const device = await CPU.module.createDevice({ "resource": "losses-regression" });

/**
 * The loss of each sample of outputs `yPred` and targets `yTrue` (arrays of samples, each the
 * values of one of `shape`), in the interpreter and compiled, which must agree bit for bit.
 */
function lossesOf(loss, yTrue, yPred, shape, { dtype = "float64", targetDType = dtype } = {}) {
    const { graph, ops } = newGraph();
    const full = [yPred.length, ...shape];
    const values = loss.call(ops.input("yTrue", full, targetDType), ops.input("yPred", full, dtype), ops);
    assert.deepEqual(values.shape, [yPred.length]);
    const [result] = compareWithInterpreter(graph, { "fetches": [values] }, {
        "yPred": [yPred.flat(), full, dtype],
        "yTrue": [yTrue.flat(), full, targetDType]
    }, { "backend": CPU.name, device });
    return result;
}

// The mean over each sample's values of term(target, output), in doubles.
const meanOf = (yTrue, yPred, term) => yPred.map((sample, index) => sample.reduce((sum, value, position) => sum + term(yTrue[index][position], value), 0) / sample.length);
const rounded = (samples) => samples.map((sample) => sample.map(Math.fround));

// Targets and outputs of 3 values: near each other and far, zeros, signs, and ±1e4.
const TARGETS = [[0.5, -1, 2], [3, 0, -0.25], [1e4, -1e4, 0.1], [0, 0, 0]];
const OUTPUTS = [[0.4, -0.2, 2.5], [-3, 0.5, -0.25], [-1e4, 1e4, 5], [1e-3, -2, 7]];

// Each loss of a difference, an output beside a target, with its term per value.
const ELEMENTWISE = [
    [() => new MeanSquaredError(), (y, p) => (p - y) ** 2],
    [() => new MeanAbsoluteError(), (y, p) => Math.abs(p - y)],
    [() => new Huber(), (y, p) => (Math.abs(p - y) <= 1 ? 0.5 * (p - y) ** 2 : Math.abs(p - y) - 0.5)],
    [() => new Huber({ "delta": 0.25 }), (y, p) => (Math.abs(p - y) <= 0.25 ? 0.5 * (p - y) ** 2 : 0.25 * Math.abs(p - y) - 0.5 * 0.25 * 0.25)],
    [() => new LogCosh(), (y, p) => Math.log(Math.cosh(p - y))],
    [() => new MeanSquaredLogarithmicError(), (y, p) => (Math.log1p(Math.max(p, 1e-7)) - Math.log1p(Math.max(y, 1e-7))) ** 2],
    [() => new MeanAbsolutePercentageError(), (y, p) => 100 * Math.abs((y - p) / Math.max(Math.abs(y), 1e-7))]
];

// log cosh x in doubles, where cosh overflows (|x| above 710): |x| - log 2 + log1p(e^(-2|x|)).
const logCosh = (x) => Math.abs(x) - Math.LN2 + Math.log1p(Math.exp(-2 * Math.abs(x)));

test("the losses of differences: each value per sample against the formula, in float64 and float32", () => {
    for (const [make, term] of ELEMENTWISE) {
        const loss = make();
        const safe = loss instanceof LogCosh ? (y, p) => logCosh(p - y) : term;
        assertClose(lossesOf(loss, TARGETS, OUTPUTS, [3]), meanOf(TARGETS, OUTPUTS, safe), 1e-12);
        assertClose(lossesOf(loss, TARGETS, OUTPUTS, [3], { "dtype": "float32" }), meanOf(rounded(TARGETS), rounded(OUTPUTS), safe), 1e-6);
    }
    // Several values per position: the mean over the sample's positions.
    const twoByTwo = (samples) => samples.map((sample) => [sample[0], sample[1], sample[2], -sample[0]]);
    assertClose(lossesOf(new Huber(), twoByTwo(TARGETS), twoByTwo(OUTPUTS), [2, 2]), meanOf(twoByTwo(TARGETS), twoByTwo(OUTPUTS), ELEMENTWISE[2][1]), 1e-12);
});

test("log-cosh, Huber and the others give finite losses for differences of 2e4, and log-cosh is about |x| - log 2 there", () => {
    const far = [[1e4, -1e4], [-1e4, 1e4]];
    const near = [[-1e4, 1e4], [1e4, -1e4]];
    for (const [make] of ELEMENTWISE) {
        const values = lossesOf(make(), far, near, [2], { "dtype": "float32" });
        assert.ok(values.every(Number.isFinite), `${make().constructor.className}: ${values}`);
    }
    assertClose(lossesOf(new LogCosh(), far, near, [2]), [2e4 - Math.LN2, 2e4 - Math.LN2], 1e-12);
});

test("Poisson takes log rates: exp(s) - y s, finite for very negative ones", () => {
    const counts = [[0, 1, 4], [2, 0, 7], [1, 1, 1]];
    const logRates = [[-2, 0.5, 1.2], [0.1, -1e4, 2], [0, 3, -0.5]];
    const expected = meanOf(counts, logRates, (y, s) => Math.exp(s) - y * s);
    assertClose(lossesOf(new Poisson(), counts, logRates, [3]), expected, 1e-12);
    assertClose(lossesOf(new Poisson(), counts, logRates, [3], { "dtype": "float32" }), meanOf(counts, rounded(logRates), (y, s) => Math.exp(s) - y * s), 1e-6);
});

test("cosine similarity: minus the cosine along an axis, 0 for a zero vector, norms of at least 1e-7", () => {
    // The cosine of each pair of vectors, each norm at least 1e-7, as Keras's normalize() makes it.
    const cosine = (a, b) => {
        const norm = (v) => Math.max(Math.hypot(...v), 1e-7);
        return a.reduce((sum, value, index) => sum + (value / norm(a)) * (b[index] / norm(b)), 0);
    };
    const targets = [[1, 2, 3], [0, 1, 0], [0, 0, 0], [1e-9, 0, 0], [2, -1, 0.5]];
    const outputs = [[2, 4, 6], [0, -3, 0], [1, 2, 3], [2e-9, 0, 0], [-1, 3, 2]];
    const expected = targets.map((target, index) => -cosine(target, outputs[index]));
    assertClose(expected.slice(0, 4), [-1, 1, 0, -0.0002], 1e-6);
    assertClose(lossesOf(new CosineSimilarity(), targets, outputs, [3]), expected, 1e-12);
    assertClose(lossesOf(new CosineSimilarity(), targets, outputs, [3], { "dtype": "float32" }), expected, 1e-6);
    // [batch, 2, 3]: along the last axis, the mean of the two positions; along axis 1, the mean of
    // the three columns of 2 values.
    const pairs = [[...targets[0], ...targets[4]], [...targets[1], ...targets[3]]];
    const others = [[...outputs[0], ...outputs[4]], [...outputs[1], ...outputs[3]]];
    const rows = (sample) => [sample.slice(0, 3), sample.slice(3)];
    const columns = (sample) => [0, 1, 2].map((column) => [sample[column], sample[column + 3]]);
    const along = (split) => pairs.map((sample, index) => {
        const a = split(sample);
        const b = split(others[index]);
        return a.reduce((sum, vector, position) => sum - cosine(vector, b[position]), 0) / a.length;
    });
    assertClose(lossesOf(new CosineSimilarity(), pairs, others, [2, 3]), along(rows), 1e-12);
    assertClose(lossesOf(new CosineSimilarity({ "axis": 2 }), pairs, others, [2, 3]), along(rows), 1e-12);
    assertClose(lossesOf(new CosineSimilarity({ "axis": 1 }), pairs, others, [2, 3]), along(columns), 1e-12);
});

test("outputs and targets of integers and bools are calculated in float32", () => {
    const targets = [[1, 0, 3], [-2, 5, 0]];
    const outputs = [[0, 0, 7], [-2, 1, 1]];
    for (const [make, term] of ELEMENTWISE) {
        const values = lossesOf(make(), targets, outputs, [3], { "dtype": "int32" });
        assertClose(values, meanOf(targets, outputs, term), 1e-6);
    }
    const yes = [[1, 0, 1], [0, 0, 1]];
    assertClose(lossesOf(new MeanAbsoluteError(), yes, [[0.5, 0.5, 1], [1, 0, 0]], [3], { "targetDType": "bool", "dtype": "float32" }), [1 / 3, 2 / 3], 1e-7);
    assertClose(lossesOf(new CosineSimilarity(), yes, [[1, 0, 1], [1, 1, 0]], [3], { "dtype": "bool" }), [-1, 0], 1e-6);
});

test("the regression losses check their options and name themselves", () => {
    for (const delta of [0, -1, "1", Infinity, NaN]) {
        assert.throws(() => new Huber({ delta, "name": "h" }), /Loss "h": "delta" must be a positive number/);
    }
    for (const axis of [0, 1.5, "1"]) {
        assert.throws(() => new CosineSimilarity({ axis, "name": "c" }), /Loss "c": "axis" must be an integer other than 0, the batch dimension/);
    }
    assert.throws(() => lossesOf(new CosineSimilarity({ "axis": 2, "name": "c" }), [[1]], [[1]], [1]), /Loss "c": "axis" is 2, which an output of shape \[1, 1\] does not have/);
    assert.throws(() => lossesOf(new CosineSimilarity({ "axis": -2, "name": "c" }), [[1]], [[1]], [1]), /"axis" is -2/);
    assert.throws(() => new Poisson({ "logInput": true }), /gw\.losses\.Poisson has no option "logInput"/);
    assert.match(new LogCosh().name, /^logCosh_\d+$/);
    assert.match(new MeanSquaredLogarithmicError().name, /^meanSquaredLogarithmicError_\d+$/);
    // The loss and the metric of mean absolute error are different classes, and never share a name.
    const loss = new MeanAbsoluteError();
    const metric = new gw.metrics.MeanAbsoluteError();
    assert.notEqual(gw.losses.MeanAbsoluteError, gw.metrics.MeanAbsoluteError);
    assert.notEqual(loss.name, metric.name);
});

test("a model trains with each regression loss, and is saved and loaded with it", async () => {
    const random = new Random(9, "regression losses");
    // Positive targets, away from 0, that a small network can learn: every loss can take them.
    const samples = Array.from({ "length": 64 }, () => {
        const x = Array.from({ "length": 4 }, () => random.uniform());
        return { x, "y": [x[0] + x[1] + 0.5, 2 * x[2] + 0.5, 3 * x[3] + 1] };
    });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [4]), "y": new gw.data.Tensor(y, [3]) }), { "batch": 16 });
    dataset.add(...samples);
    for (const make of [
        () => new MeanAbsoluteError(), () => new Huber({ "delta": 0.5 }), () => new LogCosh(), () => new MeanSquaredLogarithmicError(),
        () => new MeanAbsolutePercentageError(), () => new CosineSimilarity(), () => new Poisson()
    ]) {
        const input = new gw.layers.Input({ "shape": [4] });
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "tanh", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const output = new gw.layers.Dense({ "units": 3, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [make()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }) });
        const before = await model.evaluate(dataset);
        await model.fit(dataset, { "epochs": 15 });
        const after = await model.evaluate(dataset);
        const name = make().constructor.className;
        assert.ok(after.losses[0] < before.losses[0] - 0.1 * Math.abs(before.losses[0]), `${name}: ${before.losses[0]} -> ${after.losses[0]}`);
        const bytes = await exportBytes(model);
        await model.dispose();
        const loaded = await gw.model.import(bytes);
        assert.deepEqual(await loaded.evaluate(dataset), after, name);
        await loaded.dispose();
    }
});
