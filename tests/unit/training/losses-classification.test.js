// The classification and segmentation losses: label smoothing of the cross-entropies, the KL
// divergence, the focal cross-entropies, the hinges, Dice and Tversky. Each one's value per sample
// against a loop in doubles written here from Keras's formula, in float64 and float32, in the
// interpreter and compiled (which agree bit for bit); where one is another, bit for bit; scores of
// ±1e4; the focal losses' gradient at a sure answer; outputs and targets of integers and bools;
// their options and names; and a model that trains with each and is saved and loaded.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { hashGraph } from "../../../src/core/graph/serialize.js";
import { Random } from "../../../src/core/random.js";
import { assertClose, assertSameValues, compareWithInterpreter, CPU, evaluate, newGraph } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const {
    SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy, BinaryCrossEntropy, KLDivergence, BinaryFocalCrossEntropy, SoftmaxFocalCrossEntropy,
    SparseSoftmaxFocalCrossEntropy, Hinge, SquaredHinge, CategoricalHinge, Dice, Tversky
} = gw.losses;

const device = await CPU.module.createDevice({ "resource": "losses-classification" });

/**
 * The loss of each sample of outputs `yPred` and targets `yTrue` (arrays of samples, each the
 * values of a sample: of `shape`, and the targets of `targetShape`), in the interpreter and
 * compiled, which must agree bit for bit.
 */
function lossesOf(loss, yTrue, yPred, shape, { dtype = "float64", targetDType = dtype, targetShape = shape } = {}) {
    const { graph, ops } = newGraph();
    const full = [yPred.length, ...shape];
    const targets = [yPred.length, ...targetShape];
    const values = loss.call(ops.input("yTrue", targets, targetDType), ops.input("yPred", full, dtype), ops);
    assert.deepEqual(values.shape, [yPred.length]);
    const [result] = compareWithInterpreter(graph, { "fetches": [values] }, {
        "yPred": [yPred.flat(), full, dtype],
        "yTrue": [yTrue.flat(), targets, targetDType]
    }, { "backend": CPU.name, device });
    return result;
}

// lossesOf() with class numbers as targets: one per row of scores of `shape`, as int32.
const numbered = (loss, numbers, scores, shape, options = {}) => lossesOf(loss, numbers, scores, shape, { ...options, "targetDType": "int32", "targetShape": shape.slice(0, -1) });

const sum = (values) => values.reduce((a, b) => a + b, 0);
const mean = (values) => sum(values) / values.length;
const rounded = (samples) => samples.map((sample) => sample.map(Math.fround));
const rowsOf = (sample, size) => Array.from({ "length": sample.length / size }, (_, row) => sample.slice(row * size, (row + 1) * size));
// Each sample's loss, the mean over its rows of 3 scores of rowLoss(the row's targets, its scores);
// targets of `size` values a row (1 for class numbers).
const overRows = (targets, scores, rowLoss, size = 3) => scores.map((sample, index) => {
    const wanted = rowsOf(targets[index], size);
    return mean(rowsOf(sample, 3).map((row, position) => rowLoss(wanted[position], row)));
});

// In doubles: log-softmax of a row of scores, the sigmoid, log(1 + e^s) without overflow (the
// binary cross-entropy of a score is that minus s times the target), and Keras's smoothing.
const logSoftmax = (scores) => {
    const largest = Math.max(...scores);
    const logSum = largest + Math.log(sum(scores.map((score) => Math.exp(score - largest))));
    return scores.map((score) => score - logSum);
};
const sigmoid = (s) => (s >= 0 ? 1 / (1 + Math.exp(-s)) : Math.exp(s) / (1 + Math.exp(s)));
const softplus = (s) => Math.max(s, 0) + Math.log1p(Math.exp(-Math.abs(s)));
const smooth = (y, alpha, classes) => y * (1 - alpha) + alpha / classes;

// Samples of two rows of three classes: scores, one-hot targets, the same as class numbers, and
// probabilities with zeros among them.
const SCORES = [[1, 5, 2, 0.5, -1, 3], [3, 1, 2, -2, 0, 0.25], [2, 2, 1, 4, -3, 0], [0, 0, 0, 1.5, 1, -0.5]];
const ONE_HOT = [[0, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 0], [1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 1]];
const NUMBERS = ONE_HOT.map((sample) => rowsOf(sample, 3).map((row) => row.indexOf(1)));
const PROBABILITIES = [[0.2, 0.3, 0.5, 1, 0, 0], [0, 0.5, 0.5, 0.1, 0.8, 0.1], [1, 0, 0, 0.25, 0.25, 0.5], [0.6, 0.4, 0, 0, 0, 1]];
// Yes-or-no: three answers per sample.
const YES_NO = [[1, 0, 1], [0, 0, 1], [1, 1, 0], [0.5, 1, 0]];
const BINARY_SCORES = [[2, -1, 0.5], [-3, 0.2, 4], [0, 1, -2], [1.5, -0.5, 3]];

// The losses' graphs, for comparing them: of scores [2, 3] and the targets each takes.
function hashOf(loss) {
    const { graph, ops } = newGraph();
    const target = loss.targetOf({ "shape": [2, 3], "dtype": "float32" });
    loss.call(ops.input("yTrue", target.shape, target.dtype), ops.input("yPred", [2, 3], "float32"), ops);
    return hashGraph(graph);
}

test("label smoothing: the cross-entropies' targets as Keras smooths them, the sparse one's without making them", () => {
    const softmax = (targets, scores, alpha) => overRows(targets, scores, (y, s) => -sum(logSoftmax(s).map((logP, c) => smooth(y[c], alpha, 3) * logP)));
    const binary = (targets, scores, alpha) => targets.map((sample, i) => mean(sample.map((y, j) => softplus(scores[i][j]) - scores[i][j] * smooth(y, alpha, 2))));
    for (const alpha of [0.1, 1]) {
        const loss = new SoftmaxCrossEntropy({ "labelSmoothing": alpha });
        for (const targets of [ONE_HOT, PROBABILITIES]) {
            assertClose(lossesOf(loss, targets, SCORES, [2, 3]), softmax(targets, SCORES, alpha), 1e-12);
            assertClose(lossesOf(loss, targets, SCORES, [2, 3], { "dtype": "float32" }), softmax(rounded(targets), SCORES, alpha), 1e-6);
        }
        // The sparse loss: that of the same classes one-hot.
        const sparse = new SparseSoftmaxCrossEntropy({ "labelSmoothing": alpha });
        assertClose(numbered(sparse, NUMBERS, SCORES, [2, 3]), softmax(ONE_HOT, SCORES, alpha), 1e-12);
        assertClose(numbered(sparse, NUMBERS, SCORES, [2, 3], { "dtype": "float32" }), softmax(ONE_HOT, SCORES, alpha), 1e-6);
        const yesNo = new BinaryCrossEntropy({ "labelSmoothing": alpha });
        assertClose(lossesOf(yesNo, YES_NO, BINARY_SCORES, [3]), binary(YES_NO, BINARY_SCORES, alpha), 1e-12);
        assertClose(lossesOf(yesNo, YES_NO, BINARY_SCORES, [3], { "dtype": "float32" }), binary(YES_NO, BINARY_SCORES, alpha), 1e-6);
    }
    // A class number that names no class gives only the smoothing's share; an ignored one 0.
    const share = (scores) => -0.2 * mean(logSoftmax(scores));
    const first = -0.8 * logSoftmax([1, 5, 2])[1] + share([1, 5, 2]) + share([0.5, -1, 3]);
    const second = 0 + share([-2, 0, 0.25]);
    const sparse = new SparseSoftmaxCrossEntropy({ "labelSmoothing": 0.2, "ignoreClass": 2 });
    assertClose(numbered(sparse, [[1, -1], [2, 3]], SCORES.slice(0, 2), [2, 3]), [first / 2, second / 2], 1e-12);
    // Without smoothing (0), each is the loss it was: the same graph.
    for (const Class of [SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy, BinaryCrossEntropy]) {
        assert.equal(hashOf(new Class({ "labelSmoothing": 0 })), hashOf(new Class()), Class.className);
    }
});

test("KL divergence: Σ y (log y - log p) of scores, 0 for a target of 0 and where the probabilities agree", () => {
    const kl = (targets, scores) => overRows(targets, scores, (y, s) => sum(logSoftmax(s).map((logP, c) => (y[c] > 0 ? y[c] * (Math.log(y[c]) - logP) : 0))));
    assertClose(lossesOf(new KLDivergence(), PROBABILITIES, SCORES, [2, 3]), kl(PROBABILITIES, SCORES), 1e-12);
    assertClose(lossesOf(new KLDivergence(), PROBABILITIES, SCORES, [2, 3], { "dtype": "float32" }), kl(rounded(PROBABILITIES), SCORES), 1e-6);
    // One-hot targets: SoftmaxCrossEntropy's loss, the targets' entropy being 0.
    assertClose(lossesOf(new KLDivergence(), ONE_HOT, SCORES, [2, 3]), lossesOf(new SoftmaxCrossEntropy(), ONE_HOT, SCORES, [2, 3]), 1e-15);
    // Targets that are the output's own probabilities (1/6, 2/6, 3/6): 0.
    assertClose(lossesOf(new KLDivergence(), [[1 / 6, 1 / 3, 1 / 2]], [[0, Math.log(2), Math.log(3)]], [3]), [0], 1e-15);
    // A confident mistake: large, and finite.
    assertClose(lossesOf(new KLDivergence(), [[0, 0, 1]], [[1e4, 0, -1e4]], [3], { "dtype": "float32" }), [2e4], 1e-6);
});

// Keras's binary focal cross-entropy in doubles, of scores.
const binaryFocal = (targets, scores, { gamma = 2, alpha = 0.25, applyClassBalancing = false, labelSmoothing = 0 } = {}) => targets.map((sample, i) => mean(sample.map((target, j) => {
    const s = scores[i][j];
    const y = smooth(target, labelSmoothing, 2);
    const wrong = y * sigmoid(-s) + (1 - y) * sigmoid(s);
    const weight = applyClassBalancing ? y * alpha + (1 - y) * (1 - alpha) : 1;
    return weight * wrong ** gamma * (softplus(s) - s * y);
})));

test("binary focal cross-entropy: (1 - pt)^gamma times the cross-entropy, balanced or not; with gamma 0 the cross-entropy", () => {
    for (const options of [{}, { "gamma": 0.5 }, { "gamma": 3, "alpha": 0.6, "applyClassBalancing": true }, { "labelSmoothing": 0.1, "applyClassBalancing": true }]) {
        const loss = new BinaryFocalCrossEntropy(options);
        assertClose(lossesOf(loss, YES_NO, BINARY_SCORES, [3]), binaryFocal(YES_NO, BINARY_SCORES, options), 1e-12);
        assertClose(lossesOf(loss, YES_NO, BINARY_SCORES, [3], { "dtype": "float32" }), binaryFocal(YES_NO, BINARY_SCORES, options), 1e-6);
    }
    const plain = lossesOf(new BinaryCrossEntropy(), YES_NO, BINARY_SCORES, [3], { "dtype": "float32" });
    assertSameValues(lossesOf(new BinaryFocalCrossEntropy({ "gamma": 0 }), YES_NO, BINARY_SCORES, [3], { "dtype": "float32" }), plain, "gamma 0");
    // Sure answers: 0 for the right one, 1e4 for the wrong one.
    assertClose(lossesOf(new BinaryFocalCrossEntropy(), [[1, 0]], [[1e4, 1e4]], [2], { "dtype": "float32" }), [5e3], 1e-6);
});

// Keras's focal cross-entropy of one class out of several in doubles, of scores.
const softmaxFocal = (targets, scores, { gamma = 2, alpha = 0.25, labelSmoothing = 0 } = {}) => overRows(targets, scores, (y, s) => {
    return -alpha * sum(logSoftmax(s).map((logP, c) => (-Math.expm1(logP)) ** gamma * smooth(y[c], labelSmoothing, 3) * logP));
});

test("softmax focal cross-entropy: -alpha (1 - p)^gamma log p; the sparse one that of one-hot targets, bit for bit", () => {
    const OPTIONS = [{}, { "gamma": 0.5, "alpha": 1 }, { "gamma": 1, "labelSmoothing": 0.1 }, { "gamma": 3, "alpha": 0.5 }];
    for (const options of OPTIONS) {
        const loss = new SoftmaxFocalCrossEntropy(options);
        for (const targets of [ONE_HOT, PROBABILITIES]) {
            assertClose(lossesOf(loss, targets, SCORES, [2, 3]), softmaxFocal(targets, SCORES, options), 1e-12);
            assertClose(lossesOf(loss, targets, SCORES, [2, 3], { "dtype": "float32" }), softmaxFocal(rounded(targets), SCORES, options), 1e-6);
        }
        if (options.labelSmoothing === undefined) {
            const { gamma, alpha } = options;
            const dense = lossesOf(new SoftmaxFocalCrossEntropy({ gamma, alpha }), ONE_HOT, SCORES, [2, 3], { "dtype": "float32" });
            assertSameValues(numbered(new SparseSoftmaxFocalCrossEntropy({ gamma, alpha }), NUMBERS, SCORES, [2, 3], { "dtype": "float32" }), dense, JSON.stringify(options));
        }
    }
    // gamma 0 and alpha 1: SoftmaxCrossEntropy's, bit for bit.
    const plain = lossesOf(new SoftmaxCrossEntropy(), PROBABILITIES, SCORES, [2, 3], { "dtype": "float32" });
    assertSameValues(lossesOf(new SoftmaxFocalCrossEntropy({ "gamma": 0, "alpha": 1 }), PROBABILITIES, SCORES, [2, 3], { "dtype": "float32" }), plain, "gamma 0");
    // Sparse: a class number that names no class and an ignored one count as 0.
    const named = softmaxFocal([[0, 1, 0]], [[-2, 0, 0.25]])[0];
    assertClose(numbered(new SparseSoftmaxFocalCrossEntropy({ "ignoreClass": 0 }), [[0, 3], [-1, 1]], SCORES.slice(0, 2), [2, 3]), [0, named / 2], 1e-12);
    // A confident mistake: large, and finite.
    assertClose(lossesOf(new SoftmaxFocalCrossEntropy(), [[0, 0, 1]], [[1e4, 0, -1e4]], [3], { "dtype": "float32" }), [0.25 * 2e4], 1e-6);
});

test("the focal losses' gradient at a sure answer is 0, not NaN, for gamma below 1 too", async () => {
    // Scores of 800 make p exactly 1 in doubles: 1 - p is 0, where x^gamma has an infinite slope.
    const scores = [800, 0, -1, 1, 800, 0];
    for (const gamma of [0.5, 2]) {
        for (const [loss, targets] of [
            [new SoftmaxFocalCrossEntropy({ gamma }), (ops) => ops.constant([1, 0, 0, 0, 1, 0], [2, 3], "float64")],
            [new SparseSoftmaxFocalCrossEntropy({ gamma }), (ops) => ops.constant([0, 1], [2], "int32")],
            [new BinaryFocalCrossEntropy({ gamma }), (ops) => ops.constant([1, 0, 1, 0, 1, 0], [2, 3], "float64")]
        ]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [2, 3], "float64");
            const [gradient] = gradients(graph, ops, ops.reduceSum(loss.call(targets(ops), x, ops)), [x]);
            const [{ values }] = await evaluate(graph, [gradient], { "feeds": { "x": [scores, [2, 3], "float64"] } });
            assert.ok(values.every(Number.isFinite), `${loss.constructor.className}, gamma ${gamma}: ${values}`);
            assert.equal(Math.abs(values[0]) + Math.abs(values[4]), 0);
        }
    }
});

test("the hinges: max(1 - y ŷ, 0), squared or not, a target of 0 taken as -1; the categorical one per row", () => {
    const targets = [[1, 0, 1], [0, 0, 1], [-1, 1, -1], [1, -1, 0]];
    const outputs = [[0.3, -2, 1.5], [0.5, -0.2, 2], [-1, 1, 0.9], [-0.4, 0, 1e4]];
    const hinge = (y, p) => Math.max(1 - (y === 0 ? -1 : y) * p, 0);
    const expected = (term) => targets.map((sample, i) => mean(sample.map((y, j) => term(y, outputs[i][j]))));
    for (const [loss, term] of [[new Hinge(), hinge], [new SquaredHinge(), (y, p) => hinge(y, p) ** 2]]) {
        assertClose(lossesOf(loss, targets, outputs, [3]), expected(term), 1e-12);
        assertClose(lossesOf(loss, targets, outputs, [3], { "dtype": "float32" }), expected(term), 1e-6);
    }
    // Targets of 0 and 1 are those of -1 and 1.
    assertSameValues(lossesOf(new Hinge(), [[1, 0, 1], [0, 0, 1]], outputs.slice(0, 2), [3]), lossesOf(new Hinge(), [[1, -1, 1], [-1, -1, 1]], outputs.slice(0, 2), [3]), "0 and 1");
    const categorical = (wanted, scores) => overRows(wanted, scores, (y, s) => {
        return Math.max(0, Math.max(...s.map((score, c) => (1 - y[c]) * score)) - sum(s.map((score, c) => y[c] * score)) + 1);
    });
    for (const wanted of [ONE_HOT, PROBABILITIES]) {
        assertClose(lossesOf(new CategoricalHinge(), wanted, SCORES, [2, 3]), categorical(wanted, SCORES), 1e-12);
        assertClose(lossesOf(new CategoricalHinge(), wanted, SCORES, [2, 3], { "dtype": "float32" }), categorical(rounded(wanted), SCORES), 1e-6);
    }
    // 0 where the true class's score is at least 1 and leads by 1; not where it leads but is below 1.
    assertClose(lossesOf(new CategoricalHinge(), [[0, 1, 0], [0, 1, 0]], [[-5, 2, 1], [-5, 0.5, -3]], [3]), [0, 0.5], 1e-15);
});

test("Dice and Tversky: over each sample's positions, 0 where the output is the target and 1 where they do not meet", () => {
    const targets = [[1, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0]];
    const outputs = [[0.9, 0.2, 0.7, 0.6], [0.1, 0.5, 0.3, 0.2], [0.1, 0, 0.3, 0], [1, 1, 0, 0]];
    const product = (i, term) => sum(targets[i].map((y, j) => term(y, outputs[i][j])));
    const dice = targets.map((sample, i) => 1 - 2 * product(i, (y, p) => y * p) / (sum(sample) + sum(outputs[i]) + 1e-7));
    const tversky = (alpha, beta) => targets.map((sample, i) => {
        const truePositives = product(i, (y, p) => y * p);
        return 1 - truePositives / (truePositives + alpha * product(i, (y, p) => (1 - y) * p) + beta * product(i, (y, p) => y * (1 - p)) + 1e-7);
    });
    assertClose(dice.slice(2), [1, 2.5e-8], 1e-6);
    for (const shape of [[4], [2, 2]]) {
        assertClose(lossesOf(new Dice(), targets, outputs, shape), dice, 1e-12);
        assertClose(lossesOf(new Dice(), targets, outputs, shape, { "dtype": "float32" }), dice, 1e-6);
    }
    for (const [alpha, beta] of [[0.5, 0.5], [0.3, 0.7], [0, 1]]) {
        const loss = new Tversky({ alpha, beta });
        assertClose(lossesOf(loss, targets, outputs, [2, 2]), tversky(alpha, beta), 1e-12);
        assertClose(lossesOf(loss, targets, outputs, [4], { "dtype": "float32" }), tversky(alpha, beta), 1e-6);
    }
    // Tversky's of 0.5 and 0.5 is Dice's, but for where 1e-7 goes.
    assertClose(tversky(0.5, 0.5), dice, 1e-7);
});

test("outputs and targets of integers and bools are calculated in float32", () => {
    const yes = [[1, 0, 1], [0, 0, 1]];
    const scores = [[2, -1, 0], [1, 1, -3]];
    for (const make of [() => new BinaryCrossEntropy({ "labelSmoothing": 0.1 }), () => new BinaryFocalCrossEntropy(), () => new Hinge(), () => new SquaredHinge()]) {
        assertClose(lossesOf(make(), yes, scores, [3], { "dtype": "int32", "targetDType": "bool" }), lossesOf(make(), yes, scores, [3]), 1e-6);
    }
    const outputs = [[1, 1, 0], [0, 0, 1]];
    for (const make of [() => new Dice(), () => new Tversky({ "alpha": 0.2 })]) {
        assertClose(lossesOf(make(), yes, outputs, [3], { "dtype": "bool" }), lossesOf(make(), yes, outputs, [3]), 1e-6);
    }
    for (const make of [() => new SoftmaxCrossEntropy({ "labelSmoothing": 0.1 }), () => new KLDivergence(), () => new SoftmaxFocalCrossEntropy(), () => new CategoricalHinge()]) {
        assertClose(lossesOf(make(), ONE_HOT, SCORES, [2, 3], { "dtype": "float32", "targetDType": "int32" }), lossesOf(make(), ONE_HOT, SCORES, [2, 3]), 1e-6);
    }
});

test("the losses check their options and name themselves", () => {
    for (const Class of [SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy, BinaryCrossEntropy, BinaryFocalCrossEntropy, SoftmaxFocalCrossEntropy]) {
        for (const labelSmoothing of [-0.1, 1.5, "0.1", NaN]) {
            assert.throws(() => new Class({ labelSmoothing, "name": "l" }), /^TypeError: Loss "l": "labelSmoothing" must be a number from 0 to 1\.$/);
        }
    }
    for (const Class of [BinaryFocalCrossEntropy, SoftmaxFocalCrossEntropy, SparseSoftmaxFocalCrossEntropy]) {
        for (const gamma of [-1, Infinity, "2"]) {
            assert.throws(() => new Class({ gamma, "name": "f" }), /Loss "f": "gamma" must be a number of 0 or more/);
        }
        for (const alpha of [-0.1, 1.1, "0.5"]) {
            assert.throws(() => new Class({ alpha, "name": "f" }), /Loss "f": "alpha" must be a number from 0 to 1/);
        }
    }
    assert.throws(() => new BinaryFocalCrossEntropy({ "applyClassBalancing": 1, "name": "f" }), /Loss "f": "applyClassBalancing" must be true or false/);
    assert.throws(() => new SparseSoftmaxFocalCrossEntropy({ "labelSmoothing": 0.1 }), /gw\.losses\.SparseSoftmaxFocalCrossEntropy has no option "labelSmoothing"/);
    assert.throws(() => new Tversky({ "alpha": -1, "name": "t" }), /Loss "t": "alpha" must be a number of 0 or more/);
    assert.throws(() => new Tversky({ "beta": Infinity, "name": "t" }), /Loss "t": "beta" must be a number of 0 or more/);
    assert.throws(() => new Dice({ "axis": 1 }), /gw\.losses\.Dice has no option "axis"/);
    for (const Class of [KLDivergence, SoftmaxFocalCrossEntropy, CategoricalHinge]) {
        assert.throws(() => lossesOf(new Class({ "name": "c" }), [[1]], [[1]], []), /^RangeError: Loss "c" needs an output with an axis of classes/);
    }
    assert.throws(() => new SparseSoftmaxFocalCrossEntropy({ "name": "c" }).targetOf({ "shape": [4], "dtype": "float32" }), /^RangeError: Loss "c" needs an output with an axis of classes/);
    assert.match(new KLDivergence().name, /^klDivergence_\d+$/);
    assert.match(new SparseSoftmaxFocalCrossEntropy().name, /^sparseSoftmaxFocalCrossEntropy_\d+$/);
    assert.match(new SquaredHinge().name, /^squaredHinge_\d+$/);
    assert.match(new Tversky().name, /^tversky_\d+$/);
});

test("a model trains with each of these losses, and is saved and loaded with it", async () => {
    const random = new Random(13, "classification losses");
    // Three classes of four features: which of three sums is the largest.
    const samples = Array.from({ "length": 64 }, () => {
        const x = Array.from({ "length": 4 }, () => random.uniform() * 2 - 1);
        const sums = [x[0] + x[1], x[2] - x[1], x[3] - x[0]];
        return { x, "label": sums.indexOf(Math.max(...sums)) };
    });
    const datasetOf = (numbers) => {
        const dataset = new gw.data.Dataset(async ({ x, label }) => ({
            "x": new gw.data.Tensor(x, [4]),
            "y": numbers ? new gw.data.Tensor([label], [], { "dtype": "int32" }) : new gw.data.Tensor([0, 1, 2].map((c) => (c === label ? 1 : 0)), [3])
        }), { "batch": 16 });
        dataset.add(...samples);
        return dataset;
    };
    const [oneHot, numbers] = [datasetOf(false), datasetOf(true)];
    for (const [make, dataset, activation] of [
        [() => new SoftmaxCrossEntropy({ "labelSmoothing": 0.1 }), oneHot],
        [() => new SparseSoftmaxCrossEntropy({ "labelSmoothing": 0.1 }), numbers],
        [() => new BinaryCrossEntropy({ "labelSmoothing": 0.1 }), oneHot],
        [() => new KLDivergence(), oneHot],
        [() => new BinaryFocalCrossEntropy({ "applyClassBalancing": true }), oneHot],
        [() => new SoftmaxFocalCrossEntropy({ "labelSmoothing": 0.1 }), oneHot],
        [() => new SparseSoftmaxFocalCrossEntropy({ "gamma": 0.5 }), numbers],
        [() => new Hinge(), oneHot],
        [() => new SquaredHinge(), oneHot],
        [() => new CategoricalHinge(), oneHot],
        [() => new Dice(), oneHot, "sigmoid"],
        [() => new Tversky({ "alpha": 0.3, "beta": 0.7 }), oneHot, "sigmoid"]
    ]) {
        const input = new gw.layers.Input({ "shape": [4] });
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "tanh", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const output = new gw.layers.Dense({ "units": 3, activation, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [make()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }) });
        const before = await model.evaluate(dataset);
        await model.fit(dataset, { "epochs": 15 });
        const after = await model.evaluate(dataset);
        const name = make().constructor.className;
        assert.ok(after.losses[0] < 0.9 * before.losses[0], `${name}: ${before.losses[0]} -> ${after.losses[0]}`);
        const bytes = await exportBytes(model);
        await model.dispose();
        const loaded = await gw.model.import(bytes);
        assert.deepEqual(await loaded.evaluate(dataset), after, name);
        await loaded.dispose();
    }
});
