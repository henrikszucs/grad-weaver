// The metrics of classes beyond the accuracy: Precision, Recall, F1, MeanIoU, AUC and the top-k
// accuracies, against counts made one position at a time here; their edge cases (NaN, ties, classes
// that never appear, ignored positions); compiled against the interpreter; on several resources;
// and saved and loaded. Keras's own are in tests/reference/keras-metrics.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertClose, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const { AUC, CategoricalAccuracy, F1, MeanIoU, Precision, Recall, SparseCategoricalAccuracy, SparseTopKCategoricalAccuracy, TopKCategoricalAccuracy } = gw.metrics;
const { BinaryCrossEntropy, SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy } = gw.losses;

const device = await CPU.module.createDevice({ "resource": "test-device" });

const sizeOf = (shape) => shape.reduce((a, b) => a * b, 1);

// The options of a model whose output is its input, so that metrics see the predictions as given.
function optionsOf({ metrics, shape, loss, dtype = "float32", resources }) {
    const input = new gw.layers.Input({ shape, dtype });
    return { "inputs": [input], "outputs": [input], "losses": [loss], metrics, "optimizer": new gw.optimizers.Adam(), ...(resources ? { resources } : {}) };
}

function datasetOf({ samples, shape, sparse, dtype = "float32", batch = 3 }) {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({
        "x": new gw.data.Tensor(x, shape, { dtype }),
        "y": new gw.data.Tensor(y, sparse ? shape.slice(0, -1) : shape, { "dtype": sparse ? "int32" : dtype })
    }), { batch });
    dataset.add(...samples);
    return dataset;
}

// What evaluate() reports for `metrics` on samples { x: the prediction, y: the targets }.
async function measure({ metrics, samples, shape, sparse = false, loss, dtype, batch, resources }) {
    const model = await gw.model.create(optionsOf({ metrics, shape, dtype, resources, "loss": loss ?? (sparse ? new SparseSoftmaxCrossEntropy() : new SoftmaxCrossEntropy()) }));
    try {
        return (await model.evaluate(datasetOf({ samples, shape, sparse, dtype, batch }))).metrics;
    } finally {
        await model.dispose();
    }
}
const measureBinary = (options) => measure({ "loss": new BinaryCrossEntropy(), ...options });

// The counts per class of pairs [predicted, actual], either of which may be null (none).
function countsOf(pairs, classes) {
    const of = (test) => Array.from({ "length": classes }, (_, index) => pairs.filter((pair) => test(pair, index)).length);
    return {
        "right": of(([predicted, actual], index) => predicted === index && actual === index),
        "predicted": of(([predicted], index) => predicted === index),
        "actual": of(([, actual], index) => actual === index)
    };
}
const ratio = (top, bottom) => (bottom > 0 ? top / bottom : 0);
const sum = (values) => values.reduce((a, b) => a + b, 0);
const SCORES = {
    "Precision": (right, predicted) => ratio(right, predicted),
    "Recall": (right, predicted, actual) => ratio(right, actual),
    "F1": (right, predicted, actual) => ratio(2 * right, predicted + actual)
};
function expectedScore(name, { right, predicted, actual }, { average = "macro", classId }) {
    const values = right.map((each, index) => SCORES[name](each, predicted[index], actual[index]));
    if (classId !== undefined) {
        return values[classId];
    }
    if (average === "micro") {
        return SCORES[name](sum(right), sum(predicted), sum(actual));
    }
    return average === "macro" ? sum(values) / values.length : ratio(sum(values.map((value, index) => value * actual[index])), sum(actual));
}
const OPTIONS = [{}, { "average": "macro" }, { "average": "micro" }, { "average": "weighted" }, { "classId": 0 }, { "classId": 2 }];

// Random scores and class numbers: 5 classes, of which the last is never the true one.
function classSamples(seed, count, shape) {
    const random = new Random(seed, "class metrics");
    const classes = shape.at(-1);
    return Array.from({ "length": count }, () => {
        const y = Array.from({ "length": sizeOf(shape) / classes }, () => random.below(classes - 1));
        // The true class's score is raised, so that about half of the answers are right.
        const x = Array.from({ "length": sizeOf(shape) }, (_, index) => Math.fround(random.normal() + (y[Math.floor(index / classes)] === index % classes ? 1 : 0)));
        return { x, y };
    });
}
const rowsOf = ({ x, y }, classes) => y.map((target, row) => [x.slice(row * classes, (row + 1) * classes), target]);
const oneHot = ({ x, y }, classes) => ({ x, "y": y.flatMap((target) => Array.from({ "length": classes }, (_, index) => (index === target ? 1 : 0))) });

test("precision, recall and F1 of classes: every average, and one class, for class numbers and one-hot targets", async () => {
    for (const shape of [[5], [4, 5]]) {
        const samples = classSamples(1, 40, shape);
        const pairs = samples.flatMap((sample) => rowsOf(sample, 5)).map(([row, target]) => [row.indexOf(Math.max(...row)), target]);
        const counts = countsOf(pairs, 5);
        const cases = Object.keys(SCORES).flatMap((name) => OPTIONS.map((options) => [name, options]));
        const expected = cases.map(([name, options]) => expectedScore(name, counts, options));
        const metricsOf = (kind) => cases.map(([name, options]) => new gw.metrics[name]({ kind, ...options }));
        assertClose(await measure({ "metrics": metricsOf("sparse"), samples, shape, "sparse": true }), expected, 1e-12);
        assertClose(await measure({ "metrics": metricsOf("categorical"), "samples": samples.map((sample) => oneHot(sample, 5)), shape }), expected, 1e-12);
    }
});

test("precision, recall and F1 of yes-or-no answers are those of \"yes\", at a threshold", async () => {
    const samples = [
        { "x": [2, -1], "y": [1, 0] },               // found, rightly no
        { "x": [-3, 0.5], "y": [1, 1] },             // missed, found
        { "x": [0, 0.2], "y": [1, 0] }               // missed (0 is not above 0), a false yes
    ];
    const metrics = [new Precision(), new Recall(), new F1(), new Precision({ "threshold": 1 }), new Recall({ "threshold": 1 })];
    assertClose(await measureBinary({ metrics, samples, "shape": [2] }), [2 / 3, 2 / 4, 4 / 7, 1, 1 / 4], 1e-12);
});

test("a model that always says no: the accuracy looks good, recall and F1 are 0, not NaN", async () => {
    const samples = Array.from({ "length": 20 }, (_, index) => ({ "x": [-1], "y": [index === 0 ? 1 : 0] }));
    const metrics = [new gw.metrics.BinaryAccuracy(), new Precision(), new Recall(), new F1()];
    assertClose(await measureBinary({ metrics, samples, "shape": [1] }), [0.95, 0, 0, 0], 1e-12);
});

test("mean IoU: over the classes that appear, and of yes-or-no masks", async () => {
    const samples = classSamples(2, 10, [6, 5]);
    const pairs = samples.flatMap((sample) => rowsOf(sample, 5)).map(([row, target]) => [row.indexOf(Math.max(...row)), target]);
    const { right, predicted, actual } = countsOf(pairs, 5);
    const unions = right.map((each, index) => predicted[index] + actual[index] - each);
    const expected = sum(right.map((each, index) => ratio(each, unions[index]))) / unions.filter((union) => union > 0).length;
    assertClose(await measure({ "metrics": [new MeanIoU({ "kind": "sparse" })], samples, "shape": [6, 5], "sparse": true }), [expected], 1e-12);

    // Class 2 is neither predicted nor there: the mean is over classes 0 (1 of 2) and 1 (1 of 2).
    const two = [{ "x": [3, 1, 0], "y": [0] }, { "x": [1, 3, 0], "y": [0] }, { "x": [1, 3, 0], "y": [1] }];
    assertClose(await measure({ "metrics": [new MeanIoU({ "kind": "sparse" })], "samples": two, "shape": [3], "sparse": true }), [0.5], 1e-12);

    // A mask: yes is 2 of 4 (2 both, 1 missed, 1 false), no 1 of 3.
    const mask = [{ "x": [1, 1, -1, 1, -1], "y": [1, 1, 1, 0, 0] }];
    assertClose(await measureBinary({ "metrics": [new MeanIoU()], "samples": mask, "shape": [5] }), [(2 / 4 + 1 / 3) / 2], 1e-12);
});

// The exact area under the ROC curve: how often a "yes" scores above a "no", a tie as a half.
function exactRoc(positives, negatives) {
    const wins = positives.flatMap((yes) => negatives.map((no) => (yes > no ? 1 : yes === no ? 0.5 : 0)));
    return sum(wins) / wins.length;
}

test("AUC is near the exact area under the ROC curve, and exact where every bucket holds one score", async () => {
    const random = new Random(3, "auc");
    const samples = Array.from({ "length": 300 }, () => {
        const yes = random.uniform() < 0.3;
        return { "x": [Math.fround(random.normal() + (yes ? 1 : 0))], "y": [yes ? 1 : 0] };
    });
    const exact = exactRoc(samples.filter(({ y }) => y[0] === 1).map(({ x }) => x[0]), samples.filter(({ y }) => y[0] === 0).map(({ x }) => x[0]));
    const [area, fine] = await measureBinary({ "metrics": [new AUC(), new AUC({ "thresholds": 5000 })], samples, "shape": [1], "batch": 32 });
    assert.ok(Math.abs(area - exact) < 5e-3, `${area} is near ${exact}`);
    assert.ok(Math.abs(fine - exact) < 2e-4, `${fine} is nearer to ${exact}`);

    const probabilities = [{ "x": [0.1, 0.4], "y": [0, 0] }, { "x": [0.35, 0.8], "y": [1, 1] }];
    const metrics = [new AUC({ "fromScores": false }), new AUC({ "fromScores": false, "curve": "pr", "thresholds": 1000 })];
    const [roc, pr] = await measureBinary({ metrics, "samples": probabilities, "shape": [2] });
    assertClose([roc], [0.75], 1e-12);
    // Half of the recall at a precision of 1, then from 1 of 2 answers to 2 of 3.
    assertClose([pr], [0.5 + 0.5 * (1 - Math.log(3 / 2))], 1e-9);
});

test("AUC: perfect, reversed, constant and one-sided scores, and values at the ends", async () => {
    const roc = async (x, y, options = {}) => (await measureBinary({ "metrics": [new AUC(options)], "samples": [{ x, y }], "shape": [x.length] }))[0];
    assert.equal(await roc([-2, -1, 1, 2], [0, 0, 1, 1]), 1);
    assert.equal(await roc([2, 1, -1, -2], [0, 0, 1, 1]), 0);
    assert.equal(await roc([0.3, 0.3, 0.3, 0.3], [0, 1, 0, 1]), 0.5);
    assert.equal(await roc([1, 2], [1, 1]), 0, "without a \"no\" there is no curve");
    assert.equal(await roc([0, 1, 1, 0], [0, 1, 1, 0], { "fromScores": false }), 1);
    assert.equal(await roc([1000, -1000], [1, 0], { "curve": "pr" }), 1);
    assert.equal(await roc([-5, 7], [0, 1], { "fromScores": false }), 1, "values outside 0 to 1 count as the ends");
});

test("top-k accuracy: the true class among the k highest, ties in its favour; with a k of 1, the accuracy", async () => {
    const shape = [3, 5];
    const samples = classSamples(4, 30, shape);
    // Ties: scores rounded to halves.
    samples.forEach((sample) => {
        sample.x = sample.x.map((score) => Math.round(score * 2) / 2);
    });
    const rows = samples.flatMap((sample) => rowsOf(sample, 5));
    const ks = [1, 2, 3, 5, 9];
    const expected = ks.map((k) => rows.filter(([row, target]) => row.filter((score) => score > row[target]).length < k).length / rows.length);
    const sparse = await measure({ "metrics": [...ks.map((k) => new SparseTopKCategoricalAccuracy({ k })), new SparseCategoricalAccuracy()], samples, shape, "sparse": true });
    assertClose(sparse, [...expected, expected[0]], 1e-12);
    const categorical = await measure({ "metrics": [...ks.map((k) => new TopKCategoricalAccuracy({ k })), new CategoricalAccuracy()], "samples": samples.map((sample) => oneHot(sample, 5)), shape });
    assertClose(categorical, [...expected, expected[0]], 1e-12);
    assert.equal(new TopKCategoricalAccuracy().k, 5);
});

test("a NaN is never a right answer", async () => {
    // Of classes: the first position predicts nothing, so its true class is missed.
    const samples = [{ "x": [NaN, 5, 1], "y": [1] }, { "x": [0, 5, 1], "y": [1] }];
    const metrics = [
        new Precision({ "kind": "sparse", "classId": 1 }), new Recall({ "kind": "sparse", "classId": 1 }), new Precision({ "kind": "sparse", "classId": 0 }),
        new SparseTopKCategoricalAccuracy({ "k": 3 })
    ];
    assertClose(await measure({ metrics, samples, "shape": [3], "sparse": true }), [1, 1 / 2, 0, 1 / 2], 1e-12);
    const binary = [{ "x": [NaN, 2], "y": [1, 1] }, { "x": [NaN, -2], "y": [0, 0] }];
    // For AUC, a NaN "yes" is below every "no", and a NaN "no" above every "yes": 1 of 4 pairs.
    assertClose(await measureBinary({ "metrics": [new Precision(), new Recall(), new AUC()], "samples": binary, "shape": [2] }), [1, 1 / 2, 1 / 4], 1e-12);
});

test("ignored positions are not counted, and a class number that names no class is predicted wrongly", async () => {
    const samples = [{ "x": [5, 1, 1, 5, 5, 1], "y": [0, -1, 1] }, { "x": [1, 5, 5, 1, 1, 5], "y": [-1, -1, 1] }, { "x": [5, 1, 5, 1, 1, 5], "y": [0, 7, 1] }];
    const metricsOf = (options) => [
        ...[Precision, Recall].flatMap((type) => [0, 1].map((classId) => new type({ "kind": "sparse", classId, ...options }))),
        new SparseTopKCategoricalAccuracy({ "k": 1, ...options })
    ];
    const run = (options) => measure({ "metrics": metricsOf(options), samples, "shape": [3, 2], "sparse": true });
    // Counted: (0, 0), (0, 1), (1, 1), (0, 0), (0, none), (1, 1), as (predicted, actual).
    assertClose(await run({ "ignoreClass": -1 }), [2 / 4, 1, 1, 2 / 3, 4 / 6], 1e-12);
    // With the ignored positions: (1, none), (1, none) and (0, none) more.
    assertClose(await run({}), [2 / 5, 2 / 4, 1, 2 / 3, 4 / 9], 1e-12);
});

test("outputs of narrow floats and of integers", async () => {
    const samples = [{ "x": [3, 1, 2], "y": [1, 0, 0] }, { "x": [1, 3, 0], "y": [1, 0, 0] }];
    for (const dtype of ["float16", "float64", "int32", "uint8"]) {
        const metrics = [new Precision({ "kind": "categorical", "classId": 0 }), new Recall({ "kind": "categorical", "classId": 0 }), new TopKCategoricalAccuracy({ "k": 2 }), new AUC()];
        // Of the pairs of a "yes" (3, 1) and a "no" (1, 2, 3, 0): 3 above all but one tie, 1 above one, with one tie.
        assertClose(await measure({ metrics, samples, "shape": [3], dtype }), [1, 1 / 2, 1, (3.5 + 1.5) / 8], 1e-12);
    }
});

// Every new metric, with options that reach each branch of its update and its result.
const every = (kind) => [
    ...[Precision, Recall, F1].flatMap((type) => (kind === "binary" ? [{}] : OPTIONS).map((options) => new type({ kind, ...options }))),
    new MeanIoU({ kind }),
    ...(kind === "sparse" ? [new SparseTopKCategoricalAccuracy({ "k": 2, "ignoreClass": 1 }), new F1({ kind, "ignoreClass": 1 })] : [new AUC(), new AUC({ "curve": "pr", "fromScores": false })]),
    ...(kind === "categorical" ? [new TopKCategoricalAccuracy({ "k": 2 })] : [])
];

test("the compiled updates and results agree with the interpreter bit for bit", () => {
    const shape = [4, 5];
    const samples = classSamples(5, 6, shape);
    samples[1].x[3] = NaN;
    samples[2].x[7] = -0;
    samples[3].x[8] = Infinity;
    for (const kind of ["binary", "categorical", "sparse"]) {
        const loss = { "binary": BinaryCrossEntropy, "categorical": SoftmaxCrossEntropy, "sparse": SparseSoftmaxCrossEntropy }[kind];
        const built = buildModel(optionsOf({ "metrics": every(kind), shape, "loss": new loss() }));
        const given = kind === "sparse" ? samples : samples.map((sample) => oneHot(sample, 5));
        const targets = kind === "sparse" ? [given.flatMap(({ y }) => y), [6, 4], "int32"] : [given.flatMap(({ y }) => y), [6, ...shape], "float32"];
        const feeds = { [built.inputNames[0]]: [given.flatMap(({ x }) => x), [6, ...shape], "float32"], [built.targetNames[0]]: targets };
        compareWithInterpreter(built.graph, { "fetches": built.metricResults, "assigns": built.evaluate.assigns }, feeds, { "backend": CPU.name, device });
        built.release();
    }
});

test("on three resources the counts add up to what one resource gives", async () => {
    const resources = await Promise.all([0, 1, 2].map(() => gw.backend.addResource({ "backend": CPU.name })));
    const shape = [4, 5];
    const samples = classSamples(6, 25, shape);
    try {
        for (const kind of ["binary", "categorical", "sparse"]) {
            const given = { "samples": kind === "sparse" ? samples : samples.map((sample) => oneHot(sample, 5)), shape, "sparse": kind === "sparse", "batch": 8 };
            const run = (ids) => (kind === "binary" ? measureBinary : measure)({ ...given, "metrics": every(kind), "resources": ids });
            assert.deepEqual(await run(resources), await run(resources.slice(0, 1)), kind);
        }
    } finally {
        await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
    }
});

test("a saved model keeps its metrics, and a loaded one takes new ones", async () => {
    const shape = [4, 5];
    const samples = classSamples(7, 12, shape);
    const model = await gw.model.create(optionsOf({ "metrics": every("sparse"), shape, "loss": new SparseSoftmaxCrossEntropy() }));
    const dataset = datasetOf({ samples, shape, "sparse": true });
    const expected = await model.evaluate(dataset);
    const bytes = await exportBytes(model);
    await model.dispose();
    const loaded = await gw.model.import(bytes);
    assert.deepEqual(await loaded.evaluate(dataset), expected);
    await loaded.dispose();
    const replaced = await gw.model.import(bytes, { "metrics": [new F1({ "kind": "sparse" })] });
    assert.deepEqual((await replaced.evaluate(dataset)).metrics, [expected.metrics[12]], "the macro F1, the 13th of them");
    await replaced.dispose();
});

test("a metric of one's own is given the shape of its output in build()", async () => {
    const shapes = [];
    class PerColumn extends gw.metrics.Metric {
        build(outputShape) {
            shapes.push(outputShape);
            this.total = this.addVariable("total", outputShape);
        }

        update(yTrue, yPred, ops) {
            ops.assign(this.total, ops.add(ops.read(this.total), ops.cast(ops.reduceSum(yPred, [0]), "float64")));
        }

        result(ops) {
            return ops.reduceMax(ops.read(this.total));
        }
    }
    const samples = [{ "x": [1, 2], "y": [0, 0] }, { "x": [3, 5], "y": [0, 0] }];
    assert.deepEqual(await measureBinary({ "metrics": [new PerColumn()], samples, "shape": [2] }), [7]);
    assert.deepEqual(shapes, [[2]]);
});

test("names, defaults, and options that do not fit", async () => {
    assert.match(new Precision().name, /^precision_\d+$/);
    assert.match(new MeanIoU().name, /^meanIoU_\d+$/);
    assert.match(new AUC().name, /^auc_\d+$/);
    assert.throws(() => new F1({ "kind": "multi" }), /"kind" must be one of "binary", "categorical", "sparse"/);
    assert.throws(() => new F1({ "kind": "sparse", "average": "mean" }), /"average" must be one of "macro", "micro", "weighted"/);
    assert.throws(() => new F1({ "average": "macro" }), /"average" and "classId" are for the kinds/);
    assert.throws(() => new Recall({ "kind": "sparse", "average": "macro", "classId": 1 }), /"average" or "classId", not both/);
    assert.throws(() => new Recall({ "kind": "sparse", "classId": -1 }), /"classId" must be the number of a class/);
    assert.throws(() => new Recall({ "kind": "sparse", "threshold": 0.5 }), /"threshold" is for the kind "binary"/);
    assert.throws(() => new Recall({ "threshold": "half" }), /"threshold" must be a number/);
    assert.throws(() => new MeanIoU({ "kind": "categorical", "ignoreClass": 0 }), /"ignoreClass" is for the kind "sparse"/);
    assert.throws(() => new MeanIoU({ "average": "macro" }), /gw\.metrics\.MeanIoU has no option "average"/);
    assert.throws(() => new AUC({ "curve": "ROC" }), /"curve" must be one of "roc", "pr"/);
    assert.throws(() => new AUC({ "thresholds": 1 }), /"thresholds" must be a whole number of 2 or more/);
    assert.throws(() => new AUC({ "fromScores": 1 }), /"fromScores" must be true or false/);
    assert.throws(() => new TopKCategoricalAccuracy({ "k": 0 }), /"k" must be a whole number of 1 or more/);
    const refused = (options, error) => assert.rejects(gw.model.create(optionsOf(options)), error);
    await refused({ "metrics": [new F1({ "kind": "sparse", "classId": 3 })], "shape": [3], "loss": new SparseSoftmaxCrossEntropy() }, /"classId" is 3, but the output has 3 classes/);
    await refused({ "metrics": [new F1({ "kind": "categorical", "name": "f" })], "shape": [], "loss": new BinaryCrossEntropy() }, /Metric "f" needs an output with an axis of classes/);
    await refused({ "metrics": [new F1({ "kind": "categorical" })], "shape": [3], "loss": new SparseSoftmaxCrossEntropy() }, /takes targets of \[batch, 3\] of float32/);
});
