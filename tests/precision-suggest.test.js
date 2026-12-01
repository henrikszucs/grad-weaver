// gw.precision.suggest() (src/precision/suggest.js): the plan whose weights take the fewest
// bytes in a file and that keeps to a goal, from measurements on data. Its probe measures what an
// applied plan gives, bit for bit on the CPU, so every cost it reports is the applied model's; it
// keeps wide what does not fit a narrow format, keeps to each kind of goal, reports the memory the
// prediction step plans, and refuses options that do not fit.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import { internalsOf, predictionPeak } from "../src/precision/model.js";

const { Input, Dense, LayerNormalization } = gw.layers;
const { HeNormal, RandomUniform } = gw.initializers;

const samples = Array.from({ "length": 96 }, (_, i) => ({
    "x": Array.from({ "length": 8 }, (__, k) => Math.sin(i * 0.7 + k)),
    "y": [Math.cos(i * 0.3), Math.sin(i * 0.2)]
}));

function datasetOf() {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y, [2]) }), { "batch": 32 });
    dataset.add(...samples);
    return dataset;
}

// A trained model of Dense layers with layer normalization, and a metric.
async function trainedModel() {
    const input = new Input({ "shape": [8] });
    const hidden = new Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
    const layered = new LayerNormalization({ "name": "layered" }).connect(hidden);
    const output = new Dense({ "name": "scores", "units": 2, "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(layered);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "metrics": [new gw.metrics.MeanAbsoluteError()],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    await model.fit(datasetOf(), { "epochs": 10 });
    return model;
}

const lossOf = async (model) => (await model.evaluate(datasetOf())).losses[0];

test("every cost suggest() reports is what the applied plan measures, bit for bit, and the model does not change", async () => {
    const model = await trainedModel();
    const before = await model.evaluate(datasetOf());
    const suggestion = await gw.precision.suggest(model, { "data": datasetOf(), "goal": { "maxLossRise": 0.001 } });
    assert.equal(suggestion.baseline.loss, before.losses[0]);
    assert.deepEqual(suggestion.baseline.metrics, before.metrics);
    assert.deepEqual(suggestion.tensors.map((tensor) => tensor.name), ["hidden/kernel", "hidden/bias", "layered/gamma", "layered/beta", "scores/kernel", "scores/bias"]);
    for (const tensor of suggestion.tensors) {
        assert.equal(tensor.kind, "weight");
        for (const [dtype, cost] of Object.entries(tensor.cost)) {
            const applied = await gw.precision.apply(model, { "weights": { [tensor.name]: dtype } });
            assert.equal(await lossOf(applied) - before.losses[0], cost, `${tensor.name} in ${dtype}`);
            await applied.dispose();
        }
    }
    // The plan, applied, measures what the suggestion says.
    const applied = await gw.precision.apply(model, suggestion.plan);
    assert.deepEqual(await applied.evaluate(datasetOf()), { "losses": [suggestion.planned.loss], "metrics": suggestion.planned.metrics });
    assert.ok(suggestion.goalMet && suggestion.planned.loss - suggestion.baseline.loss <= 0.001);
    assert.ok(suggestion.planned.fileBytes < suggestion.baseline.fileBytes / 2);
    assert.deepEqual(await model.evaluate(datasetOf()), before);
    // Each tensor's bytes in the file, before and planned, add up to the totals with the rest.
    assert.equal(suggestion.baseline.fileBytes - suggestion.planned.fileBytes, suggestion.tensors.reduce((sum, tensor) => sum + tensor.bytes.before - tensor.bytes.planned, 0));
    assert.ok(suggestion.evaluations >= 1 + suggestion.tensors.reduce((sum, tensor) => sum + Object.keys(tensor.cost).length, 0));
    await applied.dispose();
    await model.dispose();
});

test("what a narrow format cannot hold stays wide: fp8_e4m3 holds from 2^-9 to 448", async () => {
    // A model that passes its first two inputs through: up by 800, then down by 1/800.
    class Scaled extends gw.initializers.Initializer {
        constructor(scale) {
            super();
            this.scale = scale;
        }

        initialize([rows, columns]) {
            return Array.from({ "length": rows * columns }, (_, index) => (Math.floor(index / columns) === index % columns ? this.scale : 0));
        }
    }
    const input = new Input({ "shape": [8] });
    const up = new Dense({ "name": "up", "units": 2, "useBias": false, "kernelInitializer": new Scaled(800) }).connect(input);
    const output = new Dense({ "name": "down", "units": 2, "useBias": false, "kernelInitializer": new Scaled(1 / 800) }).connect(up);
    const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const data = new gw.data.Dataset(async ({ x }) => ({ "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(x.slice(0, 2), [2]) }), { "batch": 32 });
    data.add(...samples);
    const suggestion = await gw.precision.suggest(model, { data, "dtypes": ["float16", "fp8_e4m3"], "goal": { "maxLossRise": 0.001 } });
    const [upKernel, downKernel] = suggestion.tensors;
    // 800 saturates to 448; 1/800 is below fp8_e4m3's smallest value but zero.
    assert.deepEqual([upKernel.largest, downKernel.largest], [800, Math.fround(1 / 800)]);
    assert.ok(upKernel.cost.fp8_e4m3 > 0.01 && downKernel.cost.fp8_e4m3 > 0.01);
    assert.ok(upKernel.cost.float16 <= 0.001 && downKernel.cost.float16 <= 0.001);
    assert.deepEqual(suggestion.plan.weights, { "up/kernel": "float16", "down/kernel": "float16" });
    await model.dispose();
});

test("each kind of goal: a metric's rise, bytes alone, bytes with accuracy, and one that cannot be met", async () => {
    const model = await trainedModel();
    const metric = await gw.precision.suggest(model, { "data": datasetOf(), "goal": { "maxMetricRise": 0.0005, "metric": 0 } });
    assert.ok(metric.goalMet && metric.planned.metrics[0] - metric.baseline.metrics[0] <= 0.0005);
    // Bytes alone: as small as asked, whatever it costs; then with an accuracy goal too, the
    // narrowing stops once it is that small.
    const small = await gw.precision.suggest(model, { "data": datasetOf(), "dtypes": ["float16", "fp8_e4m3", "fp4_e2m1"], "goal": { "maxBytes": 300 } });
    assert.ok(small.goalMet && small.planned.fileBytes <= 300);
    const loose = await gw.precision.suggest(model, { "data": datasetOf(), "goal": { "maxLossRise": 0.01 } });
    const bounded = await gw.precision.suggest(model, { "data": datasetOf(), "goal": { "maxLossRise": 0.01, "maxBytes": 1000 } });
    assert.ok(bounded.goalMet && bounded.planned.fileBytes <= 1000 && bounded.planned.fileBytes > loose.planned.fileBytes);
    // Nothing gets this small: the closest plan, and goalMet false.
    const impossible = await gw.precision.suggest(model, { "data": datasetOf(), "goal": { "maxLossRise": 0, "maxBytes": 10 } });
    assert.equal(impossible.goalMet, false);
    assert.ok(impossible.planned.loss <= impossible.baseline.loss);
    await model.dispose();
});

test("the report: the memory the prediction step plans for one batch, and the planned model's diagnostics", async () => {
    const model = await trainedModel();
    const suggestion = await gw.precision.suggest(model, { "data": datasetOf(), "goal": { "maxLossRise": 0.01 } });
    const saved = internalsOf(model, "test").saved();
    const resource = gw.backend.listResources()[0].id;
    assert.equal(suggestion.baseline.memoryBytes, predictionPeak(saved, resource, {}, 32));
    // Narrowed weights keep their masters, and each step rounds them anew: more memory, not less.
    const applied = await gw.precision.apply(model, suggestion.plan);
    assert.equal(suggestion.planned.memoryBytes, predictionPeak(internalsOf(applied, "test").saved(), resource, {}, 32));
    assert.ok(suggestion.planned.memoryBytes >= suggestion.baseline.memoryBytes);
    assert.deepEqual(suggestion.diagnostics, applied.diagnostics());
    assert.ok(suggestion.diagnostics.some((diagnostic) => diagnostic.code === "master-weights"));
    await applied.dispose();
    await model.dispose();
});

test("options that do not fit are refused", async () => {
    const model = await trainedModel();
    const data = datasetOf();
    const refused = (options, pattern) => assert.rejects(gw.precision.suggest(model, options), pattern);
    await refused({ "goal": { "maxLossRise": 0.1 } }, /"data" needs a gw\.data\.Dataset/);
    await refused({ data }, /"goal" must be an object/);
    await refused({ data, "goal": {} }, /the goal needs "maxLossRise", "maxMetricDrop" or "maxMetricRise"/);
    await refused({ data, "goal": { "maxLossRise": 0.1, "maxMetricDrop": 0.1 } }, /one of .* not "maxLossRise" and "maxMetricDrop"/);
    await refused({ data, "goal": { "maxLossRise": -1 } }, /"maxLossRise" must be a non-negative finite number/);
    await refused({ data, "goal": { "maxMetricDrop": 0.1, "metric": 1 } }, /the index of one of the model's 1 metric/);
    await refused({ data, "goal": { "maxLossRise": 0.1, "metric": 0 } }, /"metric" goes with "maxMetricDrop" or "maxMetricRise"/);
    await refused({ data, "goal": { "maxAccuracyDrop": 0.1 } }, /not "maxAccuracyDrop"/);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "dtypes": ["int8"] }, /"dtypes": "int8" is not a float dtype/);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "minimize": "memory" }, /takes the options "data", "goal", "dtypes" and "resource", not "minimize"/);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "resource": "nowhere" }, /Unknown resource "nowhere"/);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "finetune": true }, /not "finetune"/);
    await model.dispose();
    await refused({ data, "goal": { "maxLossRise": 0.1 } }, /disposed/);
});
