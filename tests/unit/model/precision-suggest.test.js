// gw.precision.suggest() (src/precision/suggest.js): the plan whose weights take the fewest
// bytes in a file and that keeps to a goal, from measurements on data. Its probe measures what an
// applied plan gives, bit for bit on the CPU, so every cost it reports is the applied model's; it
// keeps wide what does not fit a narrow format, keeps to each kind of goal, reports the memory the
// prediction step plans, and refuses options that do not fit. With int8 and int4 (codes with a
// scale per channel), the bytes count the scales, and one large value per channel keeps int8.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { internalsOf, predictionPeak } from "../../../src/precision/model.js";
import { CPU } from "../../helpers/helpers.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Input, Dense, LayerNormalization } = gw.layers;
const { HeNormal } = gw.initializers;

const samples = waveSamples(96);
const datasetOf = () => arrayDataset(samples, { "batch": 32 });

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

// The variables of a model file's header: name -> its bytes.
function fileEntries(bytes) {
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));
    return new Map(header.variables.map((entry) => [entry.name, entry.byteLength]));
}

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

test("int8 and int4: every cost is the applied plan's, bit for bit, and a weight's bytes are its codes' and its scales'", async () => {
    const model = await trainedModel();
    const before = await lossOf(model);
    const suggestion = await gw.precision.suggest(model, { "data": datasetOf(), "dtypes": ["float16", "int8", "int4"], "goal": { "maxLossRise": 0.01 } });
    // The kernels try int8 and int4; the vectors float16 alone. Bytes: float32 values, or codes of
    // 8 or 4 bits and a float32 scale per channel.
    const tried = Object.fromEntries(suggestion.tensors.map((tensor) => [tensor.name, Object.keys(tensor.cost)]));
    assert.deepEqual(tried, {
        "hidden/kernel": ["float16", "int8", "int4"], "hidden/bias": ["float16"], "layered/gamma": ["float16"], "layered/beta": ["float16"],
        "scores/kernel": ["float16", "int8", "int4"], "scores/bias": ["float16"]
    });
    const bytes = { "hidden/kernel": { "float32": 512, "float16": 256, "int8": 128 + 64, "int4": 64 + 64 }, "scores/kernel": { "float32": 128, "float16": 64, "int8": 32 + 8, "int4": 16 + 8 } };
    for (const tensor of suggestion.tensors) {
        if (bytes[tensor.name] !== undefined) {
            assert.deepEqual(tensor.bytes, { "before": bytes[tensor.name].float32, "planned": bytes[tensor.name][tensor.planned] }, tensor.name);
        }
        for (const [dtype, cost] of Object.entries(tensor.cost)) {
            const applied = await gw.precision.apply(model, { "weights": { [tensor.name]: dtype } });
            assert.equal(await lossOf(applied) - before, cost, `${tensor.name} in ${dtype}`);
            await applied.dispose();
        }
    }
    assert.ok(Object.values(suggestion.plan.weights).some((dtype) => dtype === "int8" || dtype === "int4"));
    // The plan, applied, measures what the suggestion says, and its file holds the bytes it counts.
    const applied = await gw.precision.apply(model, suggestion.plan);
    assert.deepEqual(await applied.evaluate(datasetOf()), { "losses": [suggestion.planned.loss], "metrics": suggestion.planned.metrics });
    const entries = fileEntries(await exportBytes(applied));
    for (const tensor of suggestion.tensors) {
        const stored = [...entries].filter(([name]) => name === tensor.name || name.startsWith(`${tensor.name}/`));
        assert.equal(stored.reduce((sum, [, byteLength]) => sum + byteLength, 0), tensor.bytes.planned, tensor.name);
    }
    // A model with an int8 weight already: it stays as it is, and its bytes count its scales.
    const again = await gw.precision.suggest(applied, { "data": datasetOf(), "dtypes": ["float16", "int8", "int4"], "goal": { "maxLossRise": 0.01 } });
    assert.equal(again.baseline.fileBytes, suggestion.planned.fileBytes);
    const scaled = Object.entries(suggestion.plan.weights).filter(([, dtype]) => dtype === "int8" || dtype === "int4").map(([name]) => name);
    assert.ok(again.tensors.every((tensor) => !scaled.includes(tensor.name)));
    await applied.dispose();
    await model.dispose();
});

test("a weight with one large value per channel stays int8, where int4 would cost too much", async () => {
    // Inputs 0 to 6 pass to two outputs through weights from 0.3 to 0.6; input 7, which is 0 in
    // the data, has a weight of `largest` in each channel: with 8, the scale of int4 is 8 / 7, and
    // every other weight rounds to 0 or 8 / 7; int8's is 8 / 127.
    class Weights extends gw.initializers.Initializer {
        constructor(largest) {
            super();
            this.largest = largest;
        }

        initialize([rows, columns]) {
            return Array.from({ "length": rows * columns }, (_, index) => (index >= (rows - 1) * columns ? this.largest : 0.3 + 0.05 * (index % 7)));
        }
    }
    const suggested = async (largest) => {
        const input = new Input({ "shape": [8] });
        const initializer = new Weights(largest);
        const output = new Dense({ "name": "wide", "units": 2, "useBias": false, "kernelInitializer": initializer }).connect(input);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
        const kernel = initializer.initialize([8, 2]);
        const data = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y, [2]) }), { "batch": 32 });
        data.add(...samples.map(({ x }) => {
            const inputs = [...x.slice(0, 7), 0];
            return { "x": inputs, "y": [0, 1].map((column) => inputs.reduce((sum, value, row) => sum + value * kernel[row * 2 + column], 0)) };
        }));
        const suggestion = await gw.precision.suggest(model, { data, "dtypes": ["int8", "int4"], "goal": { "maxLossRise": 0.01 } });
        await model.dispose();
        return suggestion;
    };
    const outlier = await suggested(8);
    const [kernel] = outlier.tensors;
    assert.equal(kernel.largest, 8);
    assert.ok(kernel.cost.int8 <= 0.01 && kernel.cost.int4 > 0.01, JSON.stringify(kernel.cost));
    assert.deepEqual(outlier.plan.weights, { "wide/kernel": "int8" });
    // Without it, the largest weight is 0.6, and int4 is close enough.
    const even = await suggested(0.6);
    assert.deepEqual(even.plan.weights, { "wide/kernel": "int4" });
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

test("a metric's drop: a classifier keeps its accuracy, in fewer bytes", async () => {
    const input = new Input({ "shape": [8] });
    const hidden = new Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 3 }) }).connect(input);
    const output = new Dense({ "name": "scores", "units": 2, "kernelInitializer": new HeNormal({ "seed": 4 }) }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "metrics": [new gw.metrics.CategoricalAccuracy()],
        "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    // Two classes: whether the second target of a sample is positive.
    const classes = samples.map(({ x, y }) => ({ x, "y": y[1] > 0 ? [0, 1] : [1, 0] }));
    const data = () => arrayDataset(classes, { "batch": 32 });
    await model.fit(data(), { "epochs": 10 });
    const suggestion = await gw.precision.suggest(model, { "data": data(), "dtypes": ["float16", "fp8_e4m3", "fp4_e2m1"], "goal": { "maxMetricDrop": 0 } });
    assert.ok(suggestion.goalMet && suggestion.planned.metrics[0] >= suggestion.baseline.metrics[0]);
    assert.ok(suggestion.planned.fileBytes < suggestion.baseline.fileBytes);
    await model.dispose();
});

test("on another resource: the same costs on another CPU resource; no memory on another instance's", async () => {
    const model = await trainedModel();
    const goal = { "maxLossRise": 0.01 };
    // What does not depend on where it was measured.
    const results = ({ plan, tensors, baseline, planned }) => ({ plan, tensors, "baseline": { ...baseline, "memoryBytes": null }, "planned": { ...planned, "memoryBytes": null } });
    const here = await gw.precision.suggest(model, { "data": datasetOf(), goal });
    const cpu = await gw.backend.addResource({ "backend": CPU.name });
    const there = await gw.precision.suggest(model, { "data": datasetOf(), goal, "resource": cpu });
    assert.deepEqual(results(there), results(here));
    assert.equal(there.baseline.memoryBytes, here.baseline.memoryBytes);
    // The same resource offered by another instance (this one, over a loopback channel): its
    // steps compile there, so the memory they plan is not known here.
    const ends = [];
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)) }));
    gw.backend.offerResources(ends[1], { "resources": [cpu] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": cpu } });
    const far = await gw.precision.suggest(model, { "data": datasetOf(), goal, "resource": remote });
    assert.deepEqual(results(far), results(here));
    assert.equal(far.baseline.memoryBytes, null);
    assert.equal(far.planned.memoryBytes, null);
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(cpu);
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
    await refused({ data, "goal": { "maxAccuracyDrop": 0.1 } }, /"goal": there is no option "maxAccuracyDrop"\. The options: maxLossRise, maxMetricDrop, maxMetricRise, metric, maxBytes\./);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "dtypes": ["uint8"] }, /"dtypes": "uint8" is not a float dtype\. Weights take float dtypes .*, and those of two dimensions or more "int8" and "int4"\./);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "dtypes": [] }, /"dtypes" must be a non-empty array of dtypes: floats, "int8" and "int4"/);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "minimize": "memory" }, /The options of gw\.precision\.suggest\(\): there is no option "minimize"\. The options: data, goal, dtypes, resource\./);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "resource": "nowhere" }, /Unknown resource "nowhere"/);
    await refused({ data, "goal": { "maxLossRise": 0.1 }, "finetune": true }, /there is no option "finetune"/);
    await model.dispose();
    await refused({ data, "goal": { "maxLossRise": 0.1 } }, /disposed/);
});
