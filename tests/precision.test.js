// gw.precision (src/precision/): the plan a model has, and models made with a plan's dtypes. A plan
// rounds values and never changes how an op calculates, so an applied model gives the results of
// the same model with its weights and layer outputs rounded by hand ("fake quantization"), bit
// for bit, in every step: evaluate, predict, training. Also its master pass, saving and loading,
// a plan for weights that are narrow already, and the plans and calls that are refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";

const { Input, Dense, BatchNormalization, LayerNormalization, Layer } = gw.layers;
const { HeNormal, Zeros } = gw.initializers;

const samples = Array.from({ "length": 64 }, (_, i) => ({
    "x": Array.from({ "length": 8 }, (__, k) => Math.sin(i * 0.7 + k) * 3),
    "y": [Math.cos(i * 0.3), Math.sin(i * 0.2)]
}));

function datasetOf() {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y, [2]) }), { "batch": 16 });
    dataset.add(...samples);
    return dataset;
}

const probe = () => new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);

// A Dense layer with relu whose kernel and output are rounded to a dtype and back, by hand: what a
// plan does to a weight and to a layer's outputs.
class RoundedDense extends Layer {
    constructor({ units, seed, kernel = null, output = null, relu = true, ...options }) {
        super(options);
        Object.assign(this, { units, seed, "rounding": { kernel, output }, relu });
    }

    build([shape]) {
        this.kernel = this.addVariable("kernel", [shape.at(-1), this.units], { "initializer": new HeNormal({ "seed": this.seed }) });
        this.bias = this.addVariable("bias", [this.units], { "initializer": new Zeros() });
    }

    call([x], ops) {
        const round = (value, dtype) => (dtype === null ? value : ops.cast(ops.cast(value, dtype), value.dtype));
        const output = ops.add(ops.matmul(x, round(ops.read(this.kernel), this.rounding.kernel)), ops.read(this.bias));
        return round(this.relu ? ops.relu(output) : output, this.rounding.output);
    }
}

// The model of these tests, of Dense layers, or of RoundedDense layers rounding as `rounding` says:
// { hidden: { kernel, output }, scores: { kernel, output } }.
async function modelOf(rounding = null, { resources } = {}) {
    const input = new Input({ "shape": [8] });
    const dense = (name, units, seed, relu) => (rounding
        ? new RoundedDense({ name, units, seed, relu, ...rounding[name] })
        : new Dense({ name, units, "activation": relu ? "relu" : undefined, "kernelInitializer": new HeNormal({ seed }) }));
    const hidden = dense("hidden", 16, 1, true).connect(input);
    const normalized = new BatchNormalization({ "name": "normalized" }).connect(hidden);
    const layered = new LayerNormalization({ "name": "layered" }).connect(normalized);
    const output = dense("scores", 2, 2, false).connect(layered);
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, "metrics": [new gw.metrics.MeanAbsoluteError()],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
}

async function bytesOf(model, options) {
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk), options);
    return new Uint8Array(Buffer.concat(chunks));
}

// What a model gives: an evaluation, predictions, then the losses of two epochs of training and
// the predictions after them.
async function resultsOf(model, { weights = "declared", train = true } = {}) {
    const evaluation = await model.evaluate(datasetOf(), { weights });
    using input = probe();
    const before = await model.predict(input, { weights });
    const results = { evaluation, "predictions": Array.from(await before.data()), "dtype": before.dtype };
    before.dispose();
    if (train) {
        results.training = (await model.fit(datasetOf(), { "epochs": 2 })).map((log) => log.losses.train[0]);
        const after = await model.predict(input);
        results.trained = Array.from(await after.data());
        after.dispose();
    }
    return results;
}

// A trained model, and a copy of it with the given rounding by hand, with its weights.
async function trainedPair(rounding) {
    const model = await modelOf();
    await model.fit(datasetOf(), { "epochs": 3 });
    const byHand = await modelOf(rounding);
    await byHand.loadWeights(await bytesOf(model));
    return { model, byHand };
}

test("planOf() lists the trained weights and the layers' float outputs with their dtypes", async () => {
    const model = await modelOf();
    assert.deepEqual(gw.precision.planOf(model), {
        "weights": {
            "hidden/kernel": "float32", "hidden/bias": "float32", "normalized/gamma": "float32", "normalized/beta": "float32",
            "layered/gamma": "float32", "layered/beta": "float32", "scores/kernel": "float32", "scores/bias": "float32"
        },
        "activations": { "hidden": "float32", "normalized": "float32", "layered": "float32", "scores": "float32" }
    });
    await model.dispose();
    assert.throws(() => gw.precision.planOf(model), /disposed/);
    assert.throws(() => gw.precision.planOf({}), /needs a model/);
});

test("an applied plan rounds as fake quantization by hand does, bit for bit: evaluating, predicting, training", async () => {
    const rounding = { "hidden": { "kernel": "fp8_e4m3", "output": "float16" }, "scores": { "kernel": "bfloat16", "output": null } };
    const { model, byHand } = await trainedPair(rounding);
    const before = await resultsOf(model, { "train": false });
    const applied = await gw.precision.apply(model, {
        "weights": { "hidden/kernel": "fp8_e4m3", "scores/kernel": "bfloat16" },
        "activations": { "hidden": "float16" }
    });
    assert.deepEqual(gw.precision.planOf(applied).weights["hidden/kernel"], "fp8_e4m3");
    assert.deepEqual(gw.precision.planOf(applied).activations.hidden, "float16");
    // The master pass: the weights unrounded, the layer outputs still rounded.
    const masters = await modelOf({ "hidden": { "output": "float16" } });
    await masters.loadWeights(await bytesOf(model));
    assert.deepEqual(await resultsOf(applied, { "weights": "master", "train": false }), await resultsOf(masters, { "train": false }));
    assert.deepEqual(await resultsOf(applied), await resultsOf(byHand));
    // The original has not changed.
    assert.deepEqual(await resultsOf(model, { "train": false }), before);
    assert.notDeepEqual(before.evaluation, (await resultsOf(byHand, { "train": false })).evaluation);
    for (const each of [model, byHand, applied, masters]) {
        await each.dispose();
    }
});

test("normalization parameters and the model's outputs can be narrowed too; an empty plan changes nothing", async () => {
    const { model } = await trainedPair(null);
    const same = await gw.precision.apply(model, {});
    assert.deepEqual(await resultsOf(same, { "train": false }), await resultsOf(model, { "train": false }));
    const narrowed = await gw.precision.apply(model, {
        "weights": { "normalized/gamma": "float16", "layered/gamma": "fp8_e5m2", "layered/beta": "bfloat16" },
        "activations": { "normalized": "fp8_e4m3", "scores": "float16" }
    });
    const results = await resultsOf(narrowed);
    // predict() gives what the model outputs: float16 now.
    assert.equal(results.dtype, "float16");
    assert.ok(results.training.every(Number.isFinite));
    assert.notDeepEqual(results.evaluation, (await resultsOf(model, { "train": false })).evaluation);
    for (const each of [model, same, narrowed]) {
        await each.dispose();
    }
});

test("an applied model saves narrow weights, loads, and resumes from a checkpoint exactly", async () => {
    const { model } = await trainedPair(null);
    const applied = await gw.precision.apply(model, { "weights": { "hidden/kernel": "fp8_e4m3" }, "activations": { "hidden": "bfloat16" } });
    await applied.fit(datasetOf(), { "epochs": 1 });
    // The file holds the kernel in 8 bits: 128 bytes for 8 x 16 values, a quarter of float32's.
    const plain = await bytesOf(applied);
    const header = JSON.parse(new TextDecoder().decode(plain.subarray(12, 12 + new DataView(plain.buffer).getUint32(8, true))));
    const kernel = header.variables.find((entry) => entry.name === "hidden/kernel");
    assert.deepEqual([kernel.dtype, kernel.byteLength], ["fp8_e4m3", 128]);
    const loaded = await gw.model.load(plain);
    assert.deepEqual(gw.precision.planOf(loaded), gw.precision.planOf(applied));
    assert.deepEqual(await resultsOf(loaded, { "train": false }), await resultsOf(applied, { "train": false }));
    const resumed = await gw.model.load(await bytesOf(applied, { "optimizer": true }));
    assert.deepEqual(await resultsOf(resumed), await resultsOf(applied));
    for (const each of [model, applied, loaded, resumed]) {
        await each.dispose();
    }
});

test("a plan for weights that are narrow already: narrower, wider, or back to their masters", async () => {
    // A layer of its own with a float16 kernel, kept in a float32 master.
    class Half extends Layer {
        build([shape]) {
            this.kernel = this.addVariable("kernel", [shape.at(-1), 2], { "dtype": "float16", "initializer": new HeNormal({ "seed": 3 }) });
        }

        call([x], ops) {
            return ops.matmul(x, ops.read(this.kernel));
        }
    }
    const input = new Input({ "shape": [8] });
    const model = await gw.model.create({
        "inputs": [input], "outputs": [new Half({ "name": "half" }).connect(input)],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    await model.fit(datasetOf(), { "epochs": 2 });
    assert.equal(gw.precision.planOf(model).weights["half/kernel"], "float16");
    const master = await resultsOf(model, { "weights": "master", "train": false });
    const unrounded = await gw.precision.apply(model, { "weights": { "half/kernel": "float32" } });
    assert.deepEqual(await resultsOf(unrounded, { "train": false }), master);
    const narrower = await gw.precision.apply(model, { "weights": { "half/kernel": "fp8_e5m2" } });
    assert.deepEqual(await resultsOf(narrower, { "weights": "master", "train": false }), master);
    assert.notDeepEqual((await resultsOf(narrower, { "train": false })).predictions, master.predictions);
    for (const each of [model, unrounded, narrower]) {
        await each.dispose();
    }
});

test("on several resources, and plans or calls that do not fit are refused with what fits", async () => {
    const resources = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    const model = await modelOf(null, { resources });
    const applied = await gw.precision.apply(model, { "weights": { "hidden/kernel": "float16" } });
    assert.ok(applied.diagnostics(resources[1]) !== undefined);
    assert.deepEqual((await resultsOf(applied)).training.length, 2);
    await assert.rejects(gw.precision.apply(model, { "weights": { "hidden/kernal": "float16" } }), /names weight "hidden\/kernal", which this model does not have\. Its weights: hidden\/kernel, hidden\/bias/);
    await assert.rejects(gw.precision.apply(model, { "activations": { "nowhere": "float16" } }), /layer with float outputs "nowhere"/);
    await assert.rejects(gw.precision.apply(model, { "weights": { "hidden/kernel": "int8" } }), /not a float dtype/);
    await assert.rejects(gw.precision.apply(model, { "weights": { "hidden/kernel": "float7" } }), /not a float dtype/);
    await assert.rejects(gw.precision.apply(model, { "compute": {} }), /"weights" and "activations", not "compute"/);
    await assert.rejects(gw.precision.apply(model, null), /A precision plan is an object/);
    await assert.rejects(gw.precision.apply(model, {}, { "finetune": true }), /takes the options "resources", "compile" and "optimizer", not "finetune"/);
    await assert.rejects(gw.precision.apply(model, {}, { "optimizer": {} }), /"optimizer" must be an optimizer/);
    await assert.rejects(gw.precision.apply("model", {}), /needs a model/);
    await assert.rejects(gw.precision.suggest(model, {}), /gw\.precision\.suggest\(\) is not implemented yet/);
    // A plan with the dtypes of gw.dtypes objects.
    const custom = await gw.precision.apply(model, { "weights": { "scores/kernel": new gw.dtypes.Float({ "exponentBits": 3, "mantissaBits": 2 }) } }, { "resources": [resources[0]] });
    assert.equal(gw.precision.planOf(custom).weights["scores/kernel"], "float6_e3m2");
    await model.dispose();
    await assert.rejects(gw.precision.apply(model, {}), /disposed/);
    for (const each of [applied, custom]) {
        await each.dispose();
    }
    for (const resource of resources) {
        await gw.backend.removeResource(resource);
    }
});
