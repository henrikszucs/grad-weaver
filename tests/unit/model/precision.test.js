// gw.precision (src/precision/): the plan a model has, and models made with a plan's dtypes. A plan
// rounds values and changes how an op calculates only for the products of a layer of 16-bit float
// outputs, which calculate in that dtype, so an applied model gives the results of the same model
// with its weights and layer outputs rounded by hand ("fake quantization"), and such products cast
// to 16 bits, bit for bit, in every step: evaluate, predict, training. Also its master pass,
// saving and loading, a plan for weights that are narrow already, int8 and int4 weights (codes with
// a scale per channel, rounded by hand with quantize and dequantize), and the plans and calls that
// are refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Input, Dense, BatchNormalization, LayerNormalization, Layer } = gw.layers;
const { HeNormal, Zeros } = gw.initializers;

const samples = waveSamples(64, 3);
const datasetOf = () => arrayDataset(samples, { "batch": 16 });

const probe = () => new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);

// A matrix rounded to int8 or int4 codes by hand, with a scale per column: the largest magnitude
// in it over the largest code. The gradient passes straight through, as a cast's does.
gw.ops.define({
    "name": "testScaledCodes",
    "inputs": ["x"],
    "attrs": { "dtype": { "type": "dtype" } },
    "args": ["dtype"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { dtype }) => {
        const scale = ops.div(ops.reduceMax(ops.abs(x), [0]), dtype === "int8" ? 127 : 7);
        return ops.dequantize(ops.quantize(x, scale, dtype), scale);
    },
    "grad": (ops, inputs, outputs, [gradient]) => [gradient]
});

// A value rounded to a dtype by hand, as a plan rounds it: a float's cast and back; int8 and int4
// codes with their scales.
function roundedByHand(ops, value, dtype) {
    if (dtype === null) {
        return value;
    }
    return dtype === "int8" || dtype === "int4" ? ops.testScaledCodes(value, dtype) : ops.cast(ops.cast(value, dtype), value.dtype);
}

// A Dense layer with relu whose kernel and output are rounded to a dtype and back, by hand: what a
// plan does to a weight and to a layer's outputs; and with `product`, a 16-bit float its product
// calculates in, as a plan's layer of 16-bit outputs calculates its products (src/precision/edit.js).
class RoundedDense extends Layer {
    constructor({ units, seed, kernel = null, output = null, product = null, relu = true, ...options }) {
        super(options);
        Object.assign(this, { units, seed, "rounding": { kernel, output, product }, relu });
    }

    build([shape]) {
        this.kernel = this.addVariable("kernel", [shape.at(-1), this.units], { "initializer": new HeNormal({ "seed": this.seed }) });
        this.bias = this.addVariable("bias", [this.units], { "initializer": new Zeros() });
    }

    call([x], ops) {
        const kernel = roundedByHand(ops, ops.read(this.kernel), this.rounding.kernel);
        const { product } = this.rounding;
        const made = product === null ? ops.matmul(x, kernel) : ops.cast(ops.matmul(ops.cast(x, product), ops.cast(kernel, product)), x.dtype);
        const output = ops.add(made, ops.read(this.bias));
        return roundedByHand(ops, this.relu ? ops.relu(output) : output, this.rounding.output);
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
    await byHand.importWeights(await exportBytes(model));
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
    // The hidden layer's outputs in float16: its product calculates in float16 too.
    const rounding = { "hidden": { "kernel": "fp8_e4m3", "output": "float16", "product": "float16" }, "scores": { "kernel": "bfloat16", "output": null } };
    const { model, byHand } = await trainedPair(rounding);
    const before = await resultsOf(model, { "train": false });
    const applied = await gw.precision.apply(model, {
        "weights": { "hidden/kernel": "fp8_e4m3", "scores/kernel": "bfloat16" },
        "activations": { "hidden": "float16" }
    });
    assert.deepEqual(gw.precision.planOf(applied).weights["hidden/kernel"], "fp8_e4m3");
    assert.deepEqual(gw.precision.planOf(applied).activations.hidden, "float16");
    // The master pass: the weights unrounded, the layer outputs still rounded, the products in
    // the layers' own dtype.
    const masters = await modelOf({ "hidden": { "output": "float16" } });
    await masters.importWeights(await exportBytes(model));
    assert.deepEqual(await resultsOf(applied, { "weights": "master", "train": false }), await resultsOf(masters, { "train": false }));
    assert.deepEqual(await resultsOf(applied), await resultsOf(byHand));
    // The original has not changed.
    assert.deepEqual(await resultsOf(model, { "train": false }), before);
    assert.notDeepEqual(before.evaluation, (await resultsOf(byHand, { "train": false })).evaluation);
    for (const each of [model, byHand, applied, masters]) {
        await each.dispose();
    }
});

test("an int8 and int4 plan rounds as quantize and dequantize by hand do, bit for bit: evaluating, predicting, training", async () => {
    const { model, byHand } = await trainedPair({ "hidden": { "kernel": "int8" }, "scores": { "kernel": "int4" } });
    const before = await resultsOf(model, { "train": false });
    const applied = await gw.precision.apply(model, { "weights": { "hidden/kernel": "int8", "scores/kernel": "int4" } });
    assert.deepEqual(gw.precision.planOf(applied), {
        ...gw.precision.planOf(model),
        "weights": { ...gw.precision.planOf(model).weights, "hidden/kernel": "int8", "scores/kernel": "int4" }
    });
    // The master pass: the weights unrounded, the model as it was.
    assert.deepEqual(await resultsOf(applied, { "weights": "master", "train": false }), before);
    assert.deepEqual(await resultsOf(applied), await resultsOf(byHand));
    assert.notDeepEqual((await resultsOf(byHand, { "train": false })).evaluation, before.evaluation);
    for (const each of [model, byHand, applied]) {
        await each.dispose();
    }
});

test("an int8 and int4 model saves codes and scales, loads, resumes from a checkpoint, and takes later plans", async () => {
    const { model } = await trainedPair(null);
    const applied = await gw.precision.apply(model, { "weights": { "hidden/kernel": "int4", "scores/kernel": "int8" } });
    await applied.fit(datasetOf(), { "epochs": 1 });
    // The file holds 8 x 16 codes of 4 bits and 16 float32 scales for the hidden layer's kernel.
    const plain = await exportBytes(applied);
    const header = JSON.parse(new TextDecoder().decode(plain.subarray(12, 12 + new DataView(plain.buffer).getUint32(8, true))));
    const stored = (name) => header.variables.filter((entry) => entry.name.startsWith(name)).map((entry) => [entry.name, entry.dtype, entry.byteLength]);
    assert.deepEqual(stored("hidden/kernel"), [["hidden/kernel/codes", "int4", 64], ["hidden/kernel/scale", "float32", 64]]);
    assert.deepEqual(stored("scores/kernel"), [["scores/kernel/codes", "int8", 32], ["scores/kernel/scale", "float32", 8]]);
    // Loaded, it is a quantized export: the same values, and codes that it does not train.
    const loaded = await gw.model.import(plain);
    assert.equal(gw.precision.planOf(loaded).weights["hidden/kernel"], undefined);
    const declared = await resultsOf(applied, { "train": false });
    assert.deepEqual(await resultsOf(loaded, { "train": false }), declared);
    const master = await resultsOf(applied, { "weights": "master", "train": false });
    assert.notDeepEqual(master.predictions, declared.predictions);
    // A later plan: back to float32, the masters' dtype, or narrower.
    const unrounded = await gw.precision.apply(applied, { "weights": { "hidden/kernel": "float32", "scores/kernel": "float32" } });
    assert.deepEqual(await resultsOf(unrounded, { "train": false }), master);
    const narrower = await gw.precision.apply(applied, { "weights": { "scores/kernel": "int4" } });
    assert.deepEqual([gw.precision.planOf(narrower).weights["hidden/kernel"], gw.precision.planOf(narrower).weights["scores/kernel"]], ["int4", "int4"]);
    assert.deepEqual(await resultsOf(narrower, { "weights": "master", "train": false }), master);
    assert.notDeepEqual((await resultsOf(narrower, { "train": false })).predictions, declared.predictions);
    // A checkpoint holds the masters and trains on exactly.
    const resumed = await gw.model.import(await exportBytes(applied, { "optimizer": true }));
    assert.deepEqual(gw.precision.planOf(resumed), gw.precision.planOf(applied));
    assert.deepEqual(await resultsOf(resumed), await resultsOf(applied));
    for (const each of [model, applied, loaded, unrounded, narrower, resumed]) {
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
    const plain = await exportBytes(applied);
    const header = JSON.parse(new TextDecoder().decode(plain.subarray(12, 12 + new DataView(plain.buffer).getUint32(8, true))));
    const kernel = header.variables.find((entry) => entry.name === "hidden/kernel");
    assert.deepEqual([kernel.dtype, kernel.byteLength], ["fp8_e4m3", 128]);
    const loaded = await gw.model.import(plain);
    assert.deepEqual(gw.precision.planOf(loaded), gw.precision.planOf(applied));
    assert.deepEqual(await resultsOf(loaded, { "train": false }), await resultsOf(applied, { "train": false }));
    const resumed = await gw.model.import(await exportBytes(applied, { "optimizer": true }));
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
    await assert.rejects(gw.precision.apply(model, { "weights": { "hidden/kernel": "float7" } }), /not a float dtype/);
    // Integers: int8 and int4, for weights of two dimensions or more.
    await assert.rejects(gw.precision.apply(model, { "weights": { "hidden/kernel": "int16" } }), /weight "hidden\/kernel": "int16" is not a float dtype\. Weights take float dtypes .*, and those of two dimensions or more "int8" and "int4"\./);
    await assert.rejects(gw.precision.apply(model, { "weights": { "hidden/kernel": "uint8" } }), /"uint8" is not a float dtype/);
    await assert.rejects(gw.precision.apply(model, { "weights": { "hidden/bias": "int8" } }), /weight "hidden\/bias": "int8" is for weights of two dimensions or more, with a scale per channel of the last axis, but "hidden\/bias" has shape \[16\]: a bias or a normalization parameter keeps a float dtype\. The weights that take "int8" and "int4": hidden\/kernel, scores\/kernel\./);
    await assert.rejects(gw.precision.apply(model, { "weights": { "layered/gamma": "int4" } }), /"layered\/gamma" has shape \[16\]/);
    await assert.rejects(gw.precision.apply(model, { "activations": { "hidden": "int8" } }), /outputs of layer "hidden": "int8" is not a float dtype\. Layer outputs take float dtypes: .* \("int8" and "int4" are for weights\)\./);
    await assert.rejects(gw.precision.apply(model, { "compute": {} }), /"weights" and "activations", not "compute"/);
    await assert.rejects(gw.precision.apply(model, null), /A precision plan is an object/);
    await assert.rejects(gw.precision.apply(model, {}, { "finetune": true }), /The options of gw\.precision\.apply\(\): there is no option "finetune"\. The options: resources, compile, optimizer, distribution\./);
    await assert.rejects(gw.precision.apply(model, {}, { "optimizer": {} }), /"optimizer" must be an optimizer/);
    await assert.rejects(gw.precision.apply("model", {}), /needs a model/);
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
