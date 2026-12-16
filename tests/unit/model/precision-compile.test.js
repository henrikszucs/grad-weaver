// The compile option `precision` (src/precision/uniform.js): a model's float dtype, the uniform
// precision plan that gives it to every weight and layer output in float32. A model made with it
// is the model made without it and then given that plan with gw.precision.apply(), bit for bit;
// a layer's own dtype stays; a plan applied later overrides it tensor by tensor, and is not
// narrowed again; a checkpoint loaded with it keeps its masters, optimizer state and counters. In
// float16 and bfloat16, the products of the training step calculate in that dtype, forward and
// backward, as PyTorch's autocast has them.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { INTERNALS } from "../../../src/model/model.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Input, Dense, LayerNormalization, Layer } = gw.layers;
const { HeNormal, Ones } = gw.initializers;

const samples = waveSamples(64, 3);
const datasetOf = () => arrayDataset(samples, { "batch": 16 });

// A layer that chooses float64 for itself: its input, widened, times a weight of its own.
class Wide extends Layer {
    build([shape]) {
        this.scale = this.addVariable("scale", [shape.at(-1)], { "dtype": "float64", "initializer": new Ones() });
    }

    call([x], ops) {
        return ops.mul(ops.cast(x, "float64"), ops.read(this.scale));
    }
}

// A layer that gives its input in float32.
class Narrow extends Layer {
    call([x], ops) {
        return ops.cast(x, "float32");
    }
}

// The model of these tests: two Dense layers around a LayerNormalization, the second in `scores`;
// with `wide`, a Wide layer before it, so that it calculates in float64 too, and a Narrow one after.
function modelOf({ compile, resources, wide = false } = {}) {
    const input = new Input({ "shape": [8] });
    const hidden = new Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
    const layered = new LayerNormalization({ "name": "layered" }).connect(hidden);
    const before = wide ? new Wide({ "name": "wide" }).connect(layered) : layered;
    const scores = new Dense({ "name": "scores", "units": 2, "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(before);
    const output = wide ? new Narrow({ "name": "narrow" }).connect(scores) : scores;
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, compile, "metrics": [new gw.metrics.MeanAbsoluteError()],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
}

// What a model gives: an evaluation and predictions with its weights and with their masters,
// then the losses of two epochs of training and the predictions after them.
async function resultsOf(model) {
    using input = new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);
    const predicted = async (options) => {
        using output = await model.predict(input, options);
        return { "values": Array.from(await output.data()), "dtype": output.dtype };
    };
    const results = { "evaluation": await model.evaluate(datasetOf()), "predictions": await predicted() };
    results.masters = await predicted({ "weights": "master" });
    results.training = (await model.fit(datasetOf(), { "epochs": 2 })).map((log) => log.losses.train[0]);
    results.trained = await predicted();
    return results;
}

// The uniform plan of `dtype` for a model, by hand: every weight and layer output in float32.
function uniformOf(model, dtype) {
    const plan = gw.precision.planOf(model);
    const narrowed = (part) => Object.fromEntries(Object.entries(part).filter(([, each]) => each === "float32").map(([name]) => [name, dtype]));
    return { "weights": narrowed(plan.weights), "activations": narrowed(plan.activations) };
}

// The values of a model file by role and name ("master:hidden/kernel"), as bytes.
function valuesOf(bytes) {
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
    const data = bytes.subarray(12 + length);
    const values = new Map(header.variables.map(({ name, role, offset, byteLength }) => [`${role}:${name}`, Array.from(data.subarray(offset, offset + byteLength))]));
    return { header, values };
}

test("compile.precision is its uniform plan applied by hand, bit for bit: evaluating, predicting, training", async () => {
    for (const precision of ["float16", "bfloat16", new gw.dtypes.Float({ "exponentBits": 4, "mantissaBits": 3 })]) {
        const plain = await modelOf();
        const byHand = await gw.precision.apply(plain, uniformOf(plain, typeof precision === "string" ? precision : precision.name));
        const model = await modelOf({ "compile": { precision } });
        assert.deepEqual(gw.precision.planOf(model), gw.precision.planOf(byHand));
        assert.ok(Object.values(gw.precision.planOf(model).weights).every((dtype) => dtype !== "float32"));
        // Its masters start where the model's without it start: the master pass is the plain
        // model's but for the rounded layer outputs, the same in both.
        assert.deepEqual(await resultsOf(model), await resultsOf(byHand));
        for (const each of [plain, byHand, model]) {
            await each.dispose();
        }
    }
});

test("compile.precision \"float32\" changes nothing; a layer's own dtype stays", async () => {
    const plain = await modelOf();
    const same = await modelOf({ "compile": { "precision": "float32" } });
    assert.deepEqual(await resultsOf(same), await resultsOf(plain));
    const mixed = await modelOf({ "compile": { "precision": "float16" }, "wide": true });
    const plan = gw.precision.planOf(mixed);
    assert.deepEqual(plan.weights, { "hidden/kernel": "float16", "hidden/bias": "float16", "layered/gamma": "float16", "layered/beta": "float16", "wide/scale": "float64", "scores/kernel": "float16", "scores/bias": "float16" });
    assert.deepEqual(plan.activations, { "hidden": "float16", "layered": "float16", "wide": "float64", "scores": "float64", "narrow": "float16" });
    assert.ok((await resultsOf(mixed)).training.every(Number.isFinite));
    for (const each of [plain, same, mixed]) {
        await each.dispose();
    }
});

test("in float16 and bfloat16, every product of the training step calculates in that dtype, forward and backward", async () => {
    for (const precision of ["float16", "bfloat16"]) {
        const model = await modelOf({ "compile": { "precision": precision } });
        const { built } = model[INTERNALS]();
        const products = [...neededNodes(built.train.fetches, built.train.assigns)].filter((node) => node.op === "matmul");
        // Two layers: two products forward, three backward (the first layer's input has no gradient).
        assert.equal(products.length, 5);
        for (const node of products) {
            assert.deepEqual([...node.inputs, node.outputs[0]].map((value) => value.dtype), [precision, precision, precision]);
        }
        assert.ok((await resultsOf(model)).training.every(Number.isFinite));
        await model.dispose();
    }
});

test("a plan applied later overrides compile.precision tensor by tensor, and is not narrowed again", async () => {
    const model = await modelOf({ "compile": { "precision": "float16" } });
    const widened = await gw.precision.apply(model, { "weights": { "hidden/kernel": "float32" }, "activations": { "scores": "float32" } });
    const again = await gw.precision.apply(widened, {});
    for (const each of [widened, again]) {
        const plan = gw.precision.planOf(each);
        assert.deepEqual([plan.weights["hidden/kernel"], plan.weights["hidden/bias"], plan.activations.scores, plan.activations.hidden], ["float32", "float16", "float32", "float16"]);
    }
    // apply() takes it too: the plan's entries win over it.
    const plain = await modelOf();
    const given = await gw.precision.apply(plain, { "weights": { "hidden/kernel": "bfloat16" } }, { "compile": { "precision": "float16" } });
    const plan = gw.precision.planOf(given);
    assert.deepEqual([plan.weights["hidden/kernel"], plan.weights["scores/kernel"], plan.activations.layered], ["bfloat16", "float16", "float16"]);
    for (const each of [model, widened, again, plain, given]) {
        await each.dispose();
    }
});

test("a checkpoint loaded with compile.precision keeps its masters, optimizer state and counters", async () => {
    const model = await modelOf();
    await model.fit(datasetOf(), { "epochs": 2 });
    const checkpoint = await exportBytes(model, { "optimizer": true });
    const loaded = await gw.model.import(checkpoint, { "compile": { "precision": "float16" } });
    assert.ok(Object.values(gw.precision.planOf(loaded).weights).every((dtype) => dtype === "float16"));
    const before = valuesOf(checkpoint);
    const after = valuesOf(await exportBytes(loaded, { "optimizer": true }));
    assert.deepEqual(after.header.training, before.header.training);
    for (const [key, values] of before.values) {
        const [role, name] = key.split(":");
        // The float32 weights are its masters now; the optimizer's state is as it was.
        assert.deepEqual(after.values.get(role === "weight" ? `master:${name}` : key), values, key);
    }
    // A model file with float16 weights loads as it is.
    const plain = await exportBytes(loaded);
    const reloaded = await gw.model.import(plain, { "compile": { "precision": "float16" } });
    assert.deepEqual(gw.precision.planOf(reloaded), gw.precision.planOf(loaded));
    assert.ok((await loaded.fit(datasetOf(), { "epochs": 1 })).every((log) => Number.isFinite(log.losses.train[0])));
    for (const each of [model, loaded, reloaded]) {
        await each.dispose();
    }
});

test("compile.precision on several resources, and the dtypes it refuses", async () => {
    const resources = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    const parallel = await modelOf({ "compile": { "precision": "bfloat16" }, resources });
    assert.ok(Object.values(gw.precision.planOf(parallel).activations).every((dtype) => dtype === "bfloat16"));
    assert.ok((await parallel.fit(datasetOf(), { "epochs": 1 })).every((log) => Number.isFinite(log.losses.train[0])));
    await parallel.dispose();
    for (const resource of resources) {
        await gw.backend.removeResource(resource);
    }
    for (const precision of ["int8", "int4", "bool", "float17", 16, null]) {
        await assert.rejects(modelOf({ "compile": { precision } }), (error) => error instanceof TypeError && /"compile\.precision": .* is not a float dtype\./.test(error.message), String(precision));
    }
    await assert.rejects(modelOf({ "compile": { "precision": "int8" } }), /Weights in "int8" or "int4" are a precision plan's: gw\.precision\.apply\(\)/);
    const plain = await modelOf();
    await assert.rejects(gw.precision.apply(plain, {}, { "compile": { "precision": "int4" } }), /"compile\.precision": .* is not a float dtype\./);
    // Nothing above took the layers of a model that failed: a model is made again.
    await plain.dispose();
});
