// Loss scaling (an optimizer's lossScale, model/build/loss-scale.js), as PyTorch's GradScaler: the
// option checked and saved; nothing built where the training pass calculates in no float16, so
// that the update graph keeps its hash; float16 gradients that underflow without it training with
// it; a step whose gradients hold a value that is not finite changing no weight, optimizer state
// or count of updates, but the batch normalizations' averages, and halving the scale; the scale
// growing after its interval; a power-of-two scale changing nothing in float32; and a checkpoint
// resuming the scale.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { hashGraph } from "../../../src/core/graph/serialize.js";
import { buildModel } from "../../../src/model/build/index.js";
import { openModelFile } from "../../../src/model/file/reader.js";
import { optimizerFromSettings, optimizerSettings } from "../../../src/optimizers/index.js";
import { lossScaling } from "../../../src/optimizers/loss-scale.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Adam, SGD } = gw.optimizers;

// The options of a small regression: 8 inputs, a hidden layer of 16 (with a batch normalization
// where `norm` asks), 2 outputs, the mean squared error times `lossWeight`.
function regression({ optimizer, norm = false, lossWeight = 1 }) {
    const L = gw.layers;
    const input = new L.Input({ "shape": [8], "name": "x" });
    const glorot = (seed) => new gw.initializers.GlorotUniform({ seed });
    let x = new L.Dense({ "units": 16, "name": "hidden", "kernelInitializer": glorot(1) }).connect(input);
    if (norm) {
        x = new L.BatchNormalization({ "name": "norm" }).connect(x);
    }
    x = new L.ReLU({ "name": "relu" }).connect(x);
    const output = new L.Dense({ "units": 2, "name": "out", "kernelInitializer": glorot(2) }).connect(x);
    return { "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError({ "name": "squares" })], "lossWeights": [lossWeight], optimizer };
}

const create = (options, precision = "float16") => gw.model.create({ ...regression(options), ...(precision === "float32" ? {} : { "compile": { precision } }) });
const dataset = (count = 32, batch = 16) => arrayDataset(waveSamples(count), { batch, "shuffle": false });

// What a checkpoint of `model` holds, by key ("optimizer:<name>", ...): number arrays.
async function checkpointOf(model) {
    const file = await openModelFile(await exportBytes(model, { "optimizer": true }));
    const values = new Map();
    await file.read((key, array) => values.set(key, Array.from(array)));
    return values;
}

// The trained weights' masters, by name.
async function mastersOf(model) {
    const weights = await model.getWeights({ "weights": "master" });
    const values = {};
    for (const [name, tensor] of Object.entries(weights)) {
        values[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    return values;
}

test("lossScale is checked, and saved where it is not \"auto\"", () => {
    for (const lossScale of ["static", true, 0, -1, NaN, null, [], { "initial": 0 }, { "growthFactor": 1 }, { "backoffFactor": 1 }, { "growthInterval": 1.5 }, { "start": 2 }]) {
        assert.throws(() => new Adam({ lossScale }), (error) => error instanceof TypeError && /"lossScale/.test(error.message), JSON.stringify(lossScale));
    }
    assert.equal(new Adam().lossScale, "auto");
    assert.equal(optimizerSettings(new Adam()).lossScale, undefined);
    for (const lossScale of ["dynamic", false, 1024, { "initial": 256, "growthInterval": 100 }]) {
        const settings = optimizerSettings(new SGD({ lossScale }));
        assert.deepEqual(settings.lossScale, lossScale);
        assert.deepEqual(optimizerSettings(optimizerFromSettings(JSON.parse(JSON.stringify(settings)))), settings);
    }
    // What each gives a training pass of float16, or of none.
    const of = (options, float16) => lossScaling(new Adam(options).lossScale, float16);
    assert.deepEqual(of({}, true), { "initial": 65536, "growthFactor": 2, "backoffFactor": 0.5, "growthInterval": 2000, "dynamic": true });
    assert.equal(of({}, false), null);
    assert.deepEqual(of({ "lossScale": "dynamic" }, false).initial, 65536);
    assert.deepEqual(of({ "lossScale": 8 }, false), { "initial": 8, "dynamic": false });
    assert.equal(of({ "lossScale": false }, true), null);
    assert.deepEqual(of({ "lossScale": { "initial": 4 } }, false), { "initial": 4, "growthFactor": 2, "backoffFactor": 0.5, "growthInterval": 2000, "dynamic": true });
    // A scale is a float32 variable: one that float32 rounds to 0 or to infinity is refused.
    for (const lossScale of [1e-50, 1e39, { "initial": 1e39 }]) {
        assert.throws(() => new Adam({ lossScale }), /float32's range/, JSON.stringify(lossScale));
    }
});

test("a model that calculates in no float16 builds no loss scaling, and its graph is as it was", async () => {
    // "auto" and false build the same graph, whose hash is that of before loss scaling.
    const hashOf = (optimizer) => {
        const built = buildModel(regression({ optimizer, "norm": true }));
        try {
            return hashGraph(built.graph);
        } finally {
            built.release();
        }
    };
    assert.equal(hashOf(new Adam()), hashOf(new Adam({ "lossScale": false })));
    assert.notEqual(hashOf(new Adam()), hashOf(new Adam({ "lossScale": "dynamic" })));
    // Of float32 and bfloat16 models, no checkpoint holds a scale.
    for (const precision of ["float32", "bfloat16"]) {
        const model = await create({ "optimizer": new Adam() }, precision);
        await model.fit(dataset(), { "epochs": 1 });
        assert.equal([...(await checkpointOf(model)).keys()].some((key) => key.includes("lossScale")), false, precision);
        await model.dispose();
    }
});

test("float16 gradients that underflow without loss scaling train with it", async () => {
    // The loss times 1e-9, with a learning rate as much larger: gradients of about 1e-9, below
    // float16's smallest step (6e-8), which the scale lifts into its range.
    const trained = async (lossScale) => {
        const model = await create({ "optimizer": new SGD({ "learningRate": 1e7, lossScale }), "lossWeight": 1e-9 });
        const before = await mastersOf(model);
        await model.fit(dataset(), { "epochs": 1 });
        const after = await mastersOf(model);
        await model.dispose();
        return { before, after };
    };
    const unscaled = await trained(false);
    assert.deepEqual(unscaled.after["out/kernel"], unscaled.before["out/kernel"], "without a scale, nothing moves");
    const scaled = await trained("auto");
    const moved = scaled.after["out/kernel"].filter((value, index) => value !== scaled.before["out/kernel"][index]);
    assert.ok(moved.length === scaled.before["out/kernel"].length, `with the scale, every weight moves (${moved.length})`);
});

test("a step whose gradients are not finite changes no weight, optimizer state or count, updates the batch normalizations' averages, and halves the scale", async () => {
    // A scale of 2^100 makes the float16 gradients infinite: every step overflows.
    const model = await create({ "optimizer": new Adam({ "lossScale": { "initial": 2 ** 100 } }), "norm": true });
    const before = await mastersOf(model);
    await model.fit(dataset(16, 16), { "epochs": 1 });
    const after = await mastersOf(model);
    for (const name of ["hidden/kernel", "hidden/bias", "out/kernel", "out/bias", "norm/gamma", "norm/beta"]) {
        assertSameValues(after[name], before[name], name);
    }
    assert.notDeepEqual(after["norm/movingMean"], before["norm/movingMean"], "the averages follow the batch");
    const state = await checkpointOf(model);
    assert.deepEqual(state.get("optimizer:optimizer/step"), [0], "Adam counts no update");
    assert.ok(state.get("optimizer:optimizer/hidden/kernel/m").every((value) => value === 0), "Adam's averages stay at zero");
    assert.deepEqual(state.get("optimizer:optimizer/lossScale"), [2 ** 99]);
    assert.deepEqual(state.get("optimizer:optimizer/lossScaleSteps"), [0]);
    // The losses reported are those of the model, not times the scale.
    const { "losses": [loss] } = await model.evaluate(dataset(16, 16));
    assert.ok(loss < 10, String(loss));
    await model.dispose();
});

test("the scale grows by growthFactor after growthInterval steps without an overflow, and a power of two changes nothing in float32", async () => {
    const trained = async (lossScale, steps) => {
        const model = await create({ "optimizer": new Adam({ "learningRate": 0.01, lossScale }) }, "float32");
        await model.fit(dataset(16 * steps, 16), { "epochs": 1 });
        const values = { "masters": await mastersOf(model), "state": await checkpointOf(model) };
        await model.dispose();
        return values;
    };
    const growing = { "initial": 8, "growthFactor": 4, "growthInterval": 3 };
    const three = await trained(growing, 3);
    assert.deepEqual(three.state.get("optimizer:optimizer/lossScale"), [32]);
    assert.deepEqual(three.state.get("optimizer:optimizer/lossScaleSteps"), [0]);
    const four = await trained(growing, 4);
    assert.deepEqual(four.state.get("optimizer:optimizer/lossScale"), [32]);
    assert.deepEqual(four.state.get("optimizer:optimizer/lossScaleSteps"), [1]);
    // Times a power of two and divided by it, every float32 value is exact: the weights are those
    // of no scale, bit for bit; a fixed scale keeps no count.
    const none = await trained(false, 4);
    for (const [name, values] of Object.entries(none.masters)) {
        assertSameValues(four.masters[name], values, name);
    }
    const fixed = await trained(1024, 4);
    assert.deepEqual(fixed.state.get("optimizer:optimizer/lossScale"), [1024]);
    assert.equal(fixed.state.has("optimizer:optimizer/lossScaleSteps"), false);
    for (const [name, values] of Object.entries(none.masters)) {
        assertSameValues(fixed.masters[name], values, name);
    }
});

test("a checkpoint resumes the scale where it stopped", async () => {
    const options = () => ({ "optimizer": new Adam({ "learningRate": 0.01, "lossScale": { "initial": 2 ** 20, "growthInterval": 2 } }), "norm": true });
    const whole = await create(options());
    let checkpoint = null;
    const history = await whole.fit(dataset(64, 16), {
        "epochs": 4,
        "callbacks": { "onEpochEnd": async (epoch) => {
            if (epoch === 1) {
                checkpoint = await exportBytes(whole, { "optimizer": true });
            }
        } }
    });
    const resumed = await gw.model.import(checkpoint);
    assert.deepEqual(await resumed.fit(dataset(64, 16), { "epochs": 2 }), history.slice(2));
    const [wholeState, resumedState] = [await checkpointOf(whole), await checkpointOf(resumed)];
    assert.deepEqual(resumedState.get("optimizer:optimizer/lossScale"), wholeState.get("optimizer:optimizer/lossScale"));
    assert.deepEqual(await mastersOf(resumed), await mastersOf(whole));
    await whole.dispose();
    await resumed.dispose();
});
