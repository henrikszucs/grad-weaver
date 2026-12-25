// Loss scaling (model/build/loss-scale.js) wherever a model trains: on two resources, where the
// primary checks the averaged gradients and a replica's residuals of float16 gradients keep no
// infinity; with accumulation, where a group's mean is checked once; with phases, each of which
// keeps its own scale; in sections, bit for bit as on one resource; and in rounds, which refuse it
// by name, while replicas in rounds by default divide every batch instead.
//
// A first scale of 2^100 makes every float16 gradient infinite, so that the first step is skipped
// for certain, and a backoffFactor of 2^-90 brings it to 1,024, at which the model trains: from
// there on it trains bit for bit as a model with a fixed scale of 1,024 does from its second batch.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { openModelFile } from "../../../src/model/file/reader.js";
import { CPU } from "../../helpers/helpers.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";
import { samples as phaseSamples, sgd, twoNetworks, weightsOf } from "../../helpers/phased-models.js";

const L = gw.layers;
const SKIPPING = { "initial": 2 ** 100, "backoffFactor": 2 ** -90 };
const SAMPLES = waveSamples(96);

// A regression in float16 (a precision plan): its layers named, so that two models' graphs and
// checkpoints compare.
function create(optimizer, more = {}) {
    const input = new L.Input({ "shape": [8], "name": "in" });
    const glorot = (seed) => new gw.initializers.GlorotUniform({ seed });
    const first = new L.Dense({ "units": 16, "activation": "tanh", "name": "first", "kernelInitializer": glorot(1) }).connect(input);
    const second = new L.Dense({ "units": 16, "activation": "tanh", "name": "second", "kernelInitializer": glorot(2) }).connect(first);
    const output = new L.Dense({ "units": 2, "name": "scores", "kernelInitializer": glorot(3) }).connect(second);
    return gw.model.create({
        "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError({ "name": "squares" })],
        optimizer, "compile": { "precision": "float16" }, ...more
    });
}

// The batches of 16 samples from `from` (a batch's number) on, in order.
const batches = (from, count = SAMPLES.length / 16 - from) => arrayDataset(SAMPLES.slice(from * 16, (from + count) * 16), { "batch": 16, "shuffle": false });

// What a checkpoint of `model` holds, by name: number arrays.
async function stateOf(model) {
    const file = await openModelFile(await exportBytes(model, { "optimizer": true }));
    const values = new Map();
    await file.read((key, array) => values.set(key.slice(key.indexOf(":") + 1), Array.from(array)));
    return values;
}

// The masters of a model's weights, by name.
async function mastersOf(model) {
    const tensors = await model.getWeights({ "weights": "master" });
    const values = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        values[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    return values;
}

const adam = (lossScale, more = {}) => new gw.optimizers.Adam({ "learningRate": 0.01, lossScale, ...more });
const addResources = async (count) => Promise.all(Array.from({ "length": count }, () => gw.backend.addResource({ "backend": CPU.name })));
const removeResources = (ids) => Promise.all(ids.map((id) => gw.backend.removeResource(id)));

test("on two resources a step that overflows is skipped on the primary and the replica alike, and float16 gradients leave no infinity in the residuals", async () => {
    const ids = await addResources(2);
    for (const distribution of [{ "mode": "replicas", "shares": "equal" }, { "mode": "replicas", "shares": "equal", "gradientDType": "float16" }]) {
        const skipping = await create(adam(SKIPPING), { "resources": ids, distribution });
        await skipping.fit(batches(0), { "epochs": 1 });
        const fixed = await create(adam(1024), { "resources": ids, distribution });
        await fixed.fit(batches(1), { "epochs": 1 });
        assert.deepEqual(await mastersOf(skipping), await mastersOf(fixed), JSON.stringify(distribution));
        const state = await stateOf(skipping);
        assert.deepEqual(state.get("optimizer/lossScale"), [1024]);
        assert.deepEqual(state.get("optimizer/lossScaleSteps"), [SAMPLES.length / 16 - 1]);
        await skipping.dispose();
        await fixed.dispose();
    }
    await removeResources(ids);
});

test("with accumulation, the mean of a group's gradients is checked once, and the scale changes once a group", async () => {
    const skipping = await create(adam(SKIPPING, { "accumulationSteps": 2 }));
    await skipping.fit(batches(0), { "epochs": 1 });
    const fixed = await create(adam(1024, { "accumulationSteps": 2 }));
    await fixed.fit(batches(2), { "epochs": 1 });
    assert.deepEqual(await mastersOf(skipping), await mastersOf(fixed));
    const state = await stateOf(skipping);
    assert.deepEqual(state.get("optimizer/lossScale"), [1024]);
    assert.deepEqual(state.get("optimizer/lossScaleSteps"), [SAMPLES.length / 32 - 1]);
    assert.deepEqual(state.get("optimizer/step"), [SAMPLES.length / 32 - 1], "Adam counts the updates made");
    await skipping.dispose();
    await fixed.dispose();
});

test("each phase's optimizer keeps a scale of its own, and skips its own step", async () => {
    const model = await gw.model.create(twoNetworks([sgd({ "lossScale": SKIPPING }), sgd({ "lossScale": 8 })], { "compile": { "precision": "float16" } }));
    const [a, b] = [await weightsOf(model, "a", { "weights": "master" }), await weightsOf(model, "b/", { "weights": "master" })];
    await model.fit(phaseSamples({ "count": 4, "batch": 4 }), { "epochs": 1 });
    assert.deepEqual(await weightsOf(model, "a", { "weights": "master" }), a, "the first phase skipped its step");
    assert.notDeepEqual(await weightsOf(model, "b/", { "weights": "master" }), b, "the second did not");
    const state = await stateOf(model);
    assert.deepEqual(state.get("optimizer/phase:first/lossScale"), [1024]);
    assert.deepEqual(state.get("optimizer/phase:first/lossScaleSteps"), [0]);
    assert.deepEqual(state.get("optimizer/phase:second/lossScale"), [8]);
    assert.equal(state.has("optimizer/phase:second/lossScaleSteps"), false, "a fixed scale keeps no count");
    await model.dispose();
});

test("in sections a model scales, skips and grows its scale bit for bit as on one resource; in parts, its scale goes as on one resource", async () => {
    const ids = await addResources(2);
    const optimizer = () => adam({ ...SKIPPING, "growthInterval": 2 });
    const resultsOf = async (model) => {
        const logs = await model.fit(batches(0), { "epochs": 2 });
        return { logs, "masters": await mastersOf(model), "state": Object.fromEntries(await stateOf(model)) };
    };
    const whole = await create(optimizer(), { "resources": [ids[0]] });
    const expected = await resultsOf(whole);
    await whole.dispose();
    assert.deepEqual(expected.state["optimizer/lossScale"], [1024 * 2 ** 5], "skipped once, then grown every 2 of the 11 steps that followed");
    const layers = { "first": ids[0], "second": ids[1], "scores": ids[1] };
    const sectioned = await create(optimizer(), { "resources": ids, "distribution": { "mode": "sections", layers } });
    assert.deepEqual(await resultsOf(sectioned), expected);
    await sectioned.dispose();
    // Batches cut into parts add their gradients up in another order: the same scale, close weights.
    const parts = await create(optimizer(), { "resources": ids, "distribution": { "mode": "sections", layers, "microbatches": 2 } });
    const inParts = await resultsOf(parts);
    assert.deepEqual(inParts.state["optimizer/lossScale"], expected.state["optimizer/lossScale"]);
    assert.deepEqual(inParts.state["optimizer/lossScaleSteps"], expected.state["optimizer/lossScaleSteps"]);
    for (const [name, values] of Object.entries(expected.masters)) {
        values.forEach((value, index) => assert.ok(Math.abs(inParts.masters[name][index] - value) < 1e-3, `${name}[${index}]: ${inParts.masters[name][index]} and ${value}`));
    }
    await parts.dispose();
    await removeResources(ids);
});

test("rounds refuse loss scaling by name, and replicas in rounds by default divide every batch where the optimizer scales", async () => {
    const ids = await addResources(2);
    await assert.rejects(create(adam("auto"), { "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 2 } }), /cannot scale its losses yet: give its optimizer "lossScale": false, or divide every batch/);
    // What each model does: rounds report the batches of a round, a divided batch none.
    const roundsOf = async (made) => {
        await made.fit(batches(0, 4), { "epochs": 1 });
        const work = made.distribution().resources;
        await made.dispose();
        return work.every((each) => each.syncEvery !== undefined);
    };
    assert.equal(await roundsOf(await create(adam("auto"), { "resources": ids, "distribution": "replicas" })), false, "float16, scaled");
    assert.equal(await roundsOf(await create(adam(false), { "resources": ids, "distribution": "replicas" })), true, "float16 without a scale");
    // An imported model whose file scales: built again with the split step.
    const source = await create(adam("auto"), { "resources": [ids[0]] });
    const file = await exportBytes(source, { "optimizer": true });
    await source.dispose();
    assert.equal(await roundsOf(await gw.model.import(file, { "resources": ids, "distribution": "replicas" })), false, "imported");
    await removeResources(ids);
});
