// A model in sections (distribution: "sections", src/model/distribution/sections/): each resource
// holds a part of its layers. The cut changes where an op runs, never what it calculates, so on the
// CPU backends a model in any number of sections gives, bit for bit, what it gives on one resource:
// losses, metrics, predictions and its checkpoint, which holds every weight and the optimizer's
// state. And what it is for: a model larger than the memory of each resource trains on several.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

const { Input, Dense, BatchNormalization, Dropout, Add, Conv2D, Flatten, Reshape, LayerNormalization, MultiHeadAttention } = gw.layers;
const { HeNormal } = gw.initializers;
const { Channel } = gw.backend;

const samples = waveSamples(40);
const seeded = (seed) => ({ "kernelInitializer": new HeNormal({ seed }) });
const dense = (name, units, seed, options = {}) => new Dense({ name, units, ...seeded(seed), ...options });

// Models whose graphs cut in different ways: name -> () => { input, output, options }.
const MODELS = {
    // Assignments of layers, random numbers, a norm over every gradient, a value that skips layers.
    "a chain with normalization, dropout, clipping and a skip": () => {
        const input = new Input({ "name": "in", "shape": [8] });
        const first = dense("first", 16, 1, { "activation": "relu" }).connect(input);
        const normed = new BatchNormalization({ "name": "normed" }).connect(first);
        const dropped = new Dropout({ "name": "dropped", "rate": 0.2, "seed": 3 }).connect(normed);
        const second = dense("second", 16, 2, { "activation": "tanh" }).connect(dropped);
        const joined = new Add({ "name": "joined" }).connect(first, second);
        return { input, "output": dense("scores", 2, 4).connect(joined), "optimizer": () => new gw.optimizers.AdamW({ "learningRate": 0.01, "clipNorm": 0.5 }) };
    },
    // Multiples of the batch dimension inside a layer, between its passes.
    "attention": () => {
        const input = new Input({ "name": "in", "shape": [8] });
        const steps = new Reshape({ "name": "steps", "targetShape": [4, 2] }).connect(input);
        const wide = dense("wide", 8, 1).connect(steps);
        const attended = new MultiHeadAttention({ "name": "attended", "heads": 2, "keyDim": 4 }).connect(wide);
        const normed = new LayerNormalization({ "name": "normed" }).connect(new Add({ "name": "joined" }).connect(wide, attended));
        return { input, "output": dense("scores", 2, 3).connect(new Flatten({ "name": "flat" }).connect(normed)) };
    },
    "convolutions": () => {
        const input = new Input({ "name": "in", "shape": [8] });
        const image = new Reshape({ "name": "image", "targetShape": [4, 2, 1] }).connect(input);
        const first = new Conv2D({ "name": "first", "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu", ...seeded(1) }).connect(image);
        const second = new Conv2D({ "name": "second", "filters": 3, "kernelSize": 2, ...seeded(2) }).connect(first);
        return { input, "output": dense("scores", 2, 3).connect(new Flatten({ "name": "flat" }).connect(second)), "optimizer": () => new gw.optimizers.SGD({ "learningRate": 0.05, "momentum": 0.9 }) };
    },
    // One layer's weights used in two places, which two sections may hold.
    "a shared layer": () => {
        const input = new Input({ "name": "in", "shape": [8] });
        const shared = dense("shared", 8, 1, { "activation": "tanh" });
        const middle = dense("middle", 8, 2).connect(shared.connect(input));
        return { input, "output": dense("scores", 2, 3).connect(shared.share({ "name": "again" }).connect(middle)) };
    }
};

async function modelOf(make, resources, distribution, compile) {
    const { input, output, optimizer = () => new gw.optimizers.Adam({ "learningRate": 0.01 }) } = make();
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, distribution, compile,
        "losses": [new gw.losses.MeanSquaredError({ "name": "squares" })], "metrics": [new gw.metrics.MeanAbsoluteError({ "name": "error" })], "optimizer": optimizer()
    });
}

// Everything a model gives, after two epochs, with a last batch that is smaller than the others.
async function resultsOf(model) {
    const logs = await model.fit(arrayDataset(samples, { "batch": 16 }), { "epochs": 2 });
    const evaluation = await model.evaluate(arrayDataset(samples, { "batch": 16 }));
    using probe = new gw.data.Tensor(samples.slice(0, 3).flatMap((sample) => sample.x), [3, 8]);
    using predicted = await model.predict(probe);
    return { logs, evaluation, "predictions": await predicted.data(), "checkpoint": await exportBytes(model, { "optimizer": true }) };
}

const add = (options) => gw.backend.addResource(options);
const removeAll = async (ids) => {
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
};

// The layers of a model in runs of about equal length, one per resource.
function spread(names, resources) {
    return Object.fromEntries(names.map((name, index) => [name, resources[Math.floor(index * resources.length / names.length)]]));
}

const layerNames = async (make, resource) => {
    const model = await modelOf(make, [resource], "sections");
    const { layers } = model.distribution().resources[0];
    await model.dispose();
    return layers;
};

for (const [name, make] of Object.entries(MODELS)) {
    test(`in sections, ${name} trains, evaluates, predicts and is saved bit for bit as on one resource`, async () => {
        const ids = [await add({ "backend": "js" }), await add({ "backend": "wasm" }), await add({ "backend": "js" })];
        const tensors = gw.memory().tensors;
        const whole = await modelOf(make, [ids[0]]);
        const expected = await resultsOf(whole);
        await whole.dispose();
        const names = await layerNames(make, ids[0]);
        for (const count of [1, 2, 3]) {
            const model = await modelOf(make, ids.slice(0, count), { "mode": "sections", "layers": spread(names, ids.slice(0, count)) });
            assert.deepEqual(model.distribution().resources.map(({ resource }) => resource), ids.slice(0, count));
            assert.deepEqual(await resultsOf(model), expected, `${count} section(s)`);
            await model.dispose();
        }
        // Layers that take turns on two resources: more stages, the same results.
        const turns = await modelOf(make, ids.slice(0, 2), { "mode": "sections", "layers": Object.fromEntries(names.map((layer, index) => [layer, ids[index % 2]])) });
        assert.deepEqual(await resultsOf(turns), expected, "layers in turns");
        await turns.dispose();
        assert.equal(gw.memory().tensors, tensors);
        await removeAll(ids);
    });
}

// Two channels in this process, each delivering to the other on the next turn.
function loopback() {
    const ends = [];
    ends.push(new Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)) }));
    return ends;
}

test("a section on another instance gives the same, and what its stages keep stays there", async () => {
    const make = MODELS["a chain with normalization, dropout, clipping and a skip"];
    const ids = [await add({ "backend": "js" }), await add({ "id": "offered", "backend": "wasm" })];
    const [here, there] = loopback();
    gw.backend.offerResources(there, { "resources": ["offered"] });
    const remote = await add({ "backend": "remote", "options": { "channel": here, "resource": "offered" } });
    const whole = await modelOf(make, [ids[0]]);
    const expected = await resultsOf(whole);
    await whole.dispose();
    const names = await layerNames(make, ids[0]);
    const tensors = gw.memory().tensors;
    // The other instance's section in the middle: its forward pass and its backward pass are two
    // stages, and the second needs what the first computed.
    const layers = Object.fromEntries(names.map((name, index) => [name, index > 0 && index < names.length - 1 ? remote : ids[0]]));
    const model = await modelOf(make, [ids[0], remote], { "mode": "sections", layers });
    assert.deepEqual(await resultsOf(model), expected);
    await model.dispose();
    await new Promise((resolve) => {
        setTimeout(resolve, 20);
    });
    assert.equal(gw.memory().tensors, tensors, "nothing stays behind on either side");
    await removeAll([remote, ...ids]);
});

// A chain of equal layers whose weights, with Adam's two averages, take about 12 * units^2 bytes
// each.
const deep = (units = 128, count = 6) => () => {
    const input = new Input({ "name": "in", "shape": [8] });
    let value = dense("layer0", units, 1, { "activation": "relu" }).connect(input);
    for (let index = 1; index <= count; index++) {
        value = dense(`layer${index}`, units, index + 1, { "activation": "relu" }).connect(value);
    }
    return { input, "output": dense("scores", 2, 20).connect(value) };
};

for (const backend of ["js", "wasm"]) {
    test(`a model larger than the memory of each resource trains on several, within their limits ("${backend}")`, async () => {
        const free = await add({ backend });
        const whole = await modelOf(deep(), [free]);
        const expected = await resultsOf(whole);
        await whole.dispose();
        const sectioned = { "mode": "sections", "batch": 16 };
        const alone = await modelOf(deep(), [free], sectioned);
        const [{ memory }] = alone.distribution().resources;
        await alone.dispose();

        // Each may use half of what the whole takes, and a little more: no one of them can hold it.
        const limit = Math.ceil(memory * 0.6);
        const small = [];
        for (let index = 0; index < 3; index++) {
            small.push(await add({ backend, "memory": limit }));
        }
        await assert.rejects(modelOf(deep(), [small[0]], sectioned), (error) => error.name === "GradWeaverError" && /does not fit/.test(error.message) && error.message.includes(small[0]));
        await assert.rejects(async () => {
            const model = await modelOf(deep(), [small[0]]);
            await model.fit(arrayDataset(samples, { "batch": 16 }), { "epochs": 1 }).finally(() => model.dispose());
        }, (error) => error.name === "OutOfMemoryError" && error.resource === small[0], "without sections the limit holds too");

        const model = await modelOf(deep(), small, sectioned);
        const { mode, resources } = model.distribution();
        assert.equal(mode, "sections");
        assert.ok(resources.length >= 2, "more than one holds it");
        assert.deepEqual(resources.flatMap(({ layers }) => layers), ["layer0", "layer1", "layer2", "layer3", "layer4", "layer5", "layer6", "scores"]);
        let most = 0;
        const logs = await model.fit(arrayDataset(samples, { "batch": 16 }), { "epochs": 2, "callbacks": { "onBatchEnd": () => {
            const { bytes } = gw.memory();
            most = Math.max(most, ...small.map((id) => bytes[id] ?? 0));
        } } });
        assert.deepEqual(logs, expected.logs, "bit for bit the whole model's training");
        assert.ok(most > 0 && most <= limit, `${most} of ${limit} bytes`);
        const evaluation = await model.evaluate(arrayDataset(samples, { "batch": 16 }));
        assert.deepEqual(evaluation, expected.evaluation);
        assert.deepEqual(await exportBytes(model, { "optimizer": true }), expected.checkpoint);
        await model.dispose();

        // The checkpoint of the sections resumes in sections, and on one resource.
        const resumed = [];
        for (const options of [{ "resources": small, "distribution": sectioned }, { "resources": [free] }]) {
            const loaded = await gw.model.import(expected.checkpoint, options);
            resumed.push(await loaded.fit(arrayDataset(samples, { "batch": 16 }), { "epochs": 1 }));
            await loaded.dispose();
        }
        assert.deepEqual(resumed[0], resumed[1]);
        await removeAll([free, ...small]);
    });
}

test("layers given a resource stay there, the others are placed; wrong ones are refused", async () => {
    const ids = [await add({ "backend": "js" }), await add({ "backend": "js" })];
    const model = await modelOf(deep(16, 3), ids, { "mode": "sections", "layers": { "layer0": ids[1], "scores": ids[0] } });
    const { resources } = model.distribution();
    assert.deepEqual(resources.map(({ resource }) => resource), [ids[1], ids[0]]);
    assert.equal(resources[0].layers[0], "layer0");
    assert.equal(resources[1].layers.at(-1), "scores");
    // plan() and diagnostics() are a section's own; the weights are read from whichever has them.
    assert.ok(model.plan(ids[1]).nodes.length > 0 && model.plan(ids[1]).peakMemory > 0);
    assert.ok(Array.isArray(model.diagnostics(ids[0])));
    await model.dispose();
    await assert.rejects(modelOf(deep(16, 3), ids, { "mode": "sections", "layers": { "layer9": ids[0] } }), /layer9/);
    await assert.rejects(modelOf(deep(16, 3), ids, { "mode": "sections", "layers": { "layer0": "elsewhere" } }), /elsewhere/);
    await assert.rejects(modelOf(deep(16, 3), ids, { "mode": "sections", "shares": "equal" }), /shares/);
    await assert.rejects(modelOf(deep(16, 3), ids, { "mode": "sections", "batch": 0 }), /batch/);
    await assert.rejects(modelOf(deep(16, 3), ids, "layers"), /"replicas", "sections" or "auto"/);
    await removeAll(ids);
});

test("a lost section stops the model: its weights went with it", async () => {
    const ids = [await add({ "backend": "js" }), await add({ "backend": "js" })];
    const model = await modelOf(deep(16, 3), ids, { "mode": "sections", "layers": { "layer0": ids[0], "scores": ids[1] } });
    await model.fit(arrayDataset(samples, { "batch": 16 }), { "epochs": 1 });
    await gw.backend.removeResource(ids[1]);
    await assert.rejects(model.evaluate(arrayDataset(samples, { "batch": 16 })), (error) => error.name === "ResourceLostError" && error.resource === ids[1]);
    await model.dispose();
    await gw.backend.removeResource(ids[0]);
});

test("gw.precision.apply() keeps how a model is distributed, or takes it as an option", async () => {
    const ids = [await add({ "backend": "js" }), await add({ "backend": "js" }), await add({ "backend": "js" })];
    const layers = { "layer0": ids[0], "layer1": ids[0], "layer2": ids[1], "layer3": ids[1], "scores": ids[1] };
    const model = await modelOf(deep(16, 3), ids.slice(0, 2), { "mode": "sections", layers });
    const whole = await modelOf(deep(16, 3), [ids[0]]);
    const plan = { "weights": { "layer1/kernel": "int8" } };
    const run = async (given, options) => {
        const applied = await gw.precision.apply(given, plan, options);
        const { mode, resources } = applied.distribution();
        const results = await resultsOf(applied);
        await applied.dispose();
        return { mode, resources, results };
    };
    const expected = await run(whole);
    const kept = await run(model);
    assert.equal(kept.mode, "sections");
    assert.deepEqual(kept.resources.map(({ resource }) => resource), ids.slice(0, 2));
    assert.deepEqual(kept.results, expected.results);
    // On other resources, the layers of those that are gone are placed again.
    const moved = await run(model, { "resources": [ids[0], ids[2]] });
    assert.equal(moved.mode, "sections");
    assert.deepEqual(moved.results, expected.results);
    const shared = await run(model, { "distribution": { "mode": "replicas", "shares": [3, 1] } });
    assert.equal(shared.mode, "replicas");
    assert.deepEqual(shared.resources.map(({ share }) => share), [0.75, 0.25]);
    await assert.rejects(gw.precision.apply(model, plan, { "distribution": { "mode": "replicas", "shares": [1] } }), RangeError);
    await model.dispose();
    await whole.dispose();
    await removeAll(ids);
});

test("a batch larger than the one the sections were planned for says so where it does not fit", async () => {
    const free = await add({ "backend": "js" });
    const planned = { "mode": "sections", "batch": 1 };
    const alone = await modelOf(deep(64, 4), [free], planned);
    const [{ memory }] = alone.distribution().resources;
    await alone.dispose();
    const small = await add({ "backend": "js", "memory": Math.ceil(memory * 1.01) });
    const model = await modelOf(deep(64, 4), [small], planned);
    await model.fit(arrayDataset(samples.slice(0, 4), { "batch": 1 }), { "epochs": 1 });
    await assert.rejects(model.fit(arrayDataset(samples, { "batch": 40 }), { "epochs": 1 }), (error) => error.name === "OutOfMemoryError" && error.resource === small && /divided for batches of 1, and this one has 40/.test(error.message));
    await model.dispose();
    await removeAll([free, small]);
});
