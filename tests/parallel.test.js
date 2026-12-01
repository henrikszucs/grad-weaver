// A model on several resources (data parallelism, src/model/parallel.js): each batch split into
// shares, a gradient step on every resource, the gradients averaged, the update on the primary,
// and its weights given to the others. On the CPU backends ("js" and "wasm" compute alike, bit for
// bit) the results do not depend on which backend each resource has; against one resource they
// differ only by the order of additions, where nothing depends on the batch as a whole
// (BatchNormalization's statistics are a share's, Dropout's numbers a share's own).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";

const { Input, Dense, BatchNormalization, Dropout } = gw.layers;
const { HeNormal } = gw.initializers;

const samples = Array.from({ "length": 96 }, (_, i) => ({
    "x": Array.from({ "length": 8 }, (__, k) => Math.sin(i * 0.7 + k)),
    "y": [Math.cos(i * 0.3), Math.sin(i * 0.2)]
}));

function datasetOf(batch, data = samples) {
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y, [2]) }), { batch });
    dataset.add(...data);
    return dataset;
}

async function resourcesOf(backends) {
    const resources = [];
    for (const backend of backends) {
        resources.push(await gw.backend.addResource({ backend }));
    }
    return resources;
}

// A small model: Dense layers, with BatchNormalization and Dropout where `layers` says so. The
// layers have names, so that models of them share weights by name (loadWeights()).
function layersOf({ normalize = false, drop = false } = {}) {
    const input = new Input({ "shape": [8] });
    let hidden = new Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
    hidden = normalize ? new BatchNormalization({ "name": "normalized" }).connect(hidden) : hidden;
    hidden = drop ? new Dropout({ "name": "dropped", "rate": 0.2, "seed": 3 }).connect(hidden) : hidden;
    const output = new Dense({ "name": "scores", "units": 2, "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(hidden);
    return { input, output };
}

async function modelOn(resources, layers = {}) {
    const { input, output } = layersOf(layers);
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, "metrics": [new gw.metrics.MeanAbsoluteError()],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
}

// Trains a model on resources of `backends` for some epochs: the losses and metrics of each
// epoch, and an evaluation afterwards.
async function trainOn(backends, { layers = {}, batch = 32, epochs = 3 } = {}) {
    const resources = await resourcesOf(backends);
    const model = await modelOn(resources, layers);
    const logs = await model.fit(datasetOf(batch), { epochs });
    const evaluation = await model.evaluate(datasetOf(batch));
    await model.dispose();
    for (const resource of resources) {
        await gw.backend.removeResource(resource);
    }
    return { "losses": logs.map((log) => log.losses.train[0]), "metrics": logs.map((log) => log.metrics.train[0]), evaluation };
}

const close = (actual, expected, label) => actual.forEach((value, index) => {
    assert.ok(Math.abs(value - expected[index]) <= 1e-6 * Math.abs(expected[index]), `${label} ${index}: ${value} against ${expected[index]}`);
});

test("on two resources a model trains as on one, but for the order of additions", async () => {
    const one = await trainOn(["js"]);
    const two = await trainOn(["js", "js"]);
    close(two.losses, one.losses, "loss");
    close(two.metrics, one.metrics, "metric");
    close(two.evaluation.losses, one.evaluation.losses, "evaluation");
    // Three resources and odd batches: shares of 5, 5 and 4 samples, the last batch of 6.
    close((await trainOn(["js", "js", "js"], { "batch": 14 })).losses, (await trainOn(["js"], { "batch": 14 })).losses, "three resources");
});

test("the backends of the resources do not change the results: \"js\" and \"wasm\" bit for bit, a GPU within its precision", async () => {
    const layers = { "normalize": true, "drop": true };
    const cpu = await trainOn(["js", "js"], { layers });
    assert.deepEqual(await trainOn(["js", "wasm"], { layers }), cpu);
    assert.deepEqual(await trainOn(["wasm", "js"], { layers }), cpu);
    if (await gw.backend.isAvailable("webgpu")) {
        const gpu = await trainOn(["webgpu", "wasm"], { layers });
        gpu.losses.forEach((loss, epoch) => assert.ok(Math.abs(loss - cpu.losses[epoch]) < 1e-4, `epoch ${epoch}: ${loss} against ${cpu.losses[epoch]}`));
    }
});

test("every resource holds the primary's weights: a split evaluation equals one on a single resource", async () => {
    const resources = await resourcesOf(["js", "wasm", "js"]);
    const model = await modelOn(resources, { "normalize": true });
    await model.fit(datasetOf(16), { "epochs": 2 });
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk));
    const [single] = await resourcesOf(["js"]);
    const loaded = await gw.model.load(new Uint8Array(Buffer.concat(chunks)), { "resources": [single] });
    const split = await model.evaluate(datasetOf(16));
    const whole = await loaded.evaluate(datasetOf(16));
    close(split.losses, whole.losses, "loss");
    close(split.metrics, whole.metrics, "metric");
    // loadWeights() reaches every resource too: weights of a fresh model, then the trained ones.
    const fresh = await modelOn([single], { "normalize": true });
    const freshChunks = [];
    await fresh.export((chunk) => freshChunks.push(chunk));
    await model.loadWeights(new Uint8Array(Buffer.concat(freshChunks)));
    close((await model.evaluate(datasetOf(16))).losses, (await fresh.evaluate(datasetOf(16))).losses, "fresh weights");
    await model.loadWeights(new Uint8Array(Buffer.concat(chunks)));
    close((await model.evaluate(datasetOf(16))).losses, whole.losses, "trained weights again");
    for (const each of [model, loaded, fresh]) {
        await each.dispose();
    }
    for (const resource of [...resources, single]) {
        await gw.backend.removeResource(resource);
    }
});

test("batches smaller than the number of resources leave the others out", async () => {
    // Batches of 2 on 3 resources, and a last batch of 1.
    const data = samples.slice(0, 7);
    const resources = await resourcesOf(["js", "js", "js"]);
    const model = await modelOn(resources);
    const logs = await model.fit(datasetOf(2, data), { "epochs": 2 });
    assert.ok(logs.every((log) => Number.isFinite(log.losses.train[0])));
    await model.dispose();
    for (const resource of resources) {
        await gw.backend.removeResource(resource);
    }
});

test("a checkpoint of a model on two resources resumes exactly where it stopped", async () => {
    const layers = { "normalize": true, "drop": true };
    const resources = await resourcesOf(["js", "js"]);
    const model = await modelOn(resources, layers);
    let checkpoint = null;
    const logs = await model.fit(datasetOf(16), {
        "epochs": 2,
        "callbacks": {
            "onEpochEnd": async (epoch) => {
                if (epoch === 0) {
                    const chunks = [];
                    await model.export((chunk) => chunks.push(chunk), { "optimizer": true });
                    checkpoint = new Uint8Array(Buffer.concat(chunks));
                }
            }
        }
    });
    const others = await resourcesOf(["wasm", "js"]);
    const resumed = await gw.model.load(checkpoint, { "resources": others });
    const [again] = await resumed.fit(datasetOf(16), { "epochs": 1 });
    assert.deepEqual(again.losses.train, logs[1].losses.train);
    assert.deepEqual(again.metrics.train, logs[1].metrics.train);
    for (const each of [model, resumed]) {
        await each.dispose();
    }
    for (const resource of [...resources, ...others]) {
        await gw.backend.removeResource(resource);
    }
});

test("a resource removed during training stops fit() with a ResourceLostError that names it; the model goes on without it", async () => {
    const resources = await resourcesOf(["js", "js", "js"]);
    const model = await modelOn(resources, { "normalize": true });
    await assert.rejects(model.fit(datasetOf(16), {
        "epochs": 3,
        "callbacks": { "onEpochEnd": () => gw.backend.removeResource(resources[1]) }
    }), (error) => error instanceof gw.errors.ResourceLostError && error.message.includes(resources[1]));
    // Once removed, the next call leaves it out: the primary holds the weights of the last step
    // that finished, and the model trains on from them as a checkpoint of them does.
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk), { "optimizer": true });
    assert.throws(() => model.plan(resources[1]), /does not run on resource/);
    assert.equal(model.diagnostics(resources[2]).length, 0);
    const resumed = await gw.model.load(new Uint8Array(Buffer.concat(chunks)), { "resources": [resources[0], resources[2]] });
    assert.deepEqual(await model.fit(datasetOf(16), { "epochs": 2 }), await resumed.fit(datasetOf(16), { "epochs": 2 }));
    await resumed.dispose();
    await model.dispose();
    await gw.backend.removeResource(resources[0]);
    await gw.backend.removeResource(resources[2]);
});

test("plan() and diagnostics() describe each resource; a resource named twice is refused", async () => {
    const resources = await resourcesOf(["js", "wasm"]);
    const model = await modelOn(resources);
    await model.fit(datasetOf(32), { "epochs": 1 });
    const [primary, other] = resources.map((resource) => model.plan(resource));
    // The primary's plan is its gradient step on its share; a "wasm" resource has kernels of its own.
    assert.ok(primary.nodes.some((node) => node.kernel.startsWith("js.")));
    assert.ok(other.nodes.some((node) => node.kernel.startsWith("wasm.")));
    assert.deepEqual(model.plan(), primary);
    assert.ok(Array.isArray(model.diagnostics(resources[1])));
    assert.throws(() => model.plan("elsewhere"), /does not run on resource "elsewhere"/);
    await model.dispose();
    const { input, output } = layersOf();
    await assert.rejects(gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resources[0], resources[0]],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam()
    }), /names a resource twice/);
    for (const resource of resources) {
        await gw.backend.removeResource(resource);
    }
});
