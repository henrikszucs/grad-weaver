// A model without losses, which predicts (decision 15 of the model formats plan): what an import of
// an ONNX file, or of a Keras file saved without its compile settings, makes when import() is given
// no losses. buildModel()'s `predictsOnly` (the importers' alone) makes one by layers here; its
// file, a saved form without targets, losses or metrics, imports as it was, and with losses gives
// a model that trains. predict(), export() and the PyTorch export work; fit() and evaluate() say
// what is missing.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { checkCompile, resourcesOf } from "../../../src/model/compile.js";
import { modelFrom } from "../../../src/model/index.js";
import { exportBytes } from "../../helpers/models.js";

const L = gw.layers;

function layersOf() {
    const input = new L.Input({ "shape": [3] });
    const output = new L.Dense({ "units": 2, "name": "scores" }).connect(new L.Dense({ "units": 4, "activation": "relu", "name": "hidden" }).connect(input));
    return { input, output };
}

async function predicting() {
    const { input, output } = layersOf();
    const built = buildModel({ "inputs": [input], "outputs": [output] }, { "predictsOnly": true });
    return modelFrom(built, await resourcesOf(undefined, "a test"), checkCompile(undefined));
}

function dataset() {
    const samples = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor([index, 1, -index], [3]),
        "y": new gw.data.Tensor([1, -1], [2])
    }), { "batch": 2 });
    samples.add(0, 1, 2, 3);
    return samples;
}

async function predicted(model) {
    const x = new gw.data.Tensor([1, 2, 3, -1, 0, 4], [2, 3]);
    const y = await model.predict(x);
    const values = Array.from(await y.data());
    x.dispose();
    y.dispose();
    return values;
}

const headerOf = (bytes) => JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));

test("a model without losses predicts and exports, and fit() and evaluate() name what it lacks", async () => {
    const model = await predicting();
    assert.equal((await predicted(model)).length, 4);
    await assert.rejects(model.fit(dataset()), /fit\(\): this model has no losses: it was imported to predict\. To train or evaluate it, import it with them: gw\.model\.import\(source, \{ losses \}\)/);
    await assert.rejects(model.evaluate(dataset()), /evaluate\(\): this model has no losses/);
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk), { "format": "pytorch" });
    assert.ok(chunks.length > 0, "the PyTorch export works");
    await model.dispose();
});

test("its file has no targets, losses or metrics, and imports as it was, or with losses to train", async () => {
    const model = await predicting();
    const bytes = await exportBytes(model);
    const { model: described } = headerOf(bytes);
    assert.deepEqual([described.targets, described.losses, described.lossWeights, described.metrics.names], [[], [], [], []]);

    const loaded = await gw.model.import(bytes);
    assert.deepEqual(await predicted(loaded), await predicted(model));
    await assert.rejects(loaded.fit(dataset()), /this model has no losses/);
    assert.deepEqual(headerOf(await exportBytes(loaded)).model.losses, [], "saved again as it was");

    const trainable = await gw.model.import(bytes, { "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 }) });
    const before = (await trainable.evaluate(dataset())).losses[0];
    await trainable.fit(dataset(), { "epochs": 5 });
    const after = await trainable.evaluate(dataset());
    assert.ok(after.losses[0] < before, `it trains: ${before} -> ${after.losses[0]}`);
    assert.equal(after.metrics.length, 1);
    assert.equal(headerOf(await exportBytes(trainable)).model.targets.length, 1, "and saves with its targets");

    await assert.rejects(gw.model.import(bytes, { "metrics": [new gw.metrics.MeanAbsoluteError()] }), /this model has no losses, it predicts; "metrics" and "lossWeights" need "losses" too/);
    await Promise.all([model, loaded, trainable].map((each) => each.dispose()));
});

test("a model without losses predicts on several resources, and buildModel() keeps create()'s rules", async () => {
    const model = await predicting();
    const bytes = await exportBytes(model);
    const resources = await Promise.all([0, 1].map(() => gw.backend.addResource({ "backend": "js" })));
    const shared = await gw.model.import(bytes, { resources });
    assert.deepEqual(await predicted(shared), await predicted(model));
    await shared.dispose();
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));

    const { input, output } = layersOf();
    assert.throws(() => buildModel({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()] }, { "predictsOnly": true }), /A model that only predicts has no losses, metrics or loss weights/);
    await assert.rejects(gw.model.create({ "inputs": [input], "outputs": [output], "optimizer": new gw.optimizers.SGD() }), /"losses" must be a non-empty array/, "create() still needs losses");
    await model.dispose();
});
