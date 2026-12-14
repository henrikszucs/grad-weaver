// A model without losses, which predicts (decision 15 of the model formats plan): what create()
// makes without "losses", and an import of an ONNX file, or of a Keras file saved without its
// compile settings, when import() is given none. buildModel()'s `predictsOnly` (the importers')
// makes one by layers here; its file, a saved form without targets, losses or metrics, imports as
// it was, and with losses gives a model that trains. predict(), export() and the PyTorch export
// work; fit() and evaluate() say what is missing.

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
    await assert.rejects(model.fit(dataset()), /fit\(\): this model has no losses: it only predicts\. To train or evaluate it, create it with "losses" and an "optimizer", or import it with them: gw\.model\.import\(source, \{ losses, optimizer \}\)/);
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
    await model.dispose();
});

test("create() without losses makes a model that only predicts, as the importers' is", async () => {
    const imported = await predicting();
    const { input, output } = layersOf();
    const model = await gw.model.create({ "inputs": [input], "outputs": [output] });
    assert.deepEqual(await predicted(model), await predicted(imported), "the same layers from the same seeds");
    await assert.rejects(model.fit(dataset()), /fit\(\): this model has no losses: it only predicts/);
    await assert.rejects(model.evaluate(dataset()), /evaluate\(\): this model has no losses/);
    const { model: described } = headerOf(await exportBytes(model));
    assert.deepEqual([described.targets, described.losses, described.lossWeights, described.metrics.names], [[], [], [], []], "and its file holds none");

    // Its weights are set and read as any model's, and its file trains once it is given losses.
    const weights = await imported.getWeights();
    await model.setWeights(weights);
    Object.values(weights).forEach((tensor) => tensor.dispose());
    assert.deepEqual(await predicted(model), await predicted(imported));
    const trainable = await gw.model.import(await exportBytes(model), { "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 }) });
    await trainable.fit(dataset(), { "epochs": 1 });
    await Promise.all([model, imported, trainable].map((each) => each.dispose()));
});

test("create() without losses takes no option that only training reads, and no empty list of losses", async () => {
    const options = () => {
        const { input, output } = layersOf();
        return { "inputs": [input], "outputs": [output] };
    };
    await assert.rejects(gw.model.create({ ...options(), "optimizer": new gw.optimizers.SGD() }), /a model without "losses" only predicts, and takes no "optimizer"\. To train it, give it "losses" \(one per output\) and an "optimizer"/);
    await assert.rejects(gw.model.create({ ...options(), "metrics": [new gw.metrics.MeanAbsoluteError()], "sampleWeights": true }), /takes no "metrics", "sampleWeights"/);
    await assert.rejects(gw.model.create({ ...options(), "lossWeights": [1] }), /takes no "lossWeights"/);
    await assert.rejects(gw.model.create({ ...options(), "losses": [] }), /"losses" must be a non-empty array/);
});

test("a created model without losses generates, and predicts on several resources", async () => {
    const tokens = new L.Input({ "shape": [6], "dtype": "int32" });
    const scores = new L.Dense({ "units": 5 }).connect(new L.Embedding({ "inputDim": 5, "outputDim": 4 }).connect(tokens));
    const writer = await gw.model.create({ "inputs": [tokens], "outputs": [scores], "generation": true });
    const written = await writer.generate(new Int32Array([1, 2]), { "length": 3, "temperature": 0 });
    assert.equal(written.length, 3);
    await writer.dispose();

    const resources = await Promise.all([0, 1].map(() => gw.backend.addResource({ "backend": "js" })));
    const { input, output } = layersOf();
    const shared = await gw.model.create({ "inputs": [input], "outputs": [output], resources });
    assert.equal((await predicted(shared)).length, 4);
    await shared.dispose();
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});
