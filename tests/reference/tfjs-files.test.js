// TensorFlow.js's layers format both ways, against TensorFlow.js itself: a model TensorFlow.js saves
// (model.json and its weights) imports here and predicts what it predicts there, and a model of
// ours exported as model.json loads in tf.loadLayersModel() and predicts there what predict() does
// here; models of convolutions, normalization, pooling, a recurrent layer and an embedding.
// Skipped where @tensorflow/tfjs is not installed (only the benchmarks and the website's speed demo
// use it): a plain skip.

import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { test } from "node:test";
import gw from "../../src/index.js";

let tf = null;
try {
    tf = createRequire(import.meta.url)("@tensorflow/tfjs");
} catch {
    // Skipped below.
}
const skip = tf === null ? "@tensorflow/tfjs is not installed (npm install --no-save @tensorflow/tfjs)" : false;
const L = gw.layers;

const close = (actual, expected, what) => {
    assert.equal(actual.length, expected.length, what);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) <= 1e-5 * Math.max(1, Math.abs(expected[index])), `${what}: ${value} for ${expected[index]}`));
};

test("a model TensorFlow.js saves imports and predicts as there; one exported here loads there and predicts as here", { skip }, async () => {
    // TensorFlow.js -> here.
    const image = tf.input({ "shape": [6, 6, 2], "name": "image" });
    let x = tf.layers.conv2d({ "filters": 3, "kernelSize": 3, "padding": "same", "activation": "relu", "name": "conv" }).apply(image);
    x = tf.layers.depthwiseConv2d({ "kernelSize": 3, "depthMultiplier": 2, "padding": "same", "name": "depthwise" }).apply(tf.layers.batchNormalization({ "name": "norm" }).apply(x));
    const theirs = tf.model({ "inputs": image, "outputs": tf.layers.dense({ "units": 2, "activation": "softmax", "name": "scores" }).apply(tf.layers.globalAveragePooling2d({ "name": "pool" }).apply(x)) });
    let saved = null;
    await theirs.save(tf.io.withSaveHandler(async (artifacts) => {
        saved = artifacts;
        return { "modelArtifactsInfo": { "dateSaved": new Date(), "modelTopologyType": "JSON" } };
    }));
    const json = new TextEncoder().encode(JSON.stringify({ "format": "layers-model", "modelTopology": saved.modelTopology, "weightsManifest": [{ "paths": ["group1-shard1of1.bin"], "weights": saved.weightSpecs }] }));
    const data = Float32Array.from({ "length": 144 }, (_, index) => Math.sin(index));
    const imported = await gw.model.import(json, { "files": () => new Uint8Array(saved.weightData) });
    const ours = await imported.predict(new gw.data.Tensor(data, [2, 6, 6, 2]));
    close([...await ours.data()], [...await theirs.predict(tf.tensor(data, [2, 6, 6, 2])).data()], "imported from TensorFlow.js");
    await imported.dispose();

    // Here -> TensorFlow.js.
    const tokens = new L.Input({ "shape": [5], "dtype": "int32", "name": "tokens" });
    const embedded = new L.Embedding({ "inputDim": 10, "outputDim": 4, "name": "embed" }).connect(tokens);
    const steps = new L.LSTM({ "units": 3, "returnSequences": true, "name": "lstm" }).connect(new L.LayerNormalization({ "name": "ln" }).connect(embedded));
    const conv = new L.Conv1D({ "filters": 2, "kernelSize": 2, "name": "conv1d" }).connect(steps);
    const model = await gw.model.create({ "inputs": [tokens], "outputs": [new L.Dense({ "units": 2, "name": "out" }).connect(new L.GlobalMaxPooling1D({ "name": "max" }).connect(conv))], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    const files = {};
    await model.export((chunk, file) => {
        files[file] = [...files[file] ?? [], ...chunk];
    }, { "format": "tfjs" });
    assert.deepEqual(Object.keys(files), ["model.json", "group1-shard1of1.bin"]);
    const written = JSON.parse(new TextDecoder().decode(Uint8Array.from(files["model.json"])));
    const loaded = await tf.loadLayersModel(tf.io.fromMemory({ "modelTopology": written.modelTopology, "weightSpecs": written.weightsManifest[0].weights, "weightData": Uint8Array.from(files["group1-shard1of1.bin"]).buffer }));
    const ids = Int32Array.from({ "length": 15 }, (_, index) => (index * 3) % 10);
    const mine = await model.predict(new gw.data.Tensor(ids, [3, 5], { "dtype": "int32" }));
    close([...await loaded.predict(tf.tensor(ids, [3, 5], "int32")).data()], [...await mine.data()], "exported to TensorFlow.js");
    // And back here from what was exported.
    const again = await gw.model.import(Uint8Array.from(files["model.json"]), { "files": () => Uint8Array.from(files["group1-shard1of1.bin"]) });
    const back = await again.predict(new gw.data.Tensor(ids, [3, 5], { "dtype": "int32" }));
    assert.deepEqual([...await back.data()], [...await mine.data()]);
    await Promise.all([model.dispose(), again.dispose()]);
});
