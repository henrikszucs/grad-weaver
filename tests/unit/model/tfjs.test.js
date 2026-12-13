// TensorFlow.js's layers format (src/model/tfjs/), without TensorFlow.js: a model exported as
// model.json imports back as the same model, in both shapes of model.json's topology (the
// configuration itself, as TensorFlow.js saves one, and { keras_version, backend, model_config },
// as its converter writes one), its shards given by `files`; a quantized weight read as float32;
// what is refused. tests/reference/tfjs-files.test.js holds the comparisons with TensorFlow.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";

const L = gw.layers;

async function exported(model) {
    const files = {};
    await model.export((chunk, file) => {
        files[file] = [...files[file] ?? [], ...chunk];
    }, { "format": "tfjs" });
    return Object.fromEntries(Object.entries(files).map(([name, bytes]) => [name, Uint8Array.from(bytes)]));
}

test("model.json imports back as the same model, in both shapes of its topology, its shards by `files`", async () => {
    const input = new L.Input({ "shape": [4, 4, 1], "name": "image" });
    const conv = new L.Conv2D({ "filters": 2, "kernelSize": 2, "activation": "relu", "name": "conv" }).connect(input);
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 3, "name": "out" }).connect(new L.Flatten({ "name": "flat" }).connect(conv))], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    const files = await exported(model);
    const json = JSON.parse(new TextDecoder().decode(files["model.json"]));
    assert.equal(json.format, "layers-model");
    assert.deepEqual(json.weightsManifest[0].weights.map(({ name }) => name), ["conv/kernel", "conv/bias", "out/kernel", "out/bias"]);
    const x = new gw.data.Tensor(Float32Array.from({ "length": 32 }, (_, index) => Math.sin(index)), [2, 4, 4, 1]);
    const expected = [...await (await model.predict(x)).data()];
    const converted = { ...json, "modelTopology": { "keras_version": "2.15.0", "backend": "tensorflow", "model_config": json.modelTopology } };
    for (const shape of [json, converted]) {
        const back = await gw.model.import(new TextEncoder().encode(JSON.stringify(shape)), { "files": (name) => files[name] });
        assert.deepEqual([...await (await back.predict(x)).data()], expected);
        await back.dispose();
    }
    await assert.rejects(gw.model.import(files["model.json"]), /weights are in group1-shard1of1\.bin: give \{ files: \(name\) => bytes \}/);
    // A weight quantized to uint8 (code * scale + min) reads as float32.
    const quantized = structuredClone(json);
    const bias = quantized.weightsManifest[0].weights.at(-1);
    bias.quantization = { "dtype": "uint8", "scale": 0.5, "min": -1 };
    const shard = Uint8Array.from([...files["group1-shard1of1.bin"].subarray(0, files["group1-shard1of1.bin"].length - 12), 0, 2, 4]);
    const dequantized = await gw.model.import(new TextEncoder().encode(JSON.stringify(quantized)), { "files": () => shard });
    const weights = await dequantized.getWeights();
    assert.deepEqual([...await weights["out/bias"].data()], [-1, 0, 1]);
    Object.values(weights).forEach((tensor) => tensor.dispose());
    x.dispose();
    await Promise.all([model.dispose(), dequantized.dispose()]);
});

test("a TensorFlow.js export refuses a layer whose weights it keeps in parts, and a model without layers", async () => {
    const input = new L.Input({ "shape": [3, 4], "name": "x" });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.MultiHeadAttention({ "heads": 2, "keyDim": 2, "name": "mha" }).connect(input, input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    await assert.rejects(exported(model), /layer "mha" is a MultiHeadAttention, whose weights this export does not write/);
    await model.dispose();
    await assert.rejects(gw.data.readTensors(new TextEncoder().encode("{\"modelTopology\": {\"class_name\": \"Sequential\"}, \"weightsManifest\": []}")), /reads .* and this is TensorFlow\.js's model\.json/);
});
