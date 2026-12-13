// gw.model.import() of Keras's files (src/model/keras/), without Keras: a .keras file Keras wrote
// (keras-fixtures.js) imports as our layers and predicts as Keras did; importWeights() of it into
// a model of the same layers (layout "keras"); readTensors(); the configuration of Keras 2's
// dialect (batch_input_shape, inbound nodes as lists, a dtype as a string), shared layers and
// nested models; and what is refused, every one of a model listed in one error.
// tests/reference/keras-import.test.js holds the comparisons with Keras itself.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildStructure } from "../../../src/model/keras/structure.js";
import { SMALL_KERAS, SMALL_PREDICTIONS } from "./keras-fixtures.js";

const L = gw.layers;
const bytes = Uint8Array.from(atob(SMALL_KERAS), (character) => character.charCodeAt(0));
const image = () => new gw.data.Tensor(Float32Array.from({ "length": 144 }, (_, index) => -1 + 2 * index / 143), [2, 6, 6, 2]);

const close = (actual, expected) => actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-6, `${value} for ${expected[index]}`));

async function predicted(model) {
    const x = image();
    const result = await model.predict(x);
    const values = [...await result.data()];
    [x, result].forEach((tensor) => tensor.dispose());
    return values;
}

test("a .keras file imports as our layers, its weights by their names, and predicts as Keras did", async () => {
    const model = await gw.model.import(bytes);
    close(await predicted(model), SMALL_PREDICTIONS);
    assert.deepEqual(model.summary().layers.map(({ name, type }) => [name, type]).slice(0, 3), [["image", "input"], ["conv", "conv2d"], ["norm", "batchNormalization"]]);
    const weights = await model.getWeights();
    assert.deepEqual(Object.keys(weights).sort(), ["conv/bias", "conv/kernel", "norm/beta", "norm/gamma", "norm/movingMean", "norm/movingVariance", "scores/bias", "scores/kernel"]);
    assert.deepEqual([...await weights["norm/movingMean"].data()].map((value) => Math.round(value * 10) / 10), [0.1, -0.2, 0.3]);
    Object.values(weights).forEach((tensor) => tensor.dispose());
    // Without losses it predicts; with them it trains.
    await model.dispose();
    const trained = await gw.model.import(bytes, { "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD() });
    assert.equal(typeof trained.fit, "function");
    await trained.dispose();
});

test("importWeights() of a .keras file into a model of the same layers, and readTensors() of it", async () => {
    const input = new L.Input({ "shape": [6, 6, 2], "name": "image" });
    const conv = new L.Conv2D({ "filters": 3, "kernelSize": 3, "padding": "same", "activation": "relu", "name": "conv" }).connect(input);
    const pooled = new L.GlobalAveragePooling2D({ "name": "pool" }).connect(new L.BatchNormalization({ "name": "norm" }).connect(conv));
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 2, "activation": "softmax", "name": "scores" }).connect(pooled)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    await model.importWeights(bytes, { "layout": "keras" });
    close(await predicted(model), SMALL_PREDICTIONS);
    await assert.rejects(model.importWeights(bytes, { "layout": "pytorch" }), /a Keras file is read in Keras's layout/);
    await model.dispose();
    const { tensors } = await gw.data.readTensors(bytes);
    // In the file's order: its groups by name, which Keras gives after the classes ("batch_normalization" first).
    assert.deepEqual(Object.keys(tensors).sort(), ["conv/0", "conv/1", "norm/0", "norm/1", "norm/2", "norm/3", "scores/0", "scores/1"]);
    assert.deepEqual(tensors["conv/0"].shape, [3, 3, 2, 3]);
    Object.values(tensors).forEach((tensor) => tensor.dispose());
});

// A Functional model of Keras 2's dialect: batch_input_shape, inbound nodes as lists, a dtype as a
// string, an initializer as { class_name, config }; a shared Dense and a nested Sequential.
const KERAS2 = {
    "class_name": "Functional",
    "config": {
        "name": "model",
        "layers": [
            { "class_name": "InputLayer", "name": "x", "config": { "batch_input_shape": [null, 5], "dtype": "float32", "sparse": false, "ragged": false, "name": "x" }, "inbound_nodes": [] },
            { "class_name": "Dense", "name": "shared", "config": { "name": "shared", "trainable": true, "dtype": "float32", "units": 4, "activation": "relu", "use_bias": true, "kernel_initializer": { "class_name": "GlorotUniform", "config": { "seed": null } }, "bias_initializer": { "class_name": "Zeros", "config": {} }, "kernel_regularizer": { "class_name": "L2", "config": { "l2": 0.01 } }, "bias_regularizer": null, "activity_regularizer": null, "kernel_constraint": null, "bias_constraint": null }, "inbound_nodes": [[["x", 0, 0, {}]], [["inner", 0, 0, {}]]] },
            { "class_name": "Sequential", "name": "inner", "config": { "name": "inner", "layers": [{ "class_name": "Dense", "config": { "name": "inner_dense", "units": 4, "batch_input_shape": [null, 4] } }] }, "inbound_nodes": [[["shared", 0, 0, {}]]] }
        ],
        "input_layers": [["x", 0, 0]],
        "output_layers": [["shared", 1, 0]]
    }
};

test("Keras 2's dialect, shared layers and nested models; what is not read is listed, every one", () => {
    const problems = [];
    const { inputs, outputs, layers } = buildStructure(KERAS2, problems);
    assert.deepEqual(problems, []);
    assert.equal(inputs.length, 1);
    assert.equal(outputs.length, 1);
    assert.deepEqual([...layers.keys()], ["shared", "inner/inner_dense"]);
    assert.ok(layers.get("shared").layer.kernelRegularizer instanceof gw.regularizers.L2);
    const refused = structuredClone(KERAS2);
    refused.config.layers.push(
        { "class_name": "Lambda", "name": "code", "config": { "name": "code", "function": "..." }, "inbound_nodes": [[["shared", 1, 0, {}]]] },
        { "class_name": "Dense", "name": "odd", "config": { "name": "odd", "units": 2, "activation": "relu6", "kernel_constraint": { "class_name": "MaxNorm" } }, "inbound_nodes": [[["code", 0, 0, {}]]] }
    );
    refused.config.output_layers = [["odd", 0, 0]];
    const listed = [];
    buildStructure(refused, listed);
    assert.deepEqual(listed, ["Lambda \"code\" (Python code, which is never run)", "Dense \"odd\": activation \"relu6\"", "Dense \"odd\": kernel_constraint {\"class_name\":\"MaxNorm\"}"]);
});

test("a .weights.h5 into a model of the same layers (layout \"keras\"); readTensors() of it and of a legacy .h5", async () => {
    const { KERAS_LEGACY, KERAS_WEIGHTS } = await import("../formats/hdf5-fixtures.js");
    const decoded = (text) => Uint8Array.from(atob(text), (character) => character.charCodeAt(0));
    const input = new L.Input({ "shape": [4], "name": "x" });
    const hidden = new L.Dense({ "units": 3, "activation": "relu", "name": "hidden" }).connect(input);
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 2, "name": "out" }).connect(hidden)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    await model.importWeights(decoded(KERAS_WEIGHTS), { "layout": "keras" });
    const fromModel = await model.getWeights();
    const { tensors } = await gw.data.readTensors(decoded(KERAS_LEGACY));
    assert.deepEqual(Object.keys(tensors), ["hidden/kernel", "hidden/bias", "out/kernel", "out/bias"]);
    for (const name of Object.keys(tensors)) {
        assert.deepEqual([...await fromModel[name].data()], [...await tensors[name].data()], name);
    }
    const weightsFile = await gw.data.readTensors(decoded(KERAS_WEIGHTS));
    assert.deepEqual(Object.keys(weightsFile.tensors).sort(), ["hidden/0", "hidden/1", "out/0", "out/1"]);
    [...Object.values(fromModel), ...Object.values(tensors), ...Object.values(weightsFile.tensors)].forEach((tensor) => tensor.dispose());
    await assert.rejects(gw.model.import(decoded(KERAS_WEIGHTS)), /holds no model's configuration: it is Keras's weights \(\.weights\.h5\), which Model\.importWeights\(\) reads/);
    await model.dispose();
});

test("compile settings: Keras's losses, metrics and optimizer as ours, a cross-entropy on probabilities on the scores", async () => {
    const { compileOf } = await import("../../../src/model/keras/compile.js");
    const { scoresFor } = await import("../../../src/model/keras/structure.js");
    const problems = [];
    const settings = compileOf({
        "loss": "categorical_crossentropy", "metrics": ["accuracy"], "loss_weights": null,
        "optimizer": { "class_name": "Adam", "config": { "name": "adam", "learning_rate": 0.01, "beta_1": 0.8, "beta_2": 0.99, "epsilon": 1e-7, "amsgrad": false, "clipnorm": null, "use_ema": false, "ema_momentum": 0.99 } }
    }, ["probs"], problems);
    assert.deepEqual(problems, []);
    assert.ok(settings.losses[0] instanceof gw.losses.SoftmaxCrossEntropy);
    assert.ok(settings.metrics[0] instanceof gw.metrics.CategoricalAccuracy);
    assert.ok(settings.optimizer instanceof gw.optimizers.Adam);
    assert.deepEqual(settings.needs, ["softmax"]);
    const refused = [];
    compileOf({ "loss": { "class_name": "CategoricalCrossentropy", "config": { "label_smoothing": 0.1 } }, "optimizer": { "class_name": "Adam", "config": { "learning_rate": 0.01, "use_ema": true } } }, ["probs"], refused);
    assert.equal(refused.length, 2, refused.join("; "));
    // The output's softmax moves into a layer of its own, which predicts; the Dense gives the scores.
    const config = {
        "class_name": "Functional",
        "config": {
            "layers": [
                { "class_name": "InputLayer", "name": "x", "config": { "batch_shape": [null, 3], "name": "x" }, "inbound_nodes": [] },
                { "class_name": "Dense", "name": "probs", "config": { "name": "probs", "units": 2, "activation": "softmax" }, "inbound_nodes": [{ "args": [{ "class_name": "__keras_tensor__", "config": { "keras_history": ["x", 0, 0] } }], "kwargs": {} }] }
            ],
            "input_layers": ["x", 0, 0],
            "output_layers": ["probs", 0, 0]
        }
    };
    const structure = buildStructure(config, []);
    const { outputs, predictions } = scoresFor(structure, ["softmax"], []);
    assert.equal(outputs[0].name, "probs");
    assert.equal(predictions[0].name, "probs_softmax");
    const notEnding = [];
    scoresFor(buildStructure({ ...config, "config": { ...config.config, "layers": [config.config.layers[0], { ...config.config.layers[1], "config": { ...config.config.layers[1].config, "activation": "linear" } }] } }, []), ["softmax"], notEnding);
    assert.match(notEnding[0], /takes probabilities, which the output does not give as a softmax at its end/);
});

test("export({ format: \"keras\" }) writes a .keras that imports back as the same model, and refuses a model without layers", async () => {
    const input = new L.Input({ "shape": [5], "name": "x" });
    const shared = new L.Dense({ "units": 4, "activation": "relu", "name": "shared" });
    const first = shared.connect(input);
    const second = shared.share().connect(new L.Dense({ "units": 5, "name": "before" }).connect(input));
    const joined = new L.Concatenate({ "name": "join" }).connect(first, second);
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 2, "activation": "softmax", "name": "probs" }).connect(new L.LayerNormalization({ "name": "norm" }).connect(joined))], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    const chunks = [];
    await model.export((chunk, file) => {
        assert.equal(file, "model.keras");
        chunks.push(chunk);
    }, { "format": "keras" });
    const bytes = Uint8Array.from(chunks.flatMap((chunk) => [...chunk]));
    const back = await gw.model.import(bytes);
    const x = new gw.data.Tensor(Float32Array.from({ "length": 15 }, (_, index) => Math.cos(index)), [3, 5]);
    const [expected, actual] = [await model.predict(x), await back.predict(x)];
    assert.deepEqual([...await actual.data()], [...await expected.data()]);
    [x, expected, actual].forEach((tensor) => tensor.dispose());
    const gwChunks = [];
    await model.export((chunk) => gwChunks.push(chunk));
    const loaded = await gw.model.import(Uint8Array.from(gwChunks.flatMap((chunk) => [...chunk])));
    await assert.rejects(loaded.export(() => {}, { "format": "keras" }), /Exporting to Keras: the model has no layers/);
    await Promise.all([model.dispose(), back.dispose(), loaded.dispose()]);
});
