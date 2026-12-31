// A model that holds a model in a Nested layer, in files
// (docs/plans/done/2026-12-31-nested-models.md, step 2), on the CPU, bit for bit: saved and
// imported, its summary's layers kept, and from a checkpoint it trains on as it would have; the
// weights that freezing a layer froze stay noted in a file, so that a model that nests the model
// read back trains them again, as one that nests the model itself does; its ONNX export read back
// predicts as it, PyTorch's files hold the nested model's layers as modules under the layer's, and
// Keras's and TensorFlow.js's exports refuse it, naming the layer; importWeights() finds the nested
// layers' weights in GradWeaver's layout and in PyTorch's, under the layer's name or where `names`
// puts it or one of its layers.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { serializeGraph } from "../../../src/core/graph/serialize.js";
import { INTERNALS } from "../../../src/model/model.js";
import { writeSafetensors } from "../../../src/model/safetensors/index.js";
import { inputsOf, numbers, trainedModel } from "../../helpers/computation-models.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { concatBytes, exportBytes } from "../../helpers/models.js";
import { residualFile } from "../../helpers/onnx-models.js";
import { nestedModel, predictionsOf, weightsOf } from "../../helpers/nested-models.js";
import { batchesOf, disposeBatches, fitOn, trainingState } from "../../helpers/training-loops.js";

const L = gw.layers;
const head = (layer) => new L.Dense({ "name": "head", "units": 2 }).connect(layer);
const adam = () => new gw.optimizers.Adam({ "learningRate": 0.01 });

// The files of an export with `options`, by name.
async function filesOf(model, options) {
    const files = {};
    await model.export((chunk, file) => {
        files[file] = [...files[file] ?? [], ...chunk];
    }, options);
    return Object.fromEntries(Object.entries(files).map(([name, bytes]) => [name, Uint8Array.from(bytes)]));
}

// A model of a Nested layer "backbone" over a trained network of `kind`, beside a new last layer
// "head" where the network has one output; and the network.
async function backboneOf(kind, options = {}, create = {}) {
    const held = await trainedModel(kind);
    const outer = await nestedModel(held, options, { "name": "backbone", "head": kind === "two" ? null : head, "optimizer": adam(), ...create });
    return { held, outer };
}

// Asserts that `a` and `b` predict alike, bit for bit, on inputs of the network `kind`.
async function predictAlike(a, b, kind, what) {
    const inputs = inputsOf(kind, 3, 31);
    const [expected, actual] = [await predictionsOf(a, inputs), await predictionsOf(b, inputs)];
    assert.equal(actual.length, expected.length);
    expected.forEach((values, output) => assertSameValues(actual[output], values, `${what}, output ${output}`));
    inputs.forEach((tensor) => tensor.dispose());
}

test("a model that holds a Nested layer saves and imports bit for bit, its summary's layers kept, and a checkpoint trains on as it would have", async () => {
    for (const kind of ["dense", "convolution", "two"]) {
        const { held, outer } = await backboneOf(kind);
        const saved = await gw.model.import(await exportBytes(outer));
        await predictAlike(outer, saved, kind, `${kind}, saved`);
        // A model read from a file has no layer objects, so its rows name no types.
        const rows = (model) => model.summary().layers.map(({ name, outputShapes, parameters }) => [name, outputShapes, parameters]);
        assert.deepEqual(rows(saved), rows(outer));
        assert.equal(saved.summary().trainableParameters, outer.summary().trainableParameters);
        // From a checkpoint, three steps on both.
        const resumed = await gw.model.import(await exportBytes(outer, { "optimizer": true }));
        const batches = await batchesOf(outer, kind);
        await fitOn(outer, batches);
        await fitOn(resumed, batches);
        const [expected, actual] = [await trainingState(outer), await trainingState(resumed)];
        assert.equal(actual.step, expected.step);
        assert.deepEqual(Object.keys(actual.variables).sort(), Object.keys(expected.variables).sort());
        for (const [name, values] of Object.entries(expected.variables)) {
            assertSameValues(actual.variables[name], values, `${kind}, resumed: ${name}`);
        }
        disposeBatches(batches);
        await Promise.all([held.dispose(), outer.dispose(), saved.dispose(), resumed.dispose()]);
    }
});

test("the weights that freezing a layer froze stay noted in a file, so that a model that nests the model read back trains them again", async () => {
    // A network whose first Dense layer is frozen, and whose batch normalization's averages never train.
    const input = new L.Input({ "shape": [6] });
    const first = new L.Dense({ "name": "first", "units": 8, "activation": "tanh", "trainable": false }).connect(input);
    const normal = new L.BatchNormalization({ "name": "normal" }).connect(first);
    const network = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "name": "last", "units": 3 }).connect(normal)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": adam() });
    const noted = (model) => serializeGraph(model[INTERNALS]().built.graph).variables.filter((variable) => variable.frozen).map(({ name }) => name).sort();
    assert.deepEqual(noted(network), ["first/bias", "first/kernel"]);
    // A model without frozen weights is saved as before: no variable says "frozen".
    const plain = await trainedModel("convolution");
    assert.ok(serializeGraph(plain[INTERNALS]().built.graph).variables.every((variable) => !("frozen" in variable)));
    const trains = async (model) => (await nestedModel(model, { "trainable": true })).summary().layers.flatMap((row) => row.weights).filter((weight) => weight.trainable).map(({ name }) => name).sort();
    const expected = ["held/first/bias", "held/first/kernel", "held/last/bias", "held/last/kernel", "held/normal/beta", "held/normal/gamma"];
    assert.deepEqual(await trains(network), expected);
    const read = await gw.model.import(await exportBytes(network));
    assert.deepEqual(noted(read), ["first/bias", "first/kernel"]);
    assert.deepEqual(await trains(read), expected);
    // The first stage of fine-tuning, saved and read back: the second trains the network whole.
    const stage = await nestedModel(network, { "trainable": false }, { "name": "body", "head": (layer) => new L.Dense({ "name": "top", "units": 2 }).connect(layer) });
    const again = await gw.model.import(await exportBytes(stage));
    assert.deepEqual(noted(again), ["body/first/bias", "body/first/kernel", "body/last/bias", "body/last/kernel", "body/normal/beta", "body/normal/gamma"]);
    const whole = await nestedModel(again, { "trainable": true }, { "name": "tuned" });
    const trained = whole.summary().layers.flatMap((row) => row.weights).filter((weight) => weight.trainable).map(({ name }) => name);
    assert.deepEqual(trained.sort(), [...expected.map((name) => name.replace("held/", "tuned/body/")), "tuned/top/bias", "tuned/top/kernel"].sort());
    // An ONNX file as PyTorch writes one, read with `trainable` choosing none: its parameters are
    // noted, its BatchNormalization's statistics not.
    const onnx = await gw.model.import(await residualFile(), { "trainable": false });
    const frozen = onnx[INTERNALS]().built.graph;
    assert.ok([...frozen.variables.values()].every((variable) => !variable.trainable));
    const nested = await nestedModel(onnx, { "trainable": true });
    const statistics = [...frozen.variables.values()].filter((variable) => !variable.frozen).map(({ name }) => `held/${name}`);
    assert.deepEqual(statistics.map((name) => name.replace(/^held\/\w+\//, "")).sort(), ["running_mean", "running_var"]);
    const rows = nested.summary().layers.flatMap((row) => row.weights);
    assert.ok(rows.every((weight) => weight.trainable !== statistics.includes(weight.name)), JSON.stringify(rows.map(({ name, trainable }) => [name, trainable])));
    for (const model of [network, plain, read, stage, again, whole, onnx, nested]) {
        await model.dispose();
    }
});

test("its ONNX export read back predicts as it; PyTorch's files hold the nested model's layers as modules under the layer's; Keras and TensorFlow.js refuse it", async () => {
    for (const kind of ["dense", "convolution", "two"]) {
        const { held, outer } = await backboneOf(kind);
        const onnx = await gw.model.import((await filesOf(outer, { "format": "onnx" }))["model.onnx"]);
        await predictAlike(outer, onnx, kind, `${kind}, ONNX`);
        const pytorch = await filesOf(outer, { "format": "pytorch" });
        const code = new TextDecoder().decode(pytorch["model.py"]);
        const inner = held.summary().layers.filter((row) => row.weights.length > 0).map((row) => row.name);
        assert.ok(inner.every((name) => code.includes(`self.backbone.${name} = nn.Module()`)), code);
        // Its weights come back from the file of PyTorch's export, in GradWeaver's layout.
        const other = await nestedModel(held, {}, { "name": "backbone", "head": kind === "two" ? null : head, "optimizer": adam() });
        await other.importWeights(pytorch["model.safetensors"]);
        assert.deepEqual(await weightsOf(other), await weightsOf(outer));
        for (const format of ["keras", "tfjs"]) {
            await assert.rejects(filesOf(outer, { format }), /layer "backbone" holds a model \(gw\.layers\.Nested\), which this export does not write. Export the model in GradWeaver's format, ONNX or PyTorch's/);
        }
        await Promise.all([held.dispose(), outer.dispose(), onnx.dispose(), other.dispose()]);
    }
});

// A safetensors file of `tensors`: key -> [shape, values].
async function safetensorsOf(tensors) {
    const list = Object.entries(tensors).map(([key, [shape, values]]) => ({ key, "dtype": "float32", shape, "values": async () => Float32Array.from(values) }));
    const chunks = [];
    for await (const chunk of writeSafetensors(list, {})) {
        chunks.push(chunk);
    }
    return concatBytes(chunks);
}

// The values of a matrix [rows, columns] transposed.
const transposed = (values, rows, columns) => Array.from({ "length": rows * columns }, (_, index) => values[(index % rows) * columns + Math.floor(index / rows)]);

test("importWeights() finds a nested layer's weights in PyTorch's layout as modules under the layer's, or where `names` puts the layer or one of its layers", async () => {
    // A held network of two Dense layers and batch normalization, nested as "backbone" beside a head.
    const input = new L.Input({ "shape": [4] });
    const normal = new L.BatchNormalization({ "name": "normal" }).connect(new L.Dense({ "name": "first", "units": 3, "activation": "tanh" }).connect(input));
    const held = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "name": "second", "units": 2 }).connect(normal)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": adam() });
    const outer = await nestedModel(held, {}, { "name": "backbone", "head": head });
    // Each case its own values (`strict` is false, as the head is not in the files).
    const values = (count, seed) => numbers(count, seed).map((value) => Math.fround(value));
    const oursOf = (seed) => ({ "first/kernel": values(12, seed), "first/bias": values(3, seed + 1), "normal/gamma": values(3, seed + 2), "normal/beta": values(3, seed + 3), "normal/movingMean": values(3, seed + 4), "normal/movingVariance": values(3, seed + 5).map(Math.abs), "second/kernel": values(6, seed + 6), "second/bias": values(2, seed + 7) });
    // PyTorch's modules: nn.Linear's weight [out, in], nn.BatchNorm1d's running statistics.
    const theirs = (ours, at) => ({
        [`${at("first")}.weight`]: [[3, 4], transposed(ours["first/kernel"], 4, 3)],
        [`${at("first")}.bias`]: [[3], ours["first/bias"]],
        [`${at("normal")}.weight`]: [[3], ours["normal/gamma"]],
        [`${at("normal")}.bias`]: [[3], ours["normal/beta"]],
        [`${at("normal")}.running_mean`]: [[3], ours["normal/movingMean"]],
        [`${at("normal")}.running_var`]: [[3], ours["normal/movingVariance"]],
        [`${at("normal")}.num_batches_tracked`]: [[], [0]],
        [`${at("second")}.weight`]: [[2, 3], transposed(ours["second/kernel"], 3, 2)],
        [`${at("second")}.bias`]: [[2], ours["second/bias"]]
    });
    // GradWeaver's layout: each weight as it is, at its name with "." for "/".
    const ourKeys = (ours, at) => Object.fromEntries(Object.entries(ours).map(([name, list]) => {
        const [layer, own] = name.split("/");
        return [`${at(layer)}.${own}`, [name === "first/kernel" ? [4, 3] : name === "second/kernel" ? [3, 2] : [list.length], list]];
    }));
    let seed = 1;
    const check = async (layout, at, options, what) => {
        const ours = oursOf(seed);
        seed += 10;
        await outer.importWeights(await safetensorsOf((layout === "pytorch" ? theirs : ourKeys)(ours, at)), { layout, "strict": false, ...options });
        const weights = await weightsOf(outer);
        for (const [name, list] of Object.entries(ours)) {
            assertSameValues(weights[`backbone/${name}`], Float32Array.from(list), `${layout}, ${what}: ${name}`);
        }
    };
    for (const layout of ["pytorch", "gradweaver"]) {
        await check(layout, (layer) => `backbone.${layer}`, {}, "under the layer's module");
        await check(layout, (layer) => `features.${layer}`, { "names": { "backbone": "features" } }, "names: the Nested layer");
        await check(layout, (layer) => layer, { "names": { "backbone": "" } }, "names: the nested model saved on its own");
        await check(layout, (layer) => (layer === "first" ? "stem" : `backbone.${layer}`), { "names": { "backbone/first": "stem" } }, "names: one of its layers");
        await check(layout, (layer) => (layer === "first" ? "stem" : `features.${layer}`), { "names": { "backbone": "features", "backbone/first": "stem" } }, "names: the longest");
    }
    const file = await safetensorsOf(ourKeys(oursOf(1), (layer) => `features.${layer}`));
    await assert.rejects(outer.importWeights(file, { "names": { "spine": "features" } }), /"names" names "spine", which this model has no layer of that holds weights/);
    await Promise.all([held.dispose(), outer.dispose()]);
});
