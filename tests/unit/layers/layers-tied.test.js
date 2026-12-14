// A Dense tied to an Embedding (`tiedTo`, src/layers/core.js): its kernel is the Embedding's
// table, transposed, one variable that both train. Its values by hand, whichever of the two the
// model reaches first; the table's gradient, the sum of both uses'; `trainable` of either layer;
// the summary and the weights; saving, loading and training on; a precision plan; the decoding
// pass; the compiled step against the interpreter; sections on two resources; PyTorch's layout
// with or without the Dense's key, and its export; and what is refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { writeSafetensors } from "../../../src/model/safetensors/index.js";
import { buildModel, LEARNING_RATE } from "../../../src/model/build/index.js";
import { decodingAgrees, STEPS, VOCABULARY } from "../../helpers/generation-models.js";
import { assertClose, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { predict } from "../../helpers/layer-models.js";
import { concatBytes, exportBytes } from "../../helpers/models.js";

const L = gw.layers;
const device = await CPU.module.createDevice({ "resource": "test-device" });
const WIDTH = 16;

// The weights of a model as arrays, by name.
async function weightsOf(model) {
    const tensors = await model.getWeights();
    const values = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        values[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    return values;
}

async function setWeights(model, values, shapes) {
    const tensors = Object.fromEntries(Object.entries(values).map(([name, data]) => [name, new gw.data.Tensor(data, shapes[name])]));
    await model.setWeights(tensors);
    Object.values(tensors).forEach((tensor) => tensor.dispose());
}

/**
 * The options of a small language model whose output layer "head" is tied to its embedding
 * "wte": tokens [STEPS] -> scores [STEPS, VOCABULARY], through attention with rotary positions.
 * `embedding` and `dense` are options of the two layers.
 */
function languageModel({ embedding = {}, dense = {}, optimizer = new gw.optimizers.Adam({ "learningRate": 0.01 }), ...options } = {}) {
    const input = new L.Input({ "name": "tokens", "shape": [STEPS], "dtype": "int32" });
    const table = new L.Embedding({ "name": "wte", "inputDim": VOCABULARY, "outputDim": WIDTH, ...embedding });
    const embedded = table.connect(input);
    const attended = new L.MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 8, "causal": true, "rotary": true }).connect(embedded);
    const normal = new L.RMSNormalization({ "name": "normal" }).connect(new L.Add({ "name": "sum" }).connect(embedded, attended));
    const scores = new L.Dense({ "name": "head", "units": VOCABULARY, "tiedTo": table, "useBias": false, ...dense }).connect(normal);
    return { "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], optimizer, ...options };
}

// Sequences in which each token is the one before it plus 3: the next token as the target.
function sequences(count = 16, batch = 8) {
    const dataset = new gw.data.Dataset(async (index) => {
        const tokens = Array.from({ "length": STEPS + 1 }, (_, step) => (index + 3 * step) % VOCABULARY);
        return { "x": new gw.data.Tensor(tokens.slice(0, STEPS), [STEPS], { "dtype": "int32" }), "y": new gw.data.Tensor(tokens.slice(1), [STEPS], { "dtype": "int32" }) };
    }, { batch });
    dataset.add(...Array.from({ "length": count }, (_, index) => index));
    return dataset;
}

const TOKENS = [[[3, 1, 4, 1, 5, 9, 2, 6, 2, 7, 1, 8, 2, 8, 1, 8], [2, STEPS], "int32"]];

test("a tied Dense is its input times the Embedding's table, transposed, whichever of the two the model reaches first", async () => {
    for (const denseFirst of [true, false]) {
        const tokens = new L.Input({ "name": "tokens", "shape": [3], "dtype": "int32" });
        const features = new L.Input({ "name": "features", "shape": [2, 4] });
        const table = new L.Embedding({ "name": "table", "inputDim": 5, "outputDim": 4 });
        const dense = new L.Dense({ "name": "tied", "units": 5, "tiedTo": table, "biasInitializer": new gw.initializers.RandomUniform({ "seed": 2 }) }).connect(features);
        const embedded = table.connect(tokens);
        const mse = () => new gw.losses.MeanSquaredError();
        const model = await gw.model.create({ "inputs": [tokens, features], "outputs": denseFirst ? [dense, embedded] : [embedded, dense], "losses": [mse(), mse()], "optimizer": new gw.optimizers.SGD() });
        const weights = await weightsOf(model);
        assert.deepEqual(Object.keys(weights).sort(), ["table/embeddings", "tied/bias"]);
        const x = Array.from({ "length": 16 }, (_, index) => Math.sin(index));
        const inputs = [new gw.data.Tensor([0, 4, 2, 1, 1, 3], [2, 3], { "dtype": "int32" }), new gw.data.Tensor(x, [2, 2, 4])];
        const outputs = await model.predict(inputs);
        const scores = outputs[denseFirst ? 0 : 1];
        assert.deepEqual(scores.shape, [2, 2, 5]);
        const expected = [];
        for (let row = 0; row < 4; row++) {
            for (let unit = 0; unit < 5; unit++) {
                expected.push(weights["tied/bias"][unit] + [0, 1, 2, 3].reduce((sum, feature) => sum + x[row * 4 + feature] * weights["table/embeddings"][unit * 4 + feature], 0));
            }
        }
        assertClose(Array.from(await scores.data()), expected, 1e-6);
        // The table counts once, with the layer that owns it; the Dense has its bias alone.
        const summary = model.summary();
        const parameters = Object.fromEntries(summary.layers.map((layer) => [layer.name, layer.parameters]));
        assert.deepEqual([parameters.table, parameters.tied, summary.parameters, summary.trainableParameters], [20, 5, 25, 25]);
        [...inputs, ...outputs].forEach((tensor) => tensor.dispose());
        await model.dispose();
    }
});

test("the table is trained by the sum of the gradients of both uses", async () => {
    // The same model tied, and with a kernel of its own that starts as the table transposed.
    const make = (tied) => {
        const input = new L.Input({ "name": "tokens", "shape": [4], "dtype": "int32" });
        const table = new L.Embedding({ "name": "table", "inputDim": 5, "outputDim": 3 });
        const output = new L.Dense({ "name": "head", "units": 5, "useBias": false, ...(tied ? { "tiedTo": table } : {}) }).connect(new L.Activation({ "activation": "tanh" }).connect(table.connect(input)));
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.5 }) });
    };
    const [tied, apart] = [await make(true), await make(false)];
    const start = (await weightsOf(tied))["table/embeddings"];
    const transposed = Array.from({ "length": 15 }, (_, index) => start[(index % 5) * 3 + Math.floor(index / 5)]);
    await setWeights(apart, { "table/embeddings": start, "head/kernel": transposed }, { "table/embeddings": [5, 3], "head/kernel": [3, 5] });
    const batch = () => {
        const dataset = new gw.data.Dataset(async (index) => ({
            "x": new gw.data.Tensor([index, index + 1, 4, 0], [4], { "dtype": "int32" }),
            "y": new gw.data.Tensor([index + 1, 4, 0, index], [4], { "dtype": "int32" })
        }), { "batch": 3 });
        dataset.add(0, 1, 2);
        return dataset;
    };
    await tied.fit(batch(), { "epochs": 1 });
    await apart.fit(batch(), { "epochs": 1 });
    const [after, others] = [await weightsOf(tied), await weightsOf(apart)];
    const expected = start.map((value, index) => {
        const [row, column] = [Math.floor(index / 3), index % 3];
        return value + (others["table/embeddings"][index] - value) + (others["head/kernel"][column * 5 + row] - transposed[column * 5 + row]);
    });
    assertClose(after["table/embeddings"], expected, 1e-6);
    assert.ok(after["table/embeddings"].some((value, index) => Math.abs(value - others["table/embeddings"][index]) > 1e-3), "the Dense's use trains the table too");
    await Promise.all([tied.dispose(), apart.dispose()]);
});

test("`trainable` of the Embedding freezes the table for both uses; the Dense's freezes its bias alone", async () => {
    const changed = (before, after, name) => before[name].some((value, index) => value !== after[name][index]);
    const frozenTable = await gw.model.create(languageModel({ "embedding": { "trainable": false }, "dense": { "useBias": true } }));
    assert.equal(frozenTable.summary().parameters - frozenTable.summary().trainableParameters, VOCABULARY * WIDTH);
    let before = await weightsOf(frozenTable);
    await frozenTable.fit(sequences(), { "epochs": 1 });
    let after = await weightsOf(frozenTable);
    assert.deepEqual([changed(before, after, "wte/embeddings"), changed(before, after, "head/bias")], [false, true]);

    const frozenDense = await gw.model.create(languageModel({ "dense": { "useBias": true, "trainable": false } }));
    assert.equal(frozenDense.summary().parameters - frozenDense.summary().trainableParameters, VOCABULARY);
    before = await weightsOf(frozenDense);
    await frozenDense.fit(sequences(), { "epochs": 1 });
    after = await weightsOf(frozenDense);
    assert.deepEqual([changed(before, after, "wte/embeddings"), changed(before, after, "head/bias")], [true, false]);
    await Promise.all([frozenTable.dispose(), frozenDense.dispose()]);
});

test("a tied model learns, holds its table once, saves and loads, predicts the same and trains on", async () => {
    const model = await gw.model.create(languageModel());
    const logs = await model.fit(sequences(), { "epochs": 12 });
    assert.ok(logs.at(-1).losses.train[0] < 0.7 * logs[0].losses.train[0], "the loss falls");
    const names = Object.keys(await weightsOf(model));
    assert.ok(names.includes("wte/embeddings") && !names.some((name) => name.startsWith("head/")), names.join(", "));
    const before = await predict(model, ...TOKENS);
    const loaded = await gw.model.import(await exportBytes(model, { "optimizer": true }));
    assert.deepEqual(await predict(loaded, ...TOKENS), before);
    assert.deepEqual(Object.keys(await weightsOf(loaded)), names);
    assert.equal(loaded.summary().parameters, model.summary().parameters);
    // Both train on alike: the loaded model's table is still one variable with two uses.
    const [more, same] = [await model.fit(sequences(), { "epochs": 1 }), await loaded.fit(sequences(), { "epochs": 1 })];
    assert.deepEqual(same.at(-1).losses.train, more.at(-1).losses.train);
    assert.deepEqual(await predict(loaded, ...TOKENS), await predict(model, ...TOKENS));
    await Promise.all([model.dispose(), loaded.dispose()]);
});

test("the decoding pass of a tied model, saved too; setWeights() of the table changes both uses; a precision plan for it works", async () => {
    const model = await gw.model.create(languageModel({ "generation": true }));
    await decodingAgrees(model);
    const loaded = await gw.model.import(await exportBytes(model));
    await decodingAgrees(loaded);
    await loaded.dispose();
    const before = await predict(model, ...TOKENS);
    const weights = await weightsOf(model);
    // The table doubled: the vectors double (the normalization takes that out), and the scores,
    // products with its rows, double.
    await setWeights(model, { "wte/embeddings": weights["wte/embeddings"].map((value) => 2 * value) }, { "wte/embeddings": [VOCABULARY, WIDTH] });
    const doubled = await predict(model, ...TOKENS);
    assert.ok(doubled.values.some((value, index) => Math.abs(value - before.values[index]) > 1e-3), "the scores change");
    await decodingAgrees(model);
    const planned = await gw.precision.apply(model, { "weights": { "wte/embeddings": "bfloat16" } });
    await decodingAgrees(planned, 1e-2);
    assertClose((await predict(planned, ...TOKENS)).values, doubled.values, 5e-2);
    const logs = await planned.fit(sequences(), { "epochs": 2 });
    assert.ok(logs.every((log) => Number.isFinite(log.losses.train[0])));
    await Promise.all([model.dispose(), planned.dispose()]);
});

test("the training step and the prediction of a tied model agree with the interpreter bit for bit", () => {
    const built = buildModel(languageModel({ "dense": { "useBias": true, "activation": "relu" } }));
    const tokens = [TOKENS[0][0], [2, STEPS], "int32"];
    const feeds = { [built.inputNames[0]]: tokens, [built.targetNames[0]]: [[...TOKENS[0][0]].reverse(), [2, STEPS], "int32"], [LEARNING_RATE]: [[0.01], [], "float64"] };
    compareWithInterpreter(built.graph, built.train, feeds, { "backend": CPU.name, device });
    compareWithInterpreter(built.graph, built.predict, { [built.inputNames[0]]: tokens }, { "backend": CPU.name, device });
    built.release();
});

test("a tied model in sections, its Embedding on one resource and its Dense on another, trains bit for bit as on one", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    const trained = async (options) => {
        const model = await gw.model.create(languageModel(options));
        const logs = await model.fit(sequences(), { "epochs": 2 });
        const result = { "losses": logs.map((log) => log.losses.train[0]), "weights": await weightsOf(model), "mode": model.distribution().mode };
        await model.dispose();
        return result;
    };
    const whole = await trained({ "resources": [ids[0]] });
    const layers = { "wte": ids[0], "attention": ids[0], "sum": ids[0], "normal": ids[1], "head": ids[1] };
    const parts = await trained({ "resources": ids, "distribution": { "mode": "sections", layers } });
    assert.equal(parts.mode, "sections");
    assert.deepEqual({ "losses": parts.losses, "weights": parts.weights }, { "losses": whole.losses, "weights": whole.weights });
    await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
});

// A safetensors file of { key: [shape, values] }, in float32.
async function fileOf(tensors) {
    const chunks = [];
    const list = Object.entries(tensors).map(([key, [shape, values]]) => ({ key, "dtype": "float32", shape, "values": async () => Float32Array.from(values) }));
    for await (const chunk of writeSafetensors(list, {})) {
        chunks.push(chunk);
    }
    return concatBytes(chunks);
}

test("PyTorch's layout fills the table from the Embedding's key or the tied Dense's, with either or both in the file", async () => {
    const make = (useBias = false) => {
        const input = new L.Input({ "name": "tokens", "shape": [4], "dtype": "int32" });
        const table = new L.Embedding({ "name": "wte", "inputDim": 5, "outputDim": 3 });
        const output = new L.Dense({ "name": "head", "units": 5, "tiedTo": table, useBias }).connect(table.connect(input));
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD() });
    };
    const values = Array.from({ "length": 15 }, (_, index) => Math.fround(Math.cos(index)));
    const weight = [[5, 3], values];
    const cases = [
        [{ "wte.weight": weight }, {}],
        [{ "wte.weight": weight, "head.weight": weight }, {}],
        // GPT-2's file as Hugging Face names it: the output layer's key alone, or both.
        [{ "lm_head.weight": weight }, { "head": "lm_head", "wte": "transformer.wte" }],
        [{ "transformer.wte.weight": weight, "lm_head.weight": weight }, { "head": "lm_head", "wte": "transformer.wte" }]
    ];
    for (const [tensors, names] of cases) {
        const model = await make();
        await model.importWeights(await fileOf(tensors), { "layout": "pytorch", names });
        assert.deepEqual(await weightsOf(model), { "wte/embeddings": values }, Object.keys(tensors).join(", "));
        await model.dispose();
    }
    const biased = await make(true);
    await biased.importWeights(await fileOf({ "head.weight": weight, "head.bias": [[5], [1, 2, 3, 4, 5]] }), { "layout": "pytorch" });
    assert.deepEqual(await weightsOf(biased), { "wte/embeddings": values, "head/bias": [1, 2, 3, 4, 5] });
    await assert.rejects(biased.importWeights(await fileOf({ "head.bias": [[5], [1, 2, 3, 4, 5]] }), { "layout": "pytorch" }), /Not in the file: wte\/embeddings \(the file has no wte\.weight\)/);
    await assert.rejects(biased.importWeights(await fileOf({ "head.weight": [[3, 5], values], "head.bias": [[5], [1, 2, 3, 4, 5]] }), { "layout": "pytorch" }), /variable "wte\/embeddings" has shape \[5, 3\] in this model, so "head\.weight" needs shape \[5, 3\] in PyTorch's layout, but has \[3, 5\]/);
    await assert.rejects(exportBytes(biased, { "format": "keras" }), /layer "head" is tied to the table of layer "wte" \("tiedTo"\), which Keras's Dense has no option for/);
    await biased.dispose();
});

test("the PyTorch export of a tied model holds the table once and loads back; its ONNX file predicts the same", async () => {
    const model = await gw.model.create(languageModel());
    const files = new Map();
    await model.export((chunk, file) => files.set(file, [...files.get(file) ?? [], chunk]), { "format": "pytorch" });
    const fresh = await gw.model.create(languageModel());
    await setWeights(fresh, { "wte/embeddings": new Array(VOCABULARY * WIDTH).fill(0) }, { "wte/embeddings": [VOCABULARY, WIDTH] });
    await fresh.importWeights(concatBytes(files.get("model.safetensors")));
    assert.deepEqual(await weightsOf(fresh), await weightsOf(model));
    const imported = await gw.model.import(await exportBytes(model, { "format": "onnx" }), { "format": "onnx" });
    assertClose((await predict(imported, ...TOKENS)).values, (await predict(model, ...TOKENS)).values, 1e-6);
    await Promise.all([model.dispose(), fresh.dispose(), imported.dispose()]);
});

test("a tied Dense refuses what is no Embedding of its model, sizes that do not fit, and a kernel's options, by name", async () => {
    const embedding = (options = {}) => new L.Embedding({ "name": "table", "inputDim": 5, "outputDim": 3, ...options });
    assert.throws(() => new L.Dense({ "name": "head", "units": 5, "tiedTo": new L.Dense({ "units": 5 }) }), /Layer "head": "tiedTo" must be an Embedding layer/);
    assert.throws(() => new L.Dense({ "name": "head", "units": 5, "tiedTo": "table" }), /"tiedTo" must be an Embedding layer/);
    assert.throws(() => new L.Dense({ "name": "head", "units": 4, "tiedTo": embedding() }), /Layer "head": tied to layer "table", it has a unit per row of that layer's table, 5 \(its "inputDim"\), but its "units" are 4/);
    assert.throws(() => new L.Dense({ "name": "head", "units": 5, "tiedTo": embedding(), "kernelInitializer": new gw.initializers.Zeros() }), /with "tiedTo", its kernel is the table of layer "table", so it takes no "kernelInitializer": that layer has "embeddingsInitializer"/);
    assert.throws(() => new L.Dense({ "name": "head", "units": 5, "tiedTo": embedding(), "kernelRegularizer": new gw.regularizers.L2({ "l2": 0.1 }) }), /it takes no "kernelRegularizer"/);

    const create = (output, inputs) => gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    // The input is not of the table's width.
    const tokens = new L.Input({ "shape": [4], "dtype": "int32" });
    const table = embedding();
    const wide = new L.Dense({ "units": 7 }).connect(table.connect(tokens));
    await assert.rejects(create(new L.Dense({ "name": "head", "units": 5, "tiedTo": table }).connect(wide), [tokens]), /Layer "head": tied to layer "table", it takes that layer's vectors, of 3 numbers \(its "outputDim"\), but got an input of \[4, 7\]/);
    // The Embedding is not a layer of the model.
    const features = new L.Input({ "shape": [3] });
    await assert.rejects(create(new L.Dense({ "name": "head", "units": 5, "tiedTo": embedding() }).connect(features), [features]), /Layer "head" is tied to layer "table", which is not a layer of this model/);
    // A node made by share() names the layer it shares, and the layers are free again afterwards.
    const ids = new L.Input({ "shape": [4], "dtype": "int32" });
    const original = embedding();
    const twin = original.share({ "name": "twin" });
    original.connect(ids);
    const model = await create(new L.Dense({ "name": "head", "units": 5, "tiedTo": twin, "useBias": false }).connect(twin.connect(ids)), [ids]);
    assert.deepEqual(Object.keys(await weightsOf(model)), ["table/embeddings"]);
    await model.dispose();
});
