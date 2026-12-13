// A model whose predictions differ from its outputs (decision 12 of the model formats plan): what
// an import makes of a Keras model that ends in softmax, whose loss reads the scores while
// predict() gives the probabilities. buildModel()'s `predictions` (the importers' alone) makes one
// by layers here; its file is the saved form with `predictions`, MODEL_FORMAT 2, which import()
// builds again. The losses, evaluate() and training read the outputs; predict(), the PyTorch
// export and the precision plans' passes give the predictions.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { checkCompile, resourcesOf } from "../../../src/model/compile.js";
import { modelFrom } from "../../../src/model/index.js";
import { exportBytes } from "../../helpers/models.js";

const L = gw.layers;

// A classifier of 3 classes: its output the scores, its prediction (where `predicting`) their
// softmax, an Activation layer after the output.
async function classifier(predicting = true) {
    const input = new L.Input({ "shape": [4] });
    const scores = new L.Dense({ "units": 3, "name": "scores" }).connect(new L.Dense({ "units": 8, "activation": "relu", "name": "hidden" }).connect(input));
    const probabilities = new L.Activation({ "activation": "softmax", "name": "probabilities" }).connect(scores);
    const options = { "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }) };
    const built = buildModel(options, { "predictions": predicting ? [probabilities] : null });
    return modelFrom(built, await resourcesOf(undefined, "a test"), checkCompile(undefined));
}

const inputs = () => new gw.data.Tensor(Float32Array.from({ "length": 12 }, (_, index) => Math.cos(index)), [3, 4]);

function dataset() {
    const samples = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(Float32Array.from({ "length": 4 }, (_, k) => Math.sin(index + k)), [4]),
        "y": new gw.data.Tensor(Float32Array.from({ "length": 3 }, (_, k) => (k === index % 3 ? 1 : 0)), [3])
    }), { "batch": 2 });
    samples.add(0, 1, 2, 3);
    return samples;
}

async function predicted(model, options = {}) {
    const x = inputs();
    const y = await model.predict(x, options);
    const values = Array.from(await y.data());
    x.dispose();
    y.dispose();
    return values;
}

function softmaxRows(scores, width) {
    const result = [];
    for (let row = 0; row < scores.length / width; row++) {
        const values = scores.slice(row * width, (row + 1) * width);
        const top = Math.max(...values);
        const exps = values.map((value) => Math.exp(value - top));
        const sum = exps.reduce((a, b) => a + b, 0);
        result.push(...exps.map((value) => value / sum));
    }
    return result;
}

const close = (actual, expected, tolerance = 1e-6) => actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) <= tolerance, `[${index}] ${value} != ${expected[index]}`));

// The header of a model file.
function headerOf(bytes) {
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    return JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
}

async function sameWeights(from, to) {
    const weights = await from.getWeights();
    await to.setWeights(weights, { "strict": true });
    Object.values(weights).forEach((tensor) => tensor.dispose());
}

test("predict() gives the predictions, and the losses, evaluate() and training read the outputs", async () => {
    const model = await classifier();
    const plain = await classifier(false);
    await sameWeights(model, plain);
    const scores = await predicted(plain);
    close(await predicted(model), softmaxRows(scores, 3));

    const [a, b] = await Promise.all([model.evaluate(dataset()), plain.evaluate(dataset())]);
    assert.deepEqual(a.losses, b.losses, "the loss of the scores, not of the probabilities");
    await model.fit(dataset(), { "epochs": 2 });
    await plain.fit(dataset(), { "epochs": 2 });
    const [trained, trainedPlain] = await Promise.all([model.getWeights(), plain.getWeights()]);
    for (const name of Object.keys(trained)) {
        assert.deepEqual(await trained[name].data(), await trainedPlain[name].data(), `${name} trains as without the prediction`);
    }
    [trained, trainedPlain].forEach((tensors) => Object.values(tensors).forEach((tensor) => tensor.dispose()));
    await Promise.all([model.dispose(), plain.dispose()]);
});

test("a file with predictions is format 2 and imports with them; one without is format 1", async () => {
    const model = await classifier();
    const bytes = await exportBytes(model);
    const header = headerOf(bytes);
    assert.equal(header.format, 2);
    assert.deepEqual(Object.keys(header.model.predictions), ["inference", "master"]);
    assert.equal(header.model.predictions.master, null);
    const loaded = await gw.model.import(bytes);
    assert.deepEqual(await predicted(loaded), await predicted(model));
    assert.ok(loaded.summary().layers.some((layer) => layer.name === "probabilities"), "the summary of a loaded model has the prediction's layer");
    const checkpoint = await gw.model.import(await exportBytes(model, { "optimizer": true }));
    await checkpoint.fit(dataset(), { "epochs": 1 });
    // A quantized file moves the description's nodes, the predictions with them.
    const quantized = await gw.model.import(await exportBytes(model, { "quantize": "int8" }));
    close(await predicted(quantized), await predicted(model), 0.05);
    const plain = await classifier(false);
    assert.equal(headerOf(await exportBytes(plain)).format, 1);
    await Promise.all([model, loaded, checkpoint, quantized, plain].map((each) => each.dispose()));
});

test("precision plans carry the predictions into every pass, the master pass too", async () => {
    const model = await classifier();
    const planned = await gw.precision.apply(model, { "weights": { "hidden/kernel": "float16", "scores/kernel": "float16" } });
    for (const weights of ["declared", "master"]) {
        const values = await predicted(planned, { weights });
        for (let row = 0; row < 3; row++) {
            const sum = values.slice(3 * row, 3 * row + 3).reduce((a, b) => a + b, 0);
            assert.ok(Math.abs(sum - 1) < 1e-3, `probabilities with the ${weights} weights`);
        }
    }
    close(await predicted(planned, { "weights": "master" }), await predicted(model), 1e-6);
    const narrow = await gw.model.import(await exportBytes(model), { "compile": { "precision": "float16" } });
    const values = await predicted(narrow);
    assert.ok(Math.abs(values.slice(0, 3).reduce((a, b) => a + b, 0) - 1) < 1e-2, "compile.precision keeps them too");
    await Promise.all([model, planned, narrow].map((each) => each.dispose()));
});

// The model.py of a model's PyTorch export.
async function moduleOf(model) {
    const chunks = [];
    await model.export((chunk, file) => {
        if (file === "model.py") {
            chunks.push(chunk);
        }
    }, { "format": "pytorch" });
    return new TextDecoder().decode(new Uint8Array(chunks.flatMap((chunk) => [...chunk])));
}

test("the PyTorch export's forward() gives the predictions", async () => {
    const [model, plain] = await Promise.all([classifier(), classifier(false)]);
    assert.match(await moduleOf(model), /softmax/, "the activation is back in the module");
    assert.doesNotMatch(await moduleOf(plain), /softmax/, "which a model without it does not have");
    await Promise.all([model.dispose(), plain.dispose()]);
});
