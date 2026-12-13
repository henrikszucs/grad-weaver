// gw.model.import() of an ONNX file (src/model/onnx/import/): a GradWeaver model exported to ONNX
// and imported again predicts the same, bit for bit on the CPU, for every model the export is
// tested on (but the activations made of expm1 and log1p, which ONNX lacks and the export writes
// as formulas: within float32 precision); the variables keep their initializers' names and their
// `sources` go into a .gw and back; an import fine-tunes, its Dropout active in training alone;
// files as other tools write them (channels first, kernels [out, in, ...], Gemm's transB, named
// dimensions, int64 inputs, external data); what is refused, by name; readTensors() and
// importWeights() of the initializers.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { INTERNALS } from "../../../src/model/model.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { arrayDataset } from "../../helpers/models.js";
import { ONNX_CASES } from "../../helpers/onnx-cases.js";
import { attribute, onnxFile } from "./onnx-files.js";

const L = gw.layers;
// ONNX has no expm1 and log1p, which these activations are made of: the export writes formulas.
const INEXACT = new Set(["dense-elu", "dense-selu", "dense-softplus", "dense-mish"]);

async function exported(model, options = {}) {
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk), { "format": "onnx", ...options });
    return Uint8Array.from(chunks.flatMap((chunk) => [...chunk]));
}

const valuesOf = async (tensor) => {
    const values = await tensor.data();
    tensor.dispose();
    return values;
};

const samples = (count, shape, dtype = "float32") => {
    const size = count * shape.reduce((a, b) => a * b, 1);
    const values = dtype === "int32" ? Int32Array.from({ "length": size }, (_, index) => index % 7) : Float32Array.from({ "length": size }, (_, index) => Math.sin(index * 1.3) * 2);
    return new gw.data.Tensor(values, [count, ...shape], { dtype });
};

// The transposes a model's prediction runs.
const transposesOf = (model) => {
    const { built } = model[INTERNALS]();
    return [...neededNodes(built.predict.fetches, [])].filter((node) => node.op === "transpose").length;
};

const classifier = () => {
    const input = new L.Input({ "shape": [6, 6, 2], "name": "image" });
    const features = new L.Flatten().connect(new L.Conv2D({ "filters": 3, "kernelSize": 3, "padding": "same", "activation": "relu", "name": "conv" }).connect(input));
    return gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 4, "name": "scores" }).connect(features)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
};

test("a model exported to ONNX and imported again predicts the same, bit for bit on the CPU", async () => {
    for (const [name, [shape, make, dtype = "float32"]] of Object.entries(ONNX_CASES)) {
        const input = new L.Input({ shape, dtype });
        const model = await gw.model.create({ "inputs": [input], "outputs": [make(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
        const back = await gw.model.import(await exported(model));
        const x = samples(3, shape, dtype);
        const [expected, actual] = [await valuesOf(await model.predict(x)), await valuesOf(await back.predict(x))];
        if (INEXACT.has(name)) {
            expected.forEach((value, index) => assert.ok(Math.abs(value - actual[index]) <= 1e-6 * Math.max(1, Math.abs(value)), `${name}: ${actual[index]} for ${value}`));
        } else {
            assert.ok(expected.every((value, index) => Object.is(value, actual[index])), `${name}: not the same values`);
        }
        // The transposes the export writes around each convolution and pool cancel on the way back
        // (a resize is a product between transposes of its own, as the export writes it).
        if (/^(conv|depthwise|separable|pool|global|batchnorm|transpose-|padding|cnn)/.test(name)) {
            assert.equal(transposesOf(back), transposesOf(model), `${name}: the transposes`);
        }
        x.dispose();
        await Promise.all([model.dispose(), back.dispose()]);
    }
});

test("an imported model's variables keep their initializers' names, and their sources go into a .gw and come back", async () => {
    const model = await classifier();
    const back = await gw.model.import(await exported(model));
    const names = ["conv/bias", "conv/kernel", "scores/bias", "scores/kernel"];
    const weights = await back.getWeights();
    assert.deepEqual(Object.keys(weights).sort(), names);
    Object.values(weights).forEach((tensor) => tensor.dispose());
    const sources = back[INTERNALS]().built.parts.sources;
    assert.deepEqual(Object.keys(sources).sort(), names);
    assert.deepEqual(sources["conv/kernel"], { "name": "conv/kernel", "permutation": [0, 1, 2, 3] });
    const chunks = [];
    await back.export((chunk) => chunks.push(chunk));
    const again = await gw.model.import(Uint8Array.from(chunks.flatMap((chunk) => [...chunk])));
    assert.deepEqual(again[INTERNALS]().built.parts.sources, sources);
    await Promise.all([model.dispose(), back.dispose(), again.dispose()]);
});

test("an imported model fine-tunes with fit(), its Dropout active in the training pass alone", async () => {
    const input = new L.Input({ "shape": [6] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 2 }).connect(new L.Dropout({ "rate": 0.5 }).connect(input))], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    const bytes = await exported(model);
    await model.dispose();
    // Without losses it predicts, and does not train.
    const predicting = await gw.model.import(bytes);
    const rows = Array.from({ "length": 8 }, (_, row) => ({ "x": Array.from({ "length": 6 }, (_, column) => Math.sin(row * 6 + column)), "y": [row % 3, (row + 1) % 2] }));
    const dataset = () => arrayDataset(rows, { "batch": 8 });
    await assert.rejects(predicting.fit(dataset(), { "epochs": 1 }), /this model has no losses/);
    await predicting.dispose();
    const x = new gw.data.Tensor(Float32Array.from(rows.flatMap((row) => row.x)), [8, 6]);
    // PyTorch's exporter leaves Dropout out; a file with one (this) drops in training.
    const onnxDropout = await onnxFile({
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 6] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 2] }],
        "build": (graph) => {
            const w = graph.variable("fc.weight", [6, 2], "float32", async () => Float32Array.from({ "length": 12 }, (_, index) => (index - 6) / 10));
            const dropped = graph.node("Dropout", ["x", graph.constant(new Float32Array([0.5]), [], "float32")]);
            graph.node("MatMul", [dropped, w], {}, { "named": "y" });
        }
    });
    const trained = await gw.model.import(onnxDropout["model.onnx"], { "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 }) });
    const { built } = trained[INTERNALS]();
    assert.ok(built.graph.nodes.some((node) => node.op === "randomUniform"), "the training pass draws");
    const first = await valuesOf(await trained.predict(x));
    assert.deepEqual(await valuesOf(await trained.predict(x)), first, "inference does not drop");
    const losses = [];
    await trained.fit(dataset(), { "epochs": 20, "callbacks": { "onEpochEnd": (epoch, logs) => losses.push(logs.losses.train[0]) } });
    assert.ok(losses.at(-1) < losses[0], `the loss falls: ${losses[0]} to ${losses.at(-1)}`);
    assert.ok(trained[INTERNALS]().built.graph.getVariable("fc/weight").trainable);
    x.dispose();
    await trained.dispose();
});

// A convolution of an image channels first ([channels, size, size]) with a kernel [out, in, 3, 3],
// pads 1, a bias, ReLU, flattened channels first, by a matrix [units, features] transposed, plus
// its bias: what PyTorch's Conv2d, ReLU, Flatten and Linear compute.
function reference(x, kernel, bias, matrix, matrixBias, { channels, size, out, units }) {
    const features = [];
    for (let o = 0; o < out; o++) {
        for (let row = 0; row < size; row++) {
            for (let column = 0; column < size; column++) {
                let sum = bias[o];
                for (let c = 0; c < channels; c++) {
                    for (let i = 0; i < 3; i++) {
                        for (let j = 0; j < 3; j++) {
                            const [r, s] = [row + i - 1, column + j - 1];
                            sum += r < 0 || s < 0 || r >= size || s >= size ? 0 : x[(c * size + r) * size + s] * kernel[((o * channels + c) * 3 + i) * 3 + j];
                        }
                    }
                }
                features.push(Math.max(sum, 0));
            }
        }
    }
    return Array.from({ "length": units }, (_, unit) => features.reduce((sum, feature, index) => sum + feature * matrix[unit * features.length + index], matrixBias[unit]));
}

test("a file as PyTorch writes it: channels first, a kernel [out, in, h, w] and Gemm's transB laid out once, in sources", async () => {
    const dims = { "channels": 2, "size": 4, "out": 3, "units": 2 };
    const values = (count, scale) => Float32Array.from({ "length": count }, (_, index) => Math.cos(index * scale) / 2);
    const [kernel, bias, matrix, matrixBias] = [values(54, 0.7), values(3, 1.1), values(96, 0.3), values(2, 2.3)];
    const files = await onnxFile({
        "inputs": [{ "name": "input", "dtype": "float32", "dims": ["batch", 2, 4, 4] }],
        "outputs": [{ "name": "output", "dtype": "float32", "dims": ["batch", 2] }],
        "build": (graph) => {
            const conv = graph.node("Conv", ["input", graph.variable("conv.weight", [3, 2, 3, 3], "float32", async () => kernel), graph.variable("conv.bias", [3], "float32", async () => bias)], {
                "kernel_shape": attribute.ints([3, 3]), "pads": attribute.ints([1, 1, 1, 1]), "strides": attribute.ints([1, 1])
            });
            const flat = graph.node("Flatten", [graph.node("Relu", [conv])], { "axis": attribute.int(1) });
            graph.node("Gemm", [flat, graph.variable("fc.weight", [2, 48], "float32", async () => matrix), graph.variable("fc.bias", [2], "float32", async () => matrixBias)], { "transB": attribute.int(1) }, { "named": "output" });
        }
    });
    const model = await gw.model.import(files["model.onnx"]);
    const x = samples(2, [2, 4, 4]);
    const actual = await valuesOf(await model.predict(x));
    const all = await x.data();
    for (let sample = 0; sample < 2; sample++) {
        const expected = reference(all.subarray(sample * 32, (sample + 1) * 32), kernel, bias, matrix, matrixBias, dims);
        expected.forEach((value, index) => assert.ok(Math.abs(value - actual[sample * 2 + index]) < 1e-5, `${actual[sample * 2 + index]} for ${value}`));
    }
    const { sources } = model[INTERNALS]().built.parts;
    assert.deepEqual(sources["conv/weight"], { "name": "conv.weight", "permutation": [2, 3, 1, 0] });
    assert.deepEqual(sources["fc/weight"], { "name": "fc.weight", "permutation": [1, 0] });
    assert.deepEqual(model[INTERNALS]().built.graph.getVariable("conv/weight").shape, [3, 3, 2, 3]);
    x.dispose();
    await model.dispose();
});

test("named dimensions take their sizes from `shapes`; int64 inputs are int32; what is not read is refused by name", async () => {
    const weight = Float32Array.from({ "length": 12 }, (_, index) => index / 7);
    const tokens = (opset = 18) => onnxFile({
        opset,
        "inputs": [{ "name": "tokens", "dtype": "float32", "dims": ["batch", "sequence", 4] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", "sequence", 3] }],
        "build": (graph) => graph.node("MatMul", ["tokens", graph.variable("proj.weight", [4, 3], "float32", async () => weight)], {}, { "named": "y" })
    });
    const file = (await tokens())["model.onnx"];
    await assert.rejects(gw.model.import(file), /input "tokens" has the dimension "sequence", whose size the option "shapes" gives: \{ "shapes": \{ "tokens": \[null, 128, 4\] \} \}/);
    await assert.rejects(gw.model.import(file, { "shapes": { "words": [null, 5, 4] } }), /"shapes" names "words", which is not an input of the file \("tokens"\)/);
    const model = await gw.model.import(file, { "shapes": { "tokens": [null, 5, 4] } });
    const x = samples(2, [5, 4]);
    const [actual, all] = [await valuesOf(await model.predict(x)), await x.data()];
    assert.ok(Math.abs(actual[4] - [0, 1, 2, 3].reduce((sum, k) => sum + all[4 + k] * weight[k * 3 + 1], 0)) < 1e-6);
    x.dispose();
    await model.dispose();
    await assert.rejects(gw.model.import((await tokens(10))["model.onnx"], { "shapes": { "tokens": [null, 5, 4] } }), /opset 10, and opsets 11 to 23 are read: convert it with onnx\.version_converter/);

    const unknown = await onnxFile({
        "domains": { "com.microsoft": 1 },
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 3] }],
        "outputs": [{ "name": "y", "dtype": "int64", "dims": ["batch", 2] }],
        "build": (graph) => {
            graph.node("NonZero", [graph.node("FastGelu", ["x"])], {}, { "named": "y" });
        }
    });
    await assert.rejects(gw.model.import(unknown["model.onnx"]), /the file has ops that are not read: FastGelu \("FastGelu"\), NonZero \("y"\)/);

    const embedding = await onnxFile({
        "inputs": [{ "name": "ids", "dtype": "int64", "dims": ["batch", 3] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 3, 2] }],
        "build": (graph) => graph.node("Gather", [graph.variable("table.weight", [5, 2], "float32", async () => Float32Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])), "ids"], {}, { "named": "y" })
    });
    const embedded = await gw.model.import(embedding["model.onnx"]);
    assert.ok(embedded.diagnostics().some(({ code }) => code === "import-int64-input"));
    const ids = new gw.data.Tensor(Int32Array.from([4, 0, -1]), [1, 3], { "dtype": "int32" });
    // A negative index counts from the end, as ONNX's Gather does.
    assert.deepEqual([...await valuesOf(await embedded.predict(ids))], [8, 9, 0, 1, 8, 9]);
    ids.dispose();
    await embedded.dispose();
});

test("an ONNX file's initializers: readTensors() and importWeights(), external data through `files`", async () => {
    const model = await classifier();
    const files = await onnxFile({
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 3] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 2] }],
        "limit": 0,
        "build": (graph) => graph.node("MatMul", ["x", graph.variable("w", [3, 2], "float32", async () => Float32Array.from([1, 2, 3, 4, 5, 6]))], {}, { "named": "y" })
    });
    assert.ok(files["model.onnx.data"].length >= 24);
    await assert.rejects(gw.data.readTensors(files["model.onnx"]), /Tensor "w" of the ONNX file is in "model\.onnx\.data", beside it: give \{ files: \(name\) => source \}/);
    const given = (name) => files[name];
    const { tensors } = await gw.data.readTensors(files["model.onnx"], { "files": given });
    assert.deepEqual([...await valuesOf(tensors.w)], [1, 2, 3, 4, 5, 6]);
    const external = await gw.model.import(files["model.onnx"], { "files": given });
    const x = new gw.data.Tensor(Float32Array.from([1, 0, -1]), [1, 3]);
    assert.deepEqual([...await valuesOf(await external.predict(x))], [-4, -4]);
    x.dispose();
    await external.dispose();

    // A model's own ONNX file gives its weights back to a model of the same layers.
    const fresh = await classifier();
    await fresh.importWeights(await exported(model));
    const image = samples(2, [6, 6, 2]);
    assert.deepEqual(await valuesOf(await fresh.predict(image)), await valuesOf(await model.predict(image)));
    image.dispose();
    await Promise.all([model.dispose(), fresh.dispose()]);
});

test("the layout pass: a residual block channels first runs one transpose, channels last none, with the same values", async () => {
    const values = (count, scale) => Float32Array.from({ "length": count }, (_, index) => Math.cos(index * scale) / 3);
    const files = await onnxFile({
        "inputs": [{ "name": "image", "dtype": "float32", "dims": ["batch", 3, 8, 8] }],
        "outputs": [{ "name": "scores", "dtype": "float32", "dims": ["batch", 2] }],
        "build": (graph) => {
            const pads = { "kernel_shape": attribute.ints([3, 3]), "pads": attribute.ints([1, 1, 1, 1]) };
            const conv1 = graph.node("Conv", ["image", graph.variable("conv1.weight", [4, 3, 3, 3], "float32", async () => values(108, 0.7))], pads);
            const norm = graph.node("BatchNormalization", [conv1, ...["weight", "bias", "running_mean", "running_var"].map((name, index) => graph.variable(`bn1.${name}`, [4], "float32", async () => values(4, index + 1).map((value) => (index === 3 ? 1 + value * value : value))))]);
            const pooled = graph.node("MaxPool", [graph.node("Relu", [norm])], { "kernel_shape": attribute.ints([2, 2]), "strides": attribute.ints([2, 2]) });
            const conv2 = graph.node("Conv", [pooled, graph.variable("conv2.weight", [4, 4, 3, 3], "float32", async () => values(144, 0.3)), graph.variable("conv2.bias", [4], "float32", async () => values(4, 2))], pads);
            const joined = graph.node("Relu", [graph.node("Add", [conv2, pooled])]);
            const flat = graph.node("Flatten", [graph.node("GlobalAveragePool", [joined])]);
            graph.node("Gemm", [flat, graph.variable("fc.weight", [2, 4], "float32", async () => values(8, 1.9)), graph.variable("fc.bias", [2], "float32", async () => values(2, 0.4))], { "transB": attribute.int(1) }, { "named": "scores" });
        }
    });
    const first = await gw.model.import(files["model.onnx"]);
    const last = await gw.model.import(files["model.onnx"], { "channels": "last" });
    assert.equal(transposesOf(first), 1, "the input's, to channels last");
    assert.equal(transposesOf(last), 0);
    const x = samples(2, [3, 8, 8]);
    const all = await x.data();
    // The same images channels last: [2, 8, 8, 3].
    const moved = new gw.data.Tensor(Float32Array.from({ "length": all.length }, (_, index) => {
        const [sample, rest] = [Math.floor(index / 192), index % 192];
        const [position, channel] = [Math.floor(rest / 3), rest % 3];
        return all[sample * 192 + channel * 64 + position];
    }), [2, 8, 8, 3]);
    assert.deepEqual(await valuesOf(await last.predict(moved)), await valuesOf(await first.predict(x)));
    await assert.rejects(gw.model.import(files["model.onnx"], { "channels": "nhwc" }), /"channels" must be "first"/);
    x.dispose();
    moved.dispose();
    await Promise.all([first.dispose(), last.dispose()]);
});
