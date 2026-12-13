// Other tools' files, both ways: a model trained here exported to ONNX and imported again (the same
// predictions, bit for bit), and to Keras and TensorFlow.js; a Keras model loaded whole from its
// .keras, predicting what Keras predicted and training on; a PyTorch state dict (.pt) looked into
// and loaded into the same network built here. Runs in Node, in a few seconds.
//
// Run it:  node examples/getting-started/13-formats/main.mjs
//
// make_keras.py and make_pytorch.py made the files it reads: model.keras with keras.json, and
// model.pt with pytorch.json (a few inputs, and what each tool gave them). They are committed, so
// neither Keras nor PyTorch is needed here.

import { readFile } from "node:fs/promises";
import gw from "gradweaver";

const here = (name) => new URL(name, import.meta.url);
const read = async (name) => new Uint8Array(await readFile(here(name)));
const json = async (name) => JSON.parse(await readFile(here(name), "utf8"));
const largest = (values) => Math.max(...values.map(Math.abs));

// A file's chunks, by file, as export() gives them to its callback.
async function exported(model, options) {
    const files = {};
    await model.export((chunk, file) => {
        files[file] = [...files[file] ?? [], chunk];
    }, options);
    return Object.fromEntries(Object.entries(files).map(([file, chunks]) => {
        const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
        chunks.reduce((at, chunk) => (bytes.set(chunk, at), at + chunk.length), 0);
        return [file, bytes];
    }));
}

// --- 1. A model of ours, out to ONNX and back -------------------------------------------------

// Random numbers from a seed (the mulberry32 generator), so that every run prints the same.
function randomNumbers(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

// Points inside or outside a circle.
const random = randomNumbers(7);
const points = Array.from({ "length": 256 }, () => [random() * 2 - 1, random() * 2 - 1]);
const samples = points.map(([a, b]) => ({ "x": [a, b], "y": [a * a + b * b < 0.5 ? 1 : 0] }));
const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [2]), "y": new gw.data.Tensor(y, [1]) }), { "batch": 32 });
dataset.add(...samples);

const input = new gw.layers.Input({ "shape": [2], "name": "point" });
const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "name": "hidden" }).connect(input);
const model = await gw.model.create({
    "inputs": [input],
    "outputs": [new gw.layers.Dense({ "units": 1, "name": "inside" }).connect(hidden)],
    "losses": [new gw.losses.BinaryCrossEntropy()],
    "metrics": [new gw.metrics.BinaryAccuracy({ "name": "accuracy" })],
    "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 })
});
await model.fit(dataset, { "epochs": 15 });
console.log(`trained: accuracy ${(await model.evaluate(dataset)).metrics[0].toFixed(3)}`);

// ONNX: model.onnx, what predict() computes, which ONNX Runtime runs (Python, the browser, phones).
const onnx = await exported(model, { "format": "onnx" });
const fromOnnx = await gw.model.import(onnx["model.onnx"]);
const probe = new gw.data.Tensor([0, 0, 0.9, 0.9, -0.3, 0.5], [3, 2]);
const [ours, again] = [await (await model.predict(probe)).data(), await (await fromOnnx.predict(probe)).data()];
console.log(`ONNX: ${onnx["model.onnx"].length} bytes; imported again it predicts the same: ${ours.every((value, index) => Object.is(value, again[index]))}`);

// Keras and TensorFlow.js: the layers as their configuration, which Keras's load_model() and
// TensorFlow.js's tf.loadLayersModel() read.
const keras = await exported(model, { "format": "keras" });
const tfjs = await exported(model, { "format": "tfjs" });
console.log(`Keras: model.keras, ${keras["model.keras"].length} bytes; TensorFlow.js: ${Object.keys(tfjs).join(" and ")}`);
await fromOnnx.dispose();

// --- 2. A Keras model, loaded whole ------------------------------------------------------------

// model.keras holds the layers, their weights and the compile settings (Adam, a cross-entropy):
// the model is made of GradWeaver's layers, and trains on as Keras would.
const fromKeras = await gw.model.import(await read("model.keras"));
console.log(`${fromKeras.summary()}`);
const kerasCheck = await json("keras.json");
const kerasInputs = new gw.data.Tensor(kerasCheck.inputs.flat(), [2, 4]);
const probabilities = await (await fromKeras.predict(kerasInputs)).data();
console.log(`Keras: largest difference from Keras's probabilities ${largest([...probabilities].map((value, index) => value - kerasCheck.probabilities.flat()[index])).toExponential(1)}`);

// It goes on training with the file's optimizer: a few epochs on new data of the same task.
const more = new gw.data.Dataset(async (index) => {
    const values = Array.from({ "length": 4 }, (_, at) => Math.sin(index * 4 + at) * 1.5);
    return { "x": new gw.data.Tensor(values, [4]), "y": new gw.data.Tensor(Int32Array.of(values.slice(0, 3).indexOf(Math.max(...values.slice(0, 3)))), [], { "dtype": "int32" }) };
}, { "batch": 16 });
more.add(...Array.from({ "length": 64 }, (_, index) => index));
const before = (await fromKeras.evaluate(more)).metrics[0];
await fromKeras.fit(more, { "epochs": 10 });
console.log(`Keras model fine-tuned: accuracy ${before.toFixed(3)} -> ${(await fromKeras.evaluate(more)).metrics[0].toFixed(3)}`);
await fromKeras.dispose();

// --- 3. A PyTorch state dict -------------------------------------------------------------------

// readTensors() looks into any of the formats: here torch.save()'s zip, read without Python and
// without running its pickle.
const { tensors } = await gw.data.readTensors(await read("model.pt"));
console.log(`model.pt: ${Object.entries(tensors).map(([key, tensor]) => `${key} [${tensor.shape.join(", ")}]`).join(", ")}`);
Object.values(tensors).forEach((tensor) => tensor.dispose());

// The same network as make_pytorch.py's nn.Sequential, its weights in PyTorch's layout: Linear's
// weight [out, in] is our kernel [in, out]; `names` says which keys are each layer's.
const features = new gw.layers.Input({ "shape": [4] });
const first = new gw.layers.Dense({ "units": 8, "activation": "relu", "name": "first" }).connect(features);
const network = await gw.model.create({ "inputs": [features], "outputs": [new gw.layers.Dense({ "units": 3, "name": "second" }).connect(first)], "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD() });
await network.importWeights(await read("model.pt"), { "layout": "pytorch", "names": { "first": "0", "second": "2" } });
const pytorchCheck = await json("pytorch.json");
const scores = await (await network.predict(new gw.data.Tensor(pytorchCheck.inputs.flat(), [2, 4]))).data();
console.log(`PyTorch: largest difference from PyTorch's scores ${largest([...scores].map((value, index) => value - pytorchCheck.scores.flat()[index])).toExponential(1)}`);
await Promise.all([model.dispose(), network.dispose()]);
