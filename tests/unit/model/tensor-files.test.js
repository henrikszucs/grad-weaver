// What step 1, part b, of the model formats plan adds to reading and writing files: Blob sources
// (read a slice at a time, the bytes of tensors no one wants passed over without being read), the
// reader of parts at any offset, the format told from a file's first bytes or named by `format`
// (and what a file of no format read here is said to look like), gw.data.readTensors() of a
// safetensors file and of a GradWeaver model file, and export()'s options held to its format.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { partReader } from "../../../src/model/file/part-reader.js";
import { writeSafetensors } from "../../../src/model/safetensors/index.js";
import { concatBytes, exportBytes } from "../../helpers/models.js";

const L = gw.layers;

function dense(units = [4, 2]) {
    const input = new L.Input({ "shape": [3] });
    let last = input;
    units.forEach((count, index) => {
        last = new L.Dense({ "units": count, "name": `layer${index}` }).connect(last);
    });
    return gw.model.create({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
}

async function safetensorsOf(tensors) {
    const chunks = [];
    const list = Object.entries(tensors).map(([key, values]) => ({ key, "dtype": "float32", "shape": [values.length], "values": async () => Float32Array.from(values) }));
    for await (const chunk of writeSafetensors(list, { "note": "made here" })) {
        chunks.push(chunk);
    }
    return concatBytes(chunks);
}

// A Blob of `bytes` that notes the ranges read from it.
function notedBlob(bytes) {
    const reads = [];
    const blob = new Blob([bytes]);
    return {
        reads,
        "size": blob.size,
        "slice": (start, end) => {
            reads.push([start, end]);
            return blob.slice(start, end);
        },
        "arrayBuffer": () => blob.arrayBuffer()
    };
}

const valuesOf = async (tensors) => Object.fromEntries(await Promise.all(Object.entries(tensors).map(async ([key, tensor]) => [key, Array.from(await tensor.data())])));
const freeAll = (tensors) => Object.values(tensors).forEach((tensor) => tensor.dispose());

test("import(), importWeights() and readTensors() read a Blob, a slice at a time", async () => {
    const source = await dense([1100, 1000]);
    const bytes = await exportBytes(source);
    assert.ok(bytes.length > 4 * 1024 * 1024, "larger than a slice");
    const loaded = await gw.model.import(new Blob([bytes]));
    const target = await dense([1100, 1000]);
    const blob = notedBlob(bytes);
    await target.importWeights(blob);
    assert.ok(blob.reads.length > 1, "read in slices");
    const [a, b, c] = await Promise.all([source, loaded, target].map((model) => model.getWeights()));
    assert.deepEqual(await valuesOf(b), await valuesOf(a));
    assert.deepEqual(await valuesOf(c), await valuesOf(a));
    const { tensors } = await gw.data.readTensors(new Blob([bytes]), { "names": ["layer1/bias"] });
    assert.deepEqual(Array.from(await tensors["layer1/bias"].data()), Array.from(await a["layer1/bias"].data()));
    [a, b, c, tensors].forEach(freeAll);
    await Promise.all([source, loaded, target].map((model) => model.dispose()));
});

test("the bytes of a Blob's tensors that no one wants are passed over without being read", async () => {
    const bytes = await safetensorsOf({ "big": new Array(3 * 1024 * 1024).fill(1), "small": [7, 8] });
    const blob = notedBlob(bytes);
    const { tensors } = await gw.data.readTensors(blob, { "names": ["small"] });
    assert.deepEqual(Array.from(await tensors.small.data()), [7, 8]);
    const read = blob.reads.reduce((sum, [start, end]) => sum + end - start, 0);
    assert.ok(read < 4 * 1024 * 1024 + 1024, `read ${read} of ${bytes.length} bytes`);
    freeAll(tensors);
});

test("a reader of parts reads a Uint8Array or a Blob at any offset, and refuses a stream", async () => {
    const bytes = Uint8Array.from({ "length": 100 }, (_, index) => index);
    for (const source of [bytes, new Blob([bytes])]) {
        const parts = partReader(source, "test file");
        assert.equal(parts.size, 100);
        assert.deepEqual(Array.from(await parts.read(90, 4, "its tail")), [90, 91, 92, 93]);
        assert.deepEqual(Array.from(await parts.read(3, 0, "nothing")), []);
        await assert.rejects(parts.read(98, 4, "its tail"), /The test file ends in its tail; it is truncated/);
        await assert.rejects(parts.read(-1, 4, "a part"), /names a part at an invalid place; it is damaged/);
    }
    assert.throws(() => partReader(new Blob([bytes]).stream(), "zip archive"), /A zip archive is read from a Uint8Array or a Blob/);
});

test("a file's format is told from its first bytes, or named by `format`, and a file of none is described", async () => {
    const model = await dense();
    const modelFile = await exportBytes(model);
    const weights = await safetensorsOf({ "layer0.bias": [1, 2, 3, 4] });
    await assert.rejects(gw.model.import(weights), /model\.import\(\) reads a GradWeaver model file, an ONNX file, a Keras file, an HDF5 file \(Keras's \.weights\.h5 or \.h5\) or TensorFlow\.js's model\.json, and this is a safetensors file: it holds weights, which Model\.importWeights\(\) reads/);
    await assert.rejects(gw.model.import(modelFile, { "format": "savedmodel" }), /model\.import\(\): "format" must be "gradweaver", "onnx", "keras", "hdf5" or "tfjs"/);
    await assert.rejects(model.importWeights(modelFile, { "format": "safetensors" }), /The safetensors file is damaged/, "a named format is read as that format");
    await (await gw.model.import(modelFile, { "format": "gradweaver" })).dispose();
    const looks = [
        ["PK\u0003\u0004rest of a zip", /a zip archive of none of them/],
        ["\u0080\u0002}q\u0000(rest of a pickle", /a Python pickle \(as PyTorch's files before version 1\.6 are\)/],
        // Told as TensorFlow.js's model.json, which readTensors() does not read.
        ["  {\"modelTopology\": 1}", /TensorFlow\.js's model\.json\./],
        ["\u0001\u0002\u0003\u0004 neither", /none of them: its first bytes are 01 02 03 04 20 6e 65 69/]
    ];
    // NumPy's magic is read as a .npy, and HDF5's signature as HDF5 (Keras's weights), which the rest of these bytes is not.
    await assert.rejects(gw.data.readTensors(Uint8Array.from("\u0093NUMPY\u0001\u0000rest", (character) => character.charCodeAt(0))), /The NumPy \.npy file is damaged/);
    await assert.rejects(gw.data.readTensors(Uint8Array.from("\u0089HDF\r\n\u001a\nrest of it", (character) => character.charCodeAt(0))), /The HDF5 file is damaged|truncated/);
    // An ONNX ModelProto's start (an IR version, a producer) is read as ONNX, whose graph this lacks.
    await assert.rejects(gw.data.readTensors(Uint8Array.from("\u0008\u0008\u0012\u0007pytorch", (character) => character.charCodeAt(0))), /The ONNX file is damaged: it has no IR version or no graph/);
    for (const [text, message] of looks) {
        const bytes = Uint8Array.from(text, (character) => character.charCodeAt(0));
        await assert.rejects(gw.data.readTensors(bytes), new RegExp(`readTensors\\(\\) reads a GradWeaver model file, a safetensors file, a PyTorch file, the index of a sharded checkpoint, an ONNX file, a Keras file, an HDF5 file \\(Keras's \\.weights\\.h5 or \\.h5\\), a NumPy \\.npy file or a NumPy \\.npz file, and this is ${message.source}`));
    }
    await assert.rejects(gw.data.readTensors(weights, { "format": "tfjs" }), /readTensors\(\): "format" must be "gradweaver", "safetensors", "pytorch", "sharded", "onnx", "keras", "hdf5", "npy" or "npz"/);
    await assert.rejects(gw.data.readSafetensors(weights, { "format": "gradweaver" }), /"format" can only be "safetensors"/);
    await model.dispose();
});

test("readTensors() gives a safetensors file's tensors and metadata, and a model file's weights by name, its optimizer state left out", async () => {
    const weights = await safetensorsOf({ "a": [1, 2], "b": [3] });
    const file = await gw.data.readTensors(weights);
    assert.deepEqual(await valuesOf(file.tensors), { "a": [1, 2], "b": [3] });
    assert.deepEqual(file.metadata, { "note": "made here" });
    assert.deepEqual(file.skipped, []);
    freeAll(file.tensors);

    const model = await dense();
    // A step of training, so that Adam has moments for the checkpoint to hold.
    const dataset = new gw.data.Dataset(async () => ({ "x": new gw.data.Tensor([1, 2, 3], [3]), "y": new gw.data.Tensor([0, 1], [2]) }), { "batch": 1 });
    dataset.add(0, 1);
    await model.fit(dataset, { "epochs": 1 });
    const checkpoint = await gw.data.readTensors(await exportBytes(model, { "optimizer": true }));
    const expected = await model.getWeights();
    assert.deepEqual(Object.keys(checkpoint.tensors).sort(), Object.keys(expected).sort(), "the weights, not Adam's moments");
    assert.deepEqual(await valuesOf(checkpoint.tensors), await valuesOf(expected));
    assert.deepEqual(checkpoint.metadata, {});
    [checkpoint.tensors, expected].forEach(freeAll);
    await model.dispose();
});

test("export() refuses an option its format does not use", async () => {
    const model = await dense();
    const ignore = () => {};
    await assert.rejects(model.export(ignore, { "format": "pytorch", "optimizer": false }), /export\(\): "optimizer" is not an option of format "pytorch", which takes "quantize" and "weights"/);
    await assert.rejects(model.export(ignore, { "format": "pytorch", "optimizer": true }), /a checkpoint \(optimizer: true\) is a GradWeaver file/);
    await assert.rejects(model.export(ignore, { "format": "savedmodel" }), /export\(\): "format" must be "gradweaver", "pytorch", "onnx", "keras" or "tfjs"/);
    await model.export(ignore, { "format": "pytorch", "quantize": "int8" });
    await model.export(ignore, { "optimizer": true });
    await model.dispose();
});
