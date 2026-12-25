// Bugs fixed in gw.model.import() and importWeights() of other tools' files, each with its test.

import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { residualFile } from "../../helpers/onnx-models.js";

test("an ONNX file in a Node Buffer at an odd offset of a larger buffer (a small file's) imports", async () => {
    const bytes = await residualFile();
    const larger = new Uint8Array(bytes.length + 5);
    larger.set(bytes, 1);
    // A Buffer's slice() is a view, so the tensors' bytes must be copied before they are read as floats.
    const model = await gw.model.import(Buffer.from(larger.buffer, 1, bytes.length));
    const x = new gw.data.Tensor(new Float32Array(192), [1, 3, 8, 8]);
    const scores = await model.predict(x);
    assert.equal((await scores.data()).length, 2);
    [x, scores].forEach((tensor) => tensor.dispose());
    await model.dispose();
});

// A Keras configuration of one layer after an input of `shape`, as a file holds it.
const sequential = (layer, shape = [null, 5, 3]) => ({ "class_name": "Sequential", "config": { "name": "s", "layers": [
    { "class_name": "InputLayer", "config": { "batch_input_shape": shape, "dtype": "float32", "name": "in" } }, layer
] } });

// Fixed gaps: Keras 2's recurrent layers all have "implementation", tf.keras 2 writes a
// BatchNormalization's axis as a list of one, and its optimizers have "jit_compile": each was
// refused as an option that is not read.
test("Keras 2's configurations are read: implementation, an axis as a list of one, jit_compile", async () => {
    const { buildStructure } = await import("../../../src/model/keras/structure.js");
    const { optimizerOf } = await import("../../../src/model/keras/compile.js");
    for (const layer of [{ "class_name": "LSTM", "config": { "name": "lstm", "units": 2, "implementation": 2 } }, { "class_name": "BatchNormalization", "config": { "name": "bn", "axis": [2] } }]) {
        const problems = [];
        buildStructure(sequential(layer), problems);
        assert.deepEqual(problems, []);
    }
    const problems = [];
    optimizerOf({ "class_name": "Adam", "config": { "learning_rate": 0.001, "jit_compile": true } }, problems);
    assert.deepEqual(problems, []);
});

// Fixed bugs: a class or an activation named as a member of every object ("toString",
// "constructor") was taken for an entry of the tables, and a call's own arguments
// (training=True) were dropped without a word.
test("a Keras file's names are looked up as entries only, and a call's arguments that are set are refused", async () => {
    const { buildStructure } = await import("../../../src/model/keras/structure.js");
    const listed = (configuration) => {
        const problems = [];
        buildStructure(configuration, problems);
        return problems;
    };
    assert.deepEqual(listed(sequential({ "class_name": "toString", "config": { "name": "t" } })), ["toString \"t\""]);
    assert.equal(listed(sequential({ "class_name": "Dense", "config": { "name": "d", "units": 2, "activation": "constructor" } })).length, 1);
    const functional = (kwargs) => ({ "class_name": "Functional", "config": { "name": "f", "layers": [
        { "class_name": "InputLayer", "name": "in", "config": { "batch_shape": [null, 4], "dtype": "float32", "name": "in" }, "inbound_nodes": [] },
        { "class_name": "Dropout", "name": "drop", "config": { "name": "drop", "rate": 0.5 }, "inbound_nodes": [{ "args": [{ "class_name": "__keras_tensor__", "config": { "keras_history": ["in", 0, 0] } }], kwargs }] }
    ], "input_layers": [["in", 0, 0]], "output_layers": [["drop", 0, 0]] } });
    assert.deepEqual(listed(functional({ "training": true })), ["Dropout \"drop\": its call's argument training"]);
    assert.deepEqual(listed(functional({ "training": false, "mask": null })), []);
});

// A fixed bug: only UpSampling2D has an "interpolation"; the others' default was Resize's own,
// linear, where Keras repeats.
test("Keras's UpSampling1D repeats its steps", async () => {
    const { buildStructure } = await import("../../../src/model/keras/structure.js");
    const problems = [];
    const { inputs, outputs } = buildStructure(sequential({ "class_name": "UpSampling1D", "config": { "name": "up", "size": 3 } }, [null, 5, 1]), problems);
    assert.deepEqual(problems, []);
    const model = await gw.model.create({ inputs, outputs });
    const x = new gw.data.Tensor([0, 1, 2, 3, 4], [1, 5, 1]);
    const y = await model.predict(x);
    assert.deepEqual(Array.from(await y.data()), [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]);
    [x, y].forEach((tensor) => tensor.dispose());
    await model.dispose();
});

// A fixed bug: opset 22 (ONNX 1.17) was written with IR version 11, which that release refuses.
test("an ONNX export of opset 22 has IR version 10", async () => {
    const { irVersionOf } = await import("../../../src/model/onnx/schema.js");
    assert.deepEqual([18, 20, 21, 22, 23].map(irVersionOf), [8, 9, 10, 10, 11]);
});

// A fixed bug: a ConvTranspose with auto_pad "SAME_*" was padded by a convolution's formula: 9
// positions of 5 with a stride of 2, where ONNX gives size times stride, 10.
test("an ONNX ConvTranspose with auto_pad SAME_UPPER gives size times stride positions", async () => {
    const { attribute, onnxFile } = await import("../../helpers/onnx-files.js");
    for (const [kernel, padding] of [[3, "SAME_UPPER"], [4, "SAME_LOWER"]]) {
        const files = await onnxFile({
            "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 2, 5, 5] }],
            "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 2, 10, 10] }],
            "build": (graph) => graph.node("ConvTranspose", ["x", graph.variable("w", [2, 2, kernel, kernel], "float32", async () => new Float32Array(4 * kernel * kernel).fill(0.5))],
                { "strides": attribute.ints([2, 2]), "auto_pad": attribute.string(padding) }, { "named": "y" })
        });
        const model = await gw.model.import(files["model.onnx"]);
        const x = new gw.data.Tensor(new Float32Array(50).fill(1), [1, 2, 5, 5]);
        const y = await model.predict(x);
        assert.deepEqual(y.shape, [1, 2, 10, 10]);
        [x, y].forEach((tensor) => tensor.dispose());
        await model.dispose();
    }
});

// A fixed bug: a DequantizeLinear of constants alone was computed while importing, in a run
// without a variable store, though its entry makes the codes a variable: the import threw.
test("an ONNX DequantizeLinear of an int8 weight with a scalar scale and zero point imports", async () => {
    const { onnxFile } = await import("../../helpers/onnx-files.js");
    const files = await onnxFile({
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 2] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 2] }],
        "opset": 13,
        "build": (graph) => {
            const weight = graph.node("DequantizeLinear", [
                graph.variable("q", [2, 2], "int8", async () => Int8Array.of(13, 3, -7, 23)),
                graph.variable("scale", [], "float32", async () => Float32Array.of(0.5)),
                graph.variable("zero", [], "int8", async () => Int8Array.of(3))
            ]);
            graph.node("MatMul", ["x", weight], {}, { "named": "y" });
        }
    });
    const model = await gw.model.import(files["model.onnx"]);
    const x = new gw.data.Tensor([1, 2], [1, 2]);
    const y = await model.predict(x);
    // [[5, 0], [-5, 10]] is the weight: (codes - 3) / 2.
    assert.deepEqual(Array.from(await y.data()), [-5, 20]);
    [x, y].forEach((tensor) => tensor.dispose());
    await model.dispose();
});

// Fixed gaps of the ONNX import: a recurrent node with `layout` 1 took its initial state's first
// axis, the batch there, for the directions, and failed in the op builder's words; and an error of
// the op builder for a form of a node that no entry knows left without the node's name.
test("an ONNX RNN with layout 1 reads its initial state by sample, and a node the op builder refuses is named", async () => {
    const { attribute, onnxFile } = await import("../../helpers/onnx-files.js");
    const one = (name) => (graph) => graph.variable(name, [1, 1, 1], "float32", async () => Float32Array.of(1));
    const files = await onnxFile({
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 1, 1] }, { "name": "h", "dtype": "float32", "dims": ["batch", 1, 1] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 1, 1, 1] }],
        "build": (graph) => graph.node("RNN", ["x", one("w")(graph), one("r")(graph), "", "", "h"], { "hidden_size": attribute.int(1), "layout": attribute.int(1) }, { "named": "y" })
    });
    const model = await gw.model.import(files["model.onnx"]);
    const inputs = [new gw.data.Tensor([0.25, -0.5], [2, 1, 1]), new gw.data.Tensor([1, 2], [2, 1, 1])];
    const [y] = [await model.predict(inputs)].flat();
    // tanh(x + h), a sample each.
    assert.deepEqual(Array.from(await y.data()).map((value) => Number(value.toFixed(5))), [Math.tanh(1.25), Math.tanh(1.5)].map((value) => Number(value.toFixed(5))));
    [...inputs, y].forEach((tensor) => tensor.dispose());
    await model.dispose();

    const refused = await onnxFile({
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 3, 4] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", 5, 4] }],
        "build": (graph) => graph.node("MatMul", [graph.variable("w", [5, 3], "float32", async () => new Float32Array(15)), "x"], {}, { "named": "y" })
    });
    await assert.rejects(gw.model.import(refused["model.onnx"]), /Importing ONNX: node "y" \(MatMul\) cannot be read as our ops: "matmul" multiplies batches of matrices only with the same leading dimensions/);
});
