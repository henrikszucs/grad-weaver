// export({ format: "onnx" }) (src/model/onnx/export/), read back here with the protobuf reader: the
// ModelProto's opset, IR version and producer, the inputs channels last with the batch the symbolic
// dimension "batch", the variables as initializers, one Identity per output; what predict() gives
// (a prediction where a model has one); and what is refused: an opset outside 17 to 23, an op with
// no ONNX counterpart yet. tests/reference/onnx-export.test.js runs exported models in ONNX Runtime.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { protobuf } from "../../../src/formats/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { checkCompile, resourcesOf } from "../../../src/model/compile.js";
import { modelFrom } from "../../../src/model/index.js";
import { DIMENSION, GRAPH, MODEL, NODE, OPSET, SHAPE, TENSOR, TENSOR_TYPE, TYPE, VALUE_INFO } from "../../../src/model/onnx/schema.js";

const L = gw.layers;
const { fieldsOf, textOf } = protobuf;

async function exported(model, options = {}) {
    const chunks = [];
    await model.export((chunk, file) => {
        assert.equal(file, "model.onnx");
        chunks.push(chunk);
    }, { "format": "onnx", ...options });
    return new Uint8Array(chunks.flatMap((chunk) => [...chunk]));
}

// What a ModelProto holds, read with the protobuf reader: { ir, opset, producer, graph }.
function described(bytes) {
    const only = (fields, field) => fields.filter((each) => each.field === field);
    const sub = (value) => fieldsOf(bytes, value.start, value.end);
    const fields = fieldsOf(bytes);
    const graph = sub(only(fields, MODEL.graph)[0].value);
    const opset = sub(only(fields, MODEL.opsetImport)[0].value);
    const valueInfo = (value) => {
        const info = sub(value);
        const tensorType = sub(only(sub(only(info, VALUE_INFO.type)[0].value), TYPE.tensorType)[0].value);
        const dims = only(sub(only(tensorType, TENSOR_TYPE.shape)[0].value), SHAPE.dim).map(({ value: dim }) => {
            const [entry] = sub(dim);
            return entry.field === DIMENSION.param ? textOf(bytes, entry.value) : entry.value;
        });
        return { "name": textOf(bytes, only(info, VALUE_INFO.name)[0].value), "type": only(tensorType, TENSOR_TYPE.elemType)[0].value, dims };
    };
    return {
        "ir": only(fields, MODEL.irVersion)[0].value,
        "opset": only(opset, OPSET.version)[0].value,
        "producer": textOf(bytes, only(fields, MODEL.producerName)[0].value),
        "ops": only(graph, GRAPH.node).map(({ value }) => textOf(bytes, only(sub(value), NODE.opType)[0].value)),
        "initializers": only(graph, GRAPH.initializer).map(({ value }) => textOf(bytes, only(sub(value), TENSOR.name)[0].value)),
        "inputs": only(graph, GRAPH.input).map(({ value }) => valueInfo(value)),
        "outputs": only(graph, GRAPH.output).map(({ value }) => valueInfo(value))
    };
}

const classifier = (activation = "linear") => {
    const input = new L.Input({ "shape": [6, 6, 2], "name": "image" });
    const features = new L.Flatten().connect(new L.Conv2D({ "filters": 3, "kernelSize": 3, "padding": "same", "activation": "relu", "name": "conv" }).connect(input));
    return gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 4, activation, "name": "scores" }).connect(features)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
};

test("model.onnx holds the inference pass, its inputs channels last with a symbolic batch, its weights as initializers", async () => {
    const model = await classifier();
    const onnx = described(await exported(model));
    assert.deepEqual([onnx.ir, onnx.opset, onnx.producer], [8, 18, "GradWeaver"]);
    assert.deepEqual(onnx.inputs, [{ "name": "image", "type": 1, "dims": ["batch", 6, 6, 2] }]);
    assert.deepEqual(onnx.outputs, [{ "name": "output_0", "type": 1, "dims": ["batch", 4] }]);
    assert.deepEqual(onnx.initializers.filter((name) => name.includes("/")).sort(), ["conv/bias", "conv/kernel", "scores/bias", "scores/kernel"]);
    assert.ok(onnx.ops.includes("Conv") && onnx.ops.includes("MatMul") && onnx.ops.at(-1) === "Identity");
    const later = described(await exported(model, { "opset": 21 }));
    assert.deepEqual([later.ir, later.opset], [10, 21]);
    await assert.rejects(exported(model, { "opset": 16 }), /"opset" must be an ONNX opset from 17 to 23/);
    await assert.rejects(exported(model, { "quantize": "int8" }), /"quantize" is not an option of format "onnx", which takes "opset"/);
    await model.dispose();
});

test("what predict() gives is exported: an output's prediction where the model has one", async () => {
    const input = new L.Input({ "shape": [3] });
    const scores = new L.Dense({ "units": 2, "name": "scores" }).connect(input);
    const probabilities = new L.Activation({ "activation": "softmax", "name": "probabilities" }).connect(scores);
    const built = buildModel({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD() }, { "predictions": [probabilities] });
    const model = await modelFrom(built, await resourcesOf(undefined, "a test"), checkCompile(undefined));
    assert.ok(described(await exported(model)).ops.includes("Softmax"));
    await model.dispose();
});

test("an op with no ONNX counterpart yet is refused by name, with its layer", async () => {
    const input = new L.Input({ "shape": [4, 4, 2] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new L.Conv2DTranspose({ "filters": 2, "kernelSize": 3, "name": "up" }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    await assert.rejects(exported(model), /Exporting to ONNX: op "conv2dTranspose" has no ONNX counterpart yet, and no decomposition \(layer "up"\)/);
    await model.dispose();
});
