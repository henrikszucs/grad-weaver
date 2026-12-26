// export({ format: "onnx" }) (src/model/onnx/export/), read back here with the protobuf reader: the
// ModelProto's opset, IR version and producer, the inputs channels last with the batch the symbolic
// dimension "batch", the variables as initializers, one Identity per output; what predict() gives
// (a prediction where a model has one); the table of ops complete; and what is refused: an opset
// outside 17 to 23, a dtype ONNX has none for, an op whose counterpart the opset lacks.
// tests/reference/onnx-export.test.js runs exported models in ONNX Runtime.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { protobuf } from "../../../src/formats/index.js";
import { buildModel, saveParts } from "../../../src/model/build/index.js";
import { checkCompile, resourcesOf } from "../../../src/model/compile.js";
import { modelFrom } from "../../../src/model/index.js";
import { writeOnnx } from "../../../src/model/onnx/export/index.js";
import { NOT_EXPORTED, OPS } from "../../../src/model/onnx/export/ops.js";
import { INTERNALS } from "../../../src/model/model.js";
import { DIMENSION, GRAPH, MODEL, NODE, OPSET, SHAPE, TENSOR, TENSOR_TYPE, TYPE, VALUE_INFO } from "../../../src/model/onnx/schema.js";
import { getOp, listOps } from "../../../src/ops/registry.js";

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
    await assert.rejects(exported(model, { "weights": "pt" }), /"weights" is not an option of format "onnx", which takes "opset" and "quantize"/);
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

test("every op is written: by the table, as its decomposition, or not at all as an op of training", () => {
    const names = listOps().map((op) => (typeof op === "string" ? op : op.name));
    const missing = names.filter((name) => !OPS[name] && !NOT_EXPORTED.has(name) && !getOp(name).decompose && !["input", "constant", "read"].includes(name));
    assert.deepEqual(missing, []);
});

test("a dtype ONNX has none for is refused by name", async () => {
    const model = await classifier();
    const narrow = await gw.precision.apply(model, { "weights": { "scores/kernel": "float12_e5m6" } });
    await assert.rejects(exported(narrow), /Exporting to ONNX: ONNX has no dtype float12_e5m6, which variable "scores\/kernel" is kept in/);
    await Promise.all([model.dispose(), narrow.dispose()]);
});

test("an op whose counterpart the opset lacks is refused by name: indexMax below opset 18", async () => {
    class Largest extends L.Layer {
        call([x], ops) {
            return ops.indexMax(x, ops.constant([1, 0, 1], [3], "int32"), 1, 2);
        }
    }
    const input = new L.Input({ "shape": [3] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new Largest({ "name": "largest" }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
    assert.ok(described(await exported(model)).ops.includes("ScatterElements"));
    await assert.rejects(exported(model, { "opset": 17 }), /Exporting to ONNX: op "indexMax" needs opset 18 or later, whose ScatterElements takes the reduction "max", not opset 17 \(layer "largest"\)/);
    await model.dispose();
});

test("quantized weights are their codes and scales, int4 raising the opset to 21 or widened to int8, each noted", async () => {
    const model = await classifier();
    const notesOf = () => model.diagnostics().filter(({ code }) => code.startsWith("export-")).map(({ code }) => code);
    const int8 = described(await exported(model, { "quantize": "int8" }));
    assert.ok(int8.ops.includes("DequantizeLinear"));
    assert.ok(int8.initializers.includes("scores/kernel/codes") && int8.initializers.includes("scores/kernel/scale"));
    assert.deepEqual(notesOf(), []);
    assert.equal(described(await exported(model, { "quantize": "int4" })).opset, 21);
    assert.deepEqual(notesOf(), ["export-opset-raised"]);
    assert.equal(described(await exported(model, { "quantize": "int4", "opset": 18 })).opset, 18);
    assert.deepEqual(notesOf(), ["export-codes-widened"]);
    assert.ok(model.diagnostics().every((note) => !note.code.startsWith("export-") || note.resource === undefined));
    await exported(model);
    assert.deepEqual(notesOf(), [], "a later export replaces the notes of the one before");
    await model.dispose();
});

test("past protobuf's 2 GB, the tensors go to model.onnx.data, ONNX's external data", async () => {
    const model = await classifier();
    const { built, runner } = model[INTERNALS]();
    const files = {};
    const saved = saveParts(built);
    const entries = [...built.graph.variables.values()].filter((variable) => saved.graph.variables.some(({ name }) => name === variable.name))
        .map((variable) => ({ "name": variable.name, "values": () => runner.variables.hostData(variable.name) }));
    for await (const { file, chunk } of writeOnnx({ ...saved, entries }, { "limit": 16 })) {
        files[file] = [...files[file] ?? [], ...chunk];
    }
    assert.deepEqual(Object.keys(files), ["model.onnx", "model.onnx.data"]);
    const bytes = Uint8Array.from(files["model.onnx"]);
    const graph = fieldsOf(bytes, ...((fields) => [fields.find(({ field }) => field === MODEL.graph).value.start, fields.find(({ field }) => field === MODEL.graph).value.end])(fieldsOf(bytes)));
    const initializers = graph.filter(({ field }) => field === GRAPH.initializer).map(({ value }) => fieldsOf(bytes, value.start, value.end));
    assert.ok(initializers.every((fields) => fields.some(({ field }) => field === TENSOR.externalData) && !fields.some(({ field }) => field === TENSOR.rawData)));
    // conv's kernel [3, 3, 2, 3] and bias [3], scores' kernel [108, 4] and bias [4], in float32, each 64-byte aligned.
    assert.ok(files["model.onnx.data"].length >= (54 + 3 + 432 + 4) * 4);
    await model.dispose();
});
