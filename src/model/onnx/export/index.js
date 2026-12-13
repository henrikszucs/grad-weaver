// Export to ONNX (Model.export(callback, { format: "onnx", opset })): model.onnx, a ModelProto of the
// inference pass, made from what a saved model holds (savedModel() in ../../save.js), as the
// PyTorch export is, so that a loaded model exports as any other; what it computes is what
// predict() gives (an output's prediction where it has one). Its inputs stay channels last, as
// predict() takes them; the batch is the symbolic dimension "batch". Opset 18 by default.

import { formats } from "../../../formats/load.js";
import { castValues } from "../../../core/dtype/index.js";
import { deserializeGraph } from "../../../core/graph/serialize.js";
import { isBatch, batchFactor } from "../../../core/graph/batch.js";
import { neededNodes } from "../../../core/runtime/step.js";
import { VERSION } from "../../../version.js";
import { predictedOf } from "../../build/description.js";
import { DIMENSION, ENTRY, GRAPH, irVersionOf, MODEL, OPSET, SHAPE, TENSOR_TYPE, TYPE, VALUE_INFO } from "../schema.js";
import { cannotExport, emitNodes } from "./emit.js";
import { EXTERNAL_FILE, OnnxGraph, onnxDType } from "./graph.js";

/** The opsets an export may be written in: from 17 (LayerNormalization's) to 23. */
export const OPSETS = { "least": 17, "most": 23, "default": 18 };

// A ValueInfoProto: a tensor's name, dtype and shape, the batch the symbolic dimension "batch".
function valueInfo(codec, field, name, tensor) {
    const { message, string, varint, bytesField } = codec;
    const dims = tensor.shape.map((size) => bytesField(SHAPE.dim, isBatch(size)
        ? string(DIMENSION.param, batchFactor(size) === 1 ? "batch" : `batch*${batchFactor(size)}`)
        : varint(DIMENSION.value, size)));
    const tensorType = message(varint(TENSOR_TYPE.elemType, onnxDType(tensor.dtype)), bytesField(TENSOR_TYPE.shape, message(...dims)));
    return bytesField(field, message(string(VALUE_INFO.name, name), bytesField(VALUE_INFO.type, message(bytesField(TYPE.tensorType, tensorType)))));
}

/**
 * The files of a model exported to ONNX, an async generator of { file, chunk }: model.onnx, and
 * past protobuf's 2 GB model.onnx.data, the tensors' data. `saved` is what a saved model holds:
 * { graph, model, entries }. `given`: whether the opset was the caller's (int4 codes then widen
 * rather than raise it); `notes` receives what the export has to tell (notes.js); `limit` the
 * bytes of tensors past which they go to the external file (protobuf's room by default).
 */
export async function* writeOnnx({ graph: data, model, entries }, { opset = OPSETS.default, given = false, notes = [], limit = undefined } = {}) {
    const { protobuf: codec } = await formats();
    const graph = deserializeGraph(data);
    // int4 codes need opset 21: without an opset given, it is raised to 21; with one below given,
    // the codes are written as int8 (the same values). Either way the model keeps a note.
    const int4 = [...graph.variables.values()].some((variable) => variable.dtype === "int4");
    const widen = int4 && opset < 21 && given;
    if (int4 && opset < 21 && !given) {
        opset = 21;
        notes.push({ "level": "info", "code": "export-opset-raised", "message": "The ONNX file is of opset 21, not 18: its int4 weights need it. Give { opset } below 21 to write their codes as int8 instead." });
    } else if (widen) {
        notes.push({ "level": "info", "code": "export-codes-widened", "message": `The ONNX file's int4 codes are written as int8, which opset ${opset} has (int4 needs 21): the values are the same, the file larger.` });
    }
    const outputs = predictedOf(model, "inference").map(([node, index]) => graph.nodes[node].outputs[index]);
    const onnx = new OnnxGraph();
    const values = new Map();
    const inputs = model.inputs.map((name) => {
        const tensor = graph.inputs.get(name);
        if (onnxDType(tensor.dtype) === undefined) {
            throw cannotExport(`ONNX has no dtype ${tensor.dtype}, which model input "${name.replace(/^input:/, "")}" takes`);
        }
        const onnxName = onnx.name(name.replace(/^input:/, ""));
        values.set(tensor, onnxName);
        return { "name": onnxName, tensor };
    });
    const byName = new Map(entries.map((entry) => [entry.name, entry]));
    const initializers = new Map();
    // A variable as an initializer in the dtype it is saved in, read (cast) in its master dtype.
    const variables = (node) => {
        const variable = graph.getVariable(node.attrs.variable);
        if (onnxDType(variable.dtype) === undefined) {
            throw cannotExport(`ONNX has no dtype ${variable.dtype}, which variable "${variable.name}" is kept in`, node);
        }
        if (!initializers.has(variable.name)) {
            const entry = byName.get(variable.name);
            const kept = widen && variable.dtype === "int4" ? "int8" : variable.dtype;
            initializers.set(variable.name, onnx.variable(variable.name, [...variable.shape], kept, kept === variable.dtype ? () => entry.values() : async () => castValues(await entry.values(), kept)));
        }
        const name = initializers.get(variable.name);
        return variable.masterDType === variable.dtype || onnxDType(variable.masterDType) === undefined
            ? name
            : onnx.node("Cast", [name], { "to": { "type": "int", "value": onnxDType(variable.masterDType) } }, { "scope": node.scope });
    };
    // The batch size, an int64 [1] of a model input's shape, made where a shape needs it.
    let size = null;
    const batch = () => {
        size ??= onnx.node("Shape", [inputs[0].name], { "start": { "type": "int", "value": 0 }, "end": { "type": "int", "value": 1 } });
        return size;
    };
    const nodes = [...neededNodes(outputs, [])].sort((a, b) => a.id - b.id);
    emitNodes(nodes, values, onnx, { variables, opset, batch });
    // Each output named by an Identity of its own, so that no two outputs, and no output and input,
    // share a name.
    const named = outputs.map((tensor, index) => {
        const value = values.get(tensor);
        const source = typeof value === "string" ? value : onnx.constant(new (tensor.dtype === "bool" ? Uint8Array : Float64Array)([value.scalar]), [], value.dtype, "scalar");
        const name = onnx.name(`output_${index}`);
        onnx.node("Identity", [source], {}, { "named": name });
        return { name, tensor };
    });
    const { message, string, varint, bytesField } = codec;
    const { "graph": graphMessage, external } = await onnx.fields(codec, [
        string(GRAPH.name, "GradWeaver"),
        ...inputs.map(({ name, tensor }) => valueInfo(codec, GRAPH.input, name, tensor)),
        ...named.map(({ name, tensor }) => valueInfo(codec, GRAPH.output, name, tensor))
    ], limit);
    const entry = (key, value) => bytesField(MODEL.metadataProps, message(string(ENTRY.key, key), string(ENTRY.value, value)));
    const modelMessage = message(
        varint(MODEL.irVersion, irVersionOf(opset)),
        bytesField(MODEL.opsetImport, message(string(OPSET.domain, ""), varint(OPSET.version, opset))),
        string(MODEL.producerName, "GradWeaver"),
        string(MODEL.producerVersion, VERSION),
        bytesField(MODEL.graph, graphMessage),
        entry("layout", "channels last: images are [batch, ...sizes, channels], as predict() takes them")
    );
    for (const chunk of codec.partsOf(modelMessage)) {
        yield { "file": "model.onnx", chunk };
    }
    // Past protobuf's 2 GB, the tensors' data: ONNX's external data, beside model.onnx.
    if (external !== null) {
        for await (const chunk of external) {
            yield { "file": EXTERNAL_FILE, chunk };
        }
    }
}
