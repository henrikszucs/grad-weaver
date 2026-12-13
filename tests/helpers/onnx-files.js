// ONNX files made by hand for the import's tests (tests/unit/model/onnx-import.test.js, the GPU
// cases through onnx-models.js), as other tools write them:
// nodes of any op, initializers of any layout, inputs with named dimensions, any opset, and
// external data. Made with the export's graph (src/model/onnx/export/graph.js) and the protobuf
// writer of src/formats/.

import { formats } from "../../src/formats/load.js";
import { attribute, OnnxGraph, onnxDType } from "../../src/model/onnx/export/graph.js";
import { DIMENSION, GRAPH, INT64, irVersionOf, MODEL, OPSET, SHAPE, TENSOR_TYPE, TYPE, VALUE_INFO } from "../../src/model/onnx/schema.js";

export { attribute };

/**
 * The bytes of an ONNX file: { "model.onnx": bytes, "model.onnx.data"?: bytes }.
 * - inputs, outputs: [{ name, dtype ("int64" too), dims: sizes or names }]
 * - build(graph): adds the nodes and initializers to an OnnxGraph (graph.node(op, inputs,
 *   attributes, { named }), graph.variable(name, shape, dtype, () => values))
 * - opset (default 18), domains: other opsets imported, { domain: version }
 * - limit: the bytes of tensors past which they go to external data
 */
export async function onnxFile({ inputs, outputs, build, opset = 18, domains = {}, limit = undefined }) {
    const { protobuf: codec } = await formats();
    const { message, string, varint, bytesField, partsOf } = codec;
    const graph = new OnnxGraph();
    build(graph);
    const valueInfo = (field, { name, dtype, dims }) => {
        const shape = dims.map((dim) => bytesField(SHAPE.dim, typeof dim === "string" ? string(DIMENSION.param, dim) : varint(DIMENSION.value, dim)));
        const tensorType = message(varint(TENSOR_TYPE.elemType, dtype === "int64" ? INT64 : onnxDType(dtype)), bytesField(TENSOR_TYPE.shape, message(...shape)));
        return bytesField(field, message(string(VALUE_INFO.name, name), bytesField(VALUE_INFO.type, message(bytesField(TYPE.tensorType, tensorType)))));
    };
    const { "graph": graphMessage, external } = await graph.fields(codec, [
        string(GRAPH.name, "test"),
        ...inputs.map((input) => valueInfo(GRAPH.input, input)),
        ...outputs.map((output) => valueInfo(GRAPH.output, output))
    ], limit);
    const opsetOf = (domain, version) => bytesField(MODEL.opsetImport, message(string(OPSET.domain, domain), varint(OPSET.version, version)));
    const model = message(
        varint(MODEL.irVersion, irVersionOf(Math.max(opset, 17))),
        opsetOf("", opset),
        ...Object.entries(domains).map(([domain, version]) => opsetOf(domain, version)),
        string(MODEL.producerName, "a test"),
        bytesField(MODEL.graph, graphMessage)
    );
    const join = (chunks) => {
        const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
        let at = 0;
        for (const chunk of chunks) {
            bytes.set(chunk, at);
            at += chunk.length;
        }
        return bytes;
    };
    const files = { "model.onnx": join([...partsOf(model)]) };
    if (external !== null) {
        const chunks = [];
        for await (const chunk of external) {
            chunks.push(chunk);
        }
        files["model.onnx.data"] = join(chunks);
    }
    return files;
}
