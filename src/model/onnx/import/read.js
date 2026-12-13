// Reading an ONNX file's ModelProto with the protobuf reader: its IR version, the opsets it imports,
// its producer, and its graph: the nodes in order, each with its op, domain, name, inputs, outputs
// and attributes; the initializers (tensors.js reads their values when asked); the graph's inputs
// and outputs with their dtypes and shapes (a dimension a number, a name, or null). Nothing of the
// graph is interpreted here (index.js translates it); what this reader does not know is passed
// over, as protobuf requires, but a graph attribute (control flow) and sparse initializers are noted.

import { formats } from "../../../formats/load.js";
import { STRUCTURE_LIMIT } from "../../../formats/limits.js";
import { ATTRIBUTE, ATTRIBUTE_TYPE, DIMENSION, ENTRY, GRAPH, MODEL, NODE, OPSET, SHAPE, TENSOR_TYPE, TYPE, VALUE_INFO } from "../schema.js";
import { tensorOf } from "./tensors.js";

const KIND = "ONNX file";
const SPARSE_INITIALIZER = 15;
// AttributeProto's lists of tensors and of graphs: their types, and the field of the tensors.
const TENSORS = { "type": 9, "field": 10 };
const GRAPHS = 10;
// An attribute's type by the field its value is in, where the file does not say.
const INFERRED = {
    [ATTRIBUTE.f]: ATTRIBUTE_TYPE.float, [ATTRIBUTE.i]: ATTRIBUTE_TYPE.int, [ATTRIBUTE.s]: ATTRIBUTE_TYPE.string,
    [ATTRIBUTE.t]: ATTRIBUTE_TYPE.tensor, [ATTRIBUTE.g]: ATTRIBUTE_TYPE.graph, [ATTRIBUTE.floats]: ATTRIBUTE_TYPE.floats,
    [ATTRIBUTE.ints]: ATTRIBUTE_TYPE.ints, [ATTRIBUTE.strings]: ATTRIBUTE_TYPE.strings
};

/** The error of an ONNX file whose contents are not what they should be. */
export const damagedOnnx = (what, Type = TypeError) => new Type(`The ONNX file is damaged: ${what}.`);

// The fields of a message by number: field -> [values].
function byField(fields) {
    const map = new Map();
    for (const { field, wire, value } of fields) {
        map.set(field, [...(map.get(field) ?? []), { wire, value }]);
    }
    return map;
}

/**
 * Reads the ModelProto in `bytes`: { irVersion, opsets (domain -> version), producer, metadata,
 * functions (how many local functions), graph: { name, nodes, initializers, inputs, outputs,
 * sparse } }. An attribute's value: a number, a string, a list, a tensor (tensorOf()), or for a
 * graph { graph: true }.
 */
export async function readOnnx(bytes) {
    const { protobuf } = await formats();
    const { fieldsOf, packedOf, signed64, textOf } = protobuf;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const sub = (value) => byField(fieldsOf(bytes, value.start, value.end, KIND));
    const text = (entries) => (entries === undefined ? "" : textOf(bytes, entries.at(-1).value));
    const texts = (entries) => (entries ?? []).map(({ value }) => textOf(bytes, value));
    const top = byField(fieldsOf(bytes, 0, bytes.length, KIND));
    if (top.get(MODEL.irVersion) === undefined || top.get(MODEL.graph) === undefined) {
        throw damagedOnnx("it has no IR version or no graph: it is not an ONNX model");
    }
    const opsets = new Map((top.get(MODEL.opsetImport) ?? []).map(({ value }) => {
        const opset = sub(value);
        return [text(opset.get(OPSET.domain)), opset.get(OPSET.version)?.at(-1).value ?? 1];
    }));
    const metadata = Object.fromEntries((top.get(MODEL.metadataProps) ?? []).map(({ value }) => {
        const entry = sub(value);
        return [text(entry.get(ENTRY.key)), text(entry.get(ENTRY.value))];
    }));
    const graph = sub(top.get(MODEL.graph).at(-1).value);
    let structure = 0;
    const attributeOf = async (value) => {
        const fields = sub(value);
        const name = text(fields.get(ATTRIBUTE.name));
        // Files of the oldest IR versions leave the type out: it is the field that is there.
        const present = Object.entries(INFERRED).find(([field]) => fields.has(Number(field)));
        const type = fields.get(ATTRIBUTE.type)?.at(-1).value ?? (present ? present[1] : undefined);
        const varints = (entries) => (entries ?? []).flatMap(({ wire, value: each }) => (wire === 2 ? packedOf(bytes, each, KIND) : [each])).map((each) => Number(signed64(each)));
        const floats = (entries) => (entries ?? []).flatMap(({ wire, value: each }) => (wire === 2
            ? Array.from({ "length": (each.end - each.start) / 4 }, (_, index) => view.getFloat32(each.start + index * 4, true))
            : [view.getFloat32(each, true)]));
        const read = {
            [ATTRIBUTE_TYPE.float]: () => floats(fields.get(ATTRIBUTE.f))[0] ?? 0,
            [ATTRIBUTE_TYPE.int]: () => varints(fields.get(ATTRIBUTE.i))[0] ?? 0,
            [ATTRIBUTE_TYPE.string]: () => text(fields.get(ATTRIBUTE.s)),
            [ATTRIBUTE_TYPE.tensor]: () => tensorOf(bytes, fields.get(ATTRIBUTE.t).at(-1).value, KIND),
            [ATTRIBUTE_TYPE.graph]: () => ({ "graph": true }),
            [ATTRIBUTE_TYPE.floats]: () => floats(fields.get(ATTRIBUTE.floats)),
            [ATTRIBUTE_TYPE.ints]: () => varints(fields.get(ATTRIBUTE.ints)),
            [ATTRIBUTE_TYPE.strings]: () => texts(fields.get(ATTRIBUTE.strings)),
            [TENSORS.type]: () => Promise.all((fields.get(TENSORS.field) ?? []).map((each) => tensorOf(bytes, each.value, KIND))),
            [GRAPHS]: () => ({ "graph": true })
        };
        if (read[type] === undefined) {
            return [name, { "unknown": type }];
        }
        return [name, await read[type]()];
    };
    const nodes = [];
    for (const { value } of graph.get(GRAPH.node) ?? []) {
        structure += value.end - value.start;
        const node = sub(value);
        const attributes = new Map(await Promise.all((node.get(NODE.attribute) ?? []).map(({ "value": each }) => attributeOf(each))));
        nodes.push({
            "op": text(node.get(NODE.opType)),
            "domain": text(node.get(NODE.domain)),
            "name": text(node.get(NODE.name)),
            "inputs": texts(node.get(NODE.input)),
            "outputs": texts(node.get(NODE.output)),
            attributes
        });
    }
    if (structure > STRUCTURE_LIMIT) {
        throw damagedOnnx(`its nodes take ${structure} bytes, past the ${STRUCTURE_LIMIT} read`, RangeError);
    }
    const valueInfo = ({ value }) => {
        const info = sub(value);
        const type = info.get(VALUE_INFO.type) && sub(info.get(VALUE_INFO.type).at(-1).value);
        const tensorType = type?.get(TYPE.tensorType) && sub(type.get(TYPE.tensorType).at(-1).value);
        const shape = tensorType?.get(TENSOR_TYPE.shape) && sub(tensorType.get(TENSOR_TYPE.shape).at(-1).value);
        const dims = shape === undefined ? null : (shape.get(SHAPE.dim) ?? []).map(({ "value": dim }) => {
            const entry = sub(dim);
            return entry.get(DIMENSION.value) ? Number(signed64(entry.get(DIMENSION.value).at(-1).value)) : entry.get(DIMENSION.param) ? text(entry.get(DIMENSION.param)) : null;
        });
        return { "name": text(info.get(VALUE_INFO.name)), "code": tensorType?.get(TENSOR_TYPE.elemType)?.at(-1).value ?? null, dims, "tensor": tensorType !== undefined };
    };
    return {
        "irVersion": top.get(MODEL.irVersion).at(-1).value,
        opsets,
        "producer": [text(top.get(MODEL.producerName)), text(top.get(MODEL.producerVersion))].filter(Boolean).join(" "),
        metadata,
        "functions": (top.get(MODEL.functions) ?? []).length,
        "graph": {
            "name": text(graph.get(GRAPH.name)),
            nodes,
            "initializers": await Promise.all((graph.get(GRAPH.initializer) ?? []).map(({ value }) => tensorOf(bytes, value, KIND))),
            "inputs": (graph.get(GRAPH.input) ?? []).map(valueInfo),
            "outputs": (graph.get(GRAPH.output) ?? []).map(valueInfo),
            "sparse": (graph.get(SPARSE_INITIALIZER) ?? []).length
        }
    };
}

/**
 * Whether bytes start as an ONNX ModelProto does: its IR version first (field 1, a varint from 3
 * to 20), then another field of ModelProto. Every exporter writes the IR version first; ONNX has
 * no magic.
 */
export function looksLikeOnnx(bytes) {
    if (bytes.length < 4 || bytes[0] !== 0x08 || bytes[1] < 3 || bytes[1] > 20) {
        return false;
    }
    const next = bytes[2];
    const field = next >> 3;
    const wire = next & 7;
    return (wire === 2 && [2, 3, 4, 6, 7, 8, 14, 20, 25].includes(field)) || (wire === 0 && field === 5);
}
