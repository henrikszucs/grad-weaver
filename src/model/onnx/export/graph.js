// The ONNX graph the export builds (emit.js, ops.js): nodes in order, each named and in the scope of
// the layer it comes from; constants as Constant nodes and the model's variables as initializers
// (whose values are asked for only when the file is written), so that an initializer is a weight
// to whoever reads the file (our import trains them); unique value names; and the GraphProto they
// make, through the protobuf writer of src/formats/ and the field numbers of ../schema.js.

import { getDType, sameDType } from "../../../core/dtype/index.js";
import { bytesOf as tensorBytes } from "../../safetensors/dtypes.js";
import { ATTRIBUTE, ATTRIBUTE_TYPE, DATA_TYPES, ENTRY, GRAPH, INT64, NODE, TENSOR } from "../schema.js";

/** The file the tensors of a model past protobuf's 2 GB go to, as ONNX's external data. */
export const EXTERNAL_FILE = "model.onnx.data";

// Where a model's tensors would take more than this, they go to EXTERNAL_FILE: protobuf's limit on
// a message is 2 GB, and the rest of the model needs some of it.
const PROTOBUF_ROOM = 2 ** 31 - 2 ** 26;
// Each tensor's data starts at a multiple of this in the external file, as ONNX's tools align it.
const ALIGN = 64;

/** Attribute values, by type: { name: attribute.ints([...]) }. */
export const attribute = {
    "int": (value) => ({ "type": "int", value }),
    "float": (value) => ({ "type": "float", value }),
    "string": (value) => ({ "type": "string", value }),
    "ints": (value) => ({ "type": "ints", value }),
    // { shape, dtype, values }: values the typed array of the dtype (BigInt64Array for "int64").
    "tensor": (value) => ({ "type": "tensor", value })
};

// The raw bytes of a tensor's values, the typed array of its dtype (BigInt64Array for "int64").
const rawBytes = (values, dtype) => (dtype === "int64" ? new Uint8Array(values.buffer, values.byteOffset, values.byteLength) : tensorBytes(values, dtype));

/** ONNX's code of a GradWeaver dtype, or undefined where ONNX has none. */
export const onnxDType = (dtype) => DATA_TYPES[Object.keys(DATA_TYPES).find((name) => sameDType(name, dtype))];

export class OnnxGraph {
    #nodes = [];
    #initializers = [];
    #taken = new Set();

    /** A value name not taken yet, from `prefix`. */
    name(prefix) {
        const base = prefix.replace(/[^\w./:-]/g, "_") || "value";
        let name = base;
        for (let index = 1; this.#taken.has(name); index++) {
            name = `${base}_${index}`;
        }
        this.#taken.add(name);
        return name;
    }

    /**
     * Adds a node of `op` on `inputs` (value names; "" for an input left out), with `attributes`
     * ({ name: attribute.int(...) }); returns its output's name (or names, with `outputs` above 1).
     * `named`: the output's name, taken already (a graph output's).
     */
    node(op, inputs, attributes = {}, { scope = null, outputs = 1, named = null } = {}) {
        const names = named !== null ? [named] : Array.from({ "length": outputs }, () => this.name(`${scope ? `${scope}/` : ""}${op}`));
        this.#nodes.push({ op, inputs, "outputs": names, attributes, "name": names[0] });
        return outputs === 1 ? names[0] : names;
    }

    /** A Constant node of `values` (the typed array `dtype` calculates in), `shape`; its output's name. */
    constant(values, shape, dtype, prefix = "constant") {
        return this.node("Constant", [], { "value": attribute.tensor({ shape, dtype, values }) }, { "named": this.name(prefix) });
    }

    /** A Constant of int64 values (ONNX's shapes, axes, indices), a list of length `values.length`, or a scalar. */
    int64(values, scalar = false) {
        return this.constant(BigInt64Array.from(values, BigInt), scalar ? [] : [values.length], "int64", "int64");
    }

    /** An initializer of a variable, its values from values() when the file is written; its name. */
    variable(name, shape, dtype, values) {
        const taken = this.name(name);
        this.#initializers.push({ "name": taken, shape, dtype, values });
        return taken;
    }

    /** The GradWeaver dtypes of the initializers, for the export's checks. */
    get dtypes() {
        return new Set(this.#initializers.map(({ dtype }) => dtype));
    }

    /**
     * The fields of a GraphProto of the nodes and initializers, beside `extra` (its inputs, outputs,
     * name): { graph, external }. Where the tensors would pass `limit` bytes (protobuf's room by
     * default), every tensor's data goes to EXTERNAL_FILE, and `external` is an async generator of
     * that file's chunks (each tensor's values asked for as it is written); else it is null.
     */
    async fields(codec, extra, limit = PROTOBUF_ROOM) {
        const { message, varint, float32, string, bytesField } = codec;
        const header = ({ name, shape, dtype }) => [
            ...shape.map((size) => varint(TENSOR.dims, size)),
            varint(TENSOR.dataType, dtype === "int64" ? INT64 : onnxDType(dtype)),
            name === undefined ? null : string(TENSOR.name, name)
        ];
        const attributeOf = (name, { type, value }) => bytesField(NODE.attribute, message(
            string(ATTRIBUTE.name, name),
            type === "int" ? varint(ATTRIBUTE.i, value) : null,
            type === "float" ? float32(ATTRIBUTE.f, value) : null,
            type === "string" ? string(ATTRIBUTE.s, value) : null,
            type === "tensor" ? bytesField(ATTRIBUTE.t, message(...header(value), bytesField(TENSOR.rawData, rawBytes(value.values, value.dtype).slice()))) : null,
            ...(type === "ints" ? value.map((each) => varint(ATTRIBUTE.ints, each)) : []),
            varint(ATTRIBUTE.type, ATTRIBUTE_TYPE[type])
        ));
        const nodes = this.#nodes.map(({ op, inputs, outputs, attributes, name }) => bytesField(GRAPH.node, message(
            ...inputs.map((input) => string(NODE.input, input)),
            ...outputs.map((output) => string(NODE.output, output)),
            string(NODE.name, name),
            string(NODE.opType, op),
            ...Object.entries(attributes).map(([key, value]) => attributeOf(key, value))
        )));
        const lengthOf = ({ shape, dtype }) => Math.ceil(shape.reduce((a, b) => a * b, 1) * (dtype === "int64" ? 64 : getDType(dtype).bits) / 8);
        const bytesOfValues = async ({ dtype, values }) => rawBytes(await values(), dtype);
        const external = this.#initializers.reduce((sum, each) => sum + lengthOf(each), 0) > limit;
        const initializers = [];
        const places = [];
        let offset = 0;
        for (const initializer of this.#initializers) {
            if (!external) {
                initializers.push(bytesField(GRAPH.initializer, message(...header(initializer), bytesField(TENSOR.rawData, (await bytesOfValues(initializer)).slice()))));
                continue;
            }
            offset = Math.ceil(offset / ALIGN) * ALIGN;
            const length = lengthOf(initializer);
            const entry = (key, value) => bytesField(TENSOR.externalData, message(string(ENTRY.key, key), string(ENTRY.value, String(value))));
            initializers.push(bytesField(GRAPH.initializer, message(...header(initializer), entry("location", EXTERNAL_FILE), entry("offset", offset), entry("length", length), varint(TENSOR.dataLocation, 1))));
            places.push({ initializer, offset, length });
            offset += length;
        }
        const graph = message(...nodes, ...extra, ...initializers);
        if (!external) {
            return { graph, "external": null };
        }
        return {
            graph,
            "external": (async function* data() {
                let at = 0;
                for (const { initializer, "offset": start, length } of places) {
                    if (start > at) {
                        yield new Uint8Array(start - at);
                    }
                    const bytes = await bytesOfValues(initializer);
                    if (bytes.length !== length) {
                        throw new Error(`Tensor "${initializer.name}" came to ${bytes.length} bytes instead of ${length}.`);
                    }
                    yield bytes.slice();
                    at = start + length;
                }
            })()
        };
    }
}
