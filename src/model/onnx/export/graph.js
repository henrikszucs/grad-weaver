// The ONNX graph the export builds (emit.js, ops.js): nodes in order, each named and in the scope of
// the layer it comes from; initializers, of constants and of the model's variables (whose values
// are asked for only when the file is written); unique value names; and the GraphProto they make,
// through the protobuf writer of src/formats/ and the field numbers of ../schema.js.

import { sameDType } from "../../../core/dtype/index.js";
import { bytesOf as tensorBytes } from "../../safetensors/dtypes.js";
import { ATTRIBUTE, ATTRIBUTE_TYPE, DATA_TYPES, GRAPH, INT64, NODE, TENSOR } from "../schema.js";

/** Attribute values, by type: { name: attribute.ints([...]) }. */
export const attribute = {
    "int": (value) => ({ "type": "int", value }),
    "float": (value) => ({ "type": "float", value }),
    "string": (value) => ({ "type": "string", value }),
    "ints": (value) => ({ "type": "ints", value })
};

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

    /** An initializer of `values` (the typed array `dtype` calculates in), `shape`; its name. */
    constant(values, shape, dtype, prefix = "constant") {
        const name = this.name(prefix);
        this.#initializers.push({ name, shape, dtype, "values": async () => values });
        return name;
    }

    /** An initializer of int64 values (ONNX's shapes, axes, indices), a list of length `values.length`, or a scalar. */
    int64(values, scalar = false) {
        const name = this.name("int64");
        this.#initializers.push({ name, "shape": scalar ? [] : [values.length], "dtype": "int64", "values": async () => BigInt64Array.from(values, BigInt) });
        return name;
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

    /** The fields of a GraphProto of the nodes and initializers, beside `extra` (its inputs, outputs, name). */
    async fields(codec, extra) {
        const { message, varint, float32, string, bytesField } = codec;
        const attributeOf = (name, { type, value }) => bytesField(NODE.attribute, message(
            string(ATTRIBUTE.name, name),
            type === "int" ? varint(ATTRIBUTE.i, value) : null,
            type === "float" ? float32(ATTRIBUTE.f, value) : null,
            type === "string" ? string(ATTRIBUTE.s, value) : null,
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
        const initializers = [];
        for (const { name, shape, dtype, values } of this.#initializers) {
            const data = await values();
            const raw = dtype === "int64" ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : tensorBytes(data, dtype);
            initializers.push(bytesField(GRAPH.initializer, message(
                ...shape.map((size) => varint(TENSOR.dims, size)),
                varint(TENSOR.dataType, dtype === "int64" ? INT64 : onnxDType(dtype)),
                string(TENSOR.name, name),
                bytesField(TENSOR.rawData, raw.slice())
            )));
        }
        return message(...nodes, ...extra, ...initializers);
    }
}
