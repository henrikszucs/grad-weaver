// The speed demo's models as ONNX files, written in the page, so that ONNX Runtime Web runs the
// network GradWeaver and TensorFlow.js run, with the same weights: a ModelProto in protobuf's
// wire format, of the few messages and fields these models need (see onnx/onnx.proto). The
// input stays channels last (NHWC), as the other two take it: a Transpose makes it channels
// first for ONNX's Conv and MaxPool, and another turns it back before Flatten, so that the Dense
// layers see the values in the order GradWeaver's Flatten gives them.

const encoder = new TextEncoder();

// protobuf: a varint (non-negative integers below 2^53), a field's key, a length-delimited field.
function varint(value) {
    const bytes = [];
    while (value >= 0x80) {
        bytes.push((value % 0x80) | 0x80);
        value = Math.floor(value / 0x80);
    }
    bytes.push(value);
    return bytes;
}

const key = (field, wire) => varint(field * 8 + wire);

/** A message: its fields, in order, as arrays of bytes (made by the functions below). */
const message = (...fields) => fields.flat();
const number = (field, value) => [...key(field, 0), ...varint(value)];
const bytesField = (field, bytes) => [...key(field, 2), ...varint(bytes.length), ...bytes];
const text = (field, value) => bytesField(field, [...encoder.encode(value)]);
const nested = (field, fields) => bytesField(field, fields);

// AttributeProto: name 1, i 3, ints 8, type 20 (INT 2, INTS 7).
const intAttribute = (name, value) => nested(5, message(text(1, name), number(3, value), number(20, 2)));
const intsAttribute = (name, values) => nested(5, message(text(1, name), ...values.map((value) => number(8, value)), number(20, 7)));

// NodeProto: input 1, output 2, name 3, op_type 4, attribute 5.
function node(type, inputs, output, attributes = []) {
    return nested(1, message(...inputs.map((input) => text(1, input)), text(2, output), text(3, output), text(4, type), ...attributes));
}

// TensorProto: dims 1, data_type 2 (FLOAT 1), name 8, raw_data 9 (little-endian, as typed arrays
// are on every platform browsers run on).
function initializer(name, shape, values) {
    const raw = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
    return nested(5, message(...shape.map((size) => number(1, size)), number(2, 1), text(8, name), bytesField(9, raw)));
}

// ValueInfoProto (input 11, output 12 of the graph): name 1, type 2 > tensor_type 1 > elem_type
// 1, shape 2 > dim 1 > dim_value 1 or dim_param 2.
function valueInfo(field, name, shape) {
    const dims = shape.map((size) => nested(1, typeof size === "number" ? number(1, size) : text(2, size)));
    return nested(field, message(text(1, name), nested(2, message(nested(1, message(number(1, 1), nested(2, message(...dims))))))));
}

// A convolution kernel in GradWeaver's layout [height, width, in, out] as ONNX's [out, in, height, width].
function channelsFirst(kernel, [height, width, inputs, outputs]) {
    const result = new Float32Array(kernel.length);
    for (let h = 0; h < height; h++) {
        for (let w = 0; w < width; w++) {
            for (let i = 0; i < inputs; i++) {
                for (let o = 0; o < outputs; o++) {
                    result[((o * inputs + i) * height + h) * width + w] = kernel[((h * width + w) * inputs + i) * outputs + o];
                }
            }
        }
    }
    return result;
}

/**
 * The ONNX file of a model of speed-runs.js's MODELS with these weights (startingWeights(): a
 * kernel and a bias per layer, in order), as bytes. Its input is "x", [batch, ...model.shape];
 * its output "scores", [batch, model.outputs].
 */
export function onnxModel(model, weights) {
    const nodes = [];
    const initializers = [];
    let last = "x";
    let layer = 0;
    const add = (type, inputs, attributes) => {
        const output = `${type.toLowerCase()}_${nodes.length}`;
        nodes.push(node(type, inputs, output, attributes));
        last = output;
    };
    const parameters = () => {
        const [kernel, bias] = [weights[2 * layer], weights[2 * layer + 1]];
        layer++;
        return [kernel, bias];
    };
    if (model.filters) {
        add("Transpose", [last], [intsAttribute("perm", [0, 3, 1, 2])]);
        for (let index = 0; index < model.filters.length; index++) {
            const [kernel, bias] = parameters();
            const [height, width, inputs, outputs] = kernel.shape;
            initializers.push(initializer(`w${index}`, [outputs, inputs, height, width], channelsFirst(kernel.values, kernel.shape)));
            initializers.push(initializer(`b${index}`, bias.shape, bias.values));
            add("Conv", [last, `w${index}`, `b${index}`], [intsAttribute("kernel_shape", [height, width]), intsAttribute("pads", [1, 1, 1, 1])]);
            add("Relu", [last]);
            add("MaxPool", [last], [intsAttribute("kernel_shape", [2, 2]), intsAttribute("strides", [2, 2])]);
        }
        add("Transpose", [last], [intsAttribute("perm", [0, 2, 3, 1])]);
        add("Flatten", [last], [intAttribute("axis", 1)]);
    }
    const dense = model.hidden.length + 1;
    for (let index = 0; index < dense; index++) {
        const [kernel, bias] = parameters();
        initializers.push(initializer(`k${index}`, kernel.shape, kernel.values));
        initializers.push(initializer(`c${index}`, bias.shape, bias.values));
        add("Gemm", [last, `k${index}`, `c${index}`]);
        if (index < dense - 1) {
            add("Relu", [last]);
        }
    }
    nodes.push(node("Identity", [last], "scores"));
    const graph = message(
        ...nodes,
        text(2, "speed"),
        ...initializers,
        valueInfo(11, "x", ["batch", ...model.shape]),
        valueInfo(12, "scores", ["batch", model.outputs])
    );
    // ModelProto: ir_version 1 (8), producer_name 2, graph 7, opset_import 8 > domain 1, version 2.
    return Uint8Array.from(message(number(1, 8), text(2, "GradWeaver website"), nested(7, graph), nested(8, message(text(1, ""), number(2, 17)))));
}
