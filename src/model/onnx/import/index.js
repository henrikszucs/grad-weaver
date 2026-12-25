// Import of an ONNX file (gw.model.import(), decision 8 of the model formats plan: a graph where
// the file has only a graph): the ModelProto read (read.js), its graph translated into GradWeaver's
// ops twice, for the training pass and the inference pass (Dropout differs), into one graph
// (context.js, the table in ops/), and made the saved form a .gw file holds ({ graph, model }, a
// model without losses that the caller's losses may complete), which rebuildModel() builds as it
// builds a .gw. The model's inputs keep the file's names and layout, the batch first (with
// `channels: "last"`, its images channels last); the initializers it computes with are its
// variables (weights.js), their values read once the model's variables exist (`incoming`).

import { createBuilder } from "../../../core/graph/builder.js";
import { BATCH } from "../../../core/graph/batch.js";
import { Graph } from "../../../core/graph/graph.js";
import { serializeGraph } from "../../../core/graph/serialize.js";
import { getDType } from "../../../core/dtype/index.js";
import { PassTranslation } from "./context.js";
import { imageInputs, toFirst } from "./layout.js";
import { ONNX_OPS } from "./ops/index.js";
import { readOnnx } from "./read.js";
import { countOf, DTYPES, dtypeName, tensorValues } from "./tensors.js";
import { identity, ImportedWeights, incomingWeights } from "./weights.js";

/** The opsets of the default domain an import reads. */
const IMPORT_OPSETS = { "least": 11, "most": 23 };

// Initializers of at most this many elements are read when the file is (they may be shapes,
// axes or other numbers the translation needs); larger ones once the model's variables exist.
const READ_EARLY = 4096;

const KIND = "ONNX file";
const isDefault = (domain) => domain === "" || domain === "ai.onnx";
const fail = (what) => new TypeError(`Importing ONNX: ${what}.`);

// The opset of the default domain, checked.
function opsetOf(model) {
    const opset = model.opsets.get("") ?? model.opsets.get("ai.onnx");
    if (opset === undefined) {
        throw fail("the file imports no opset of ONNX's default domain");
    }
    if (opset < IMPORT_OPSETS.least) {
        throw fail(`the file is of opset ${opset}, and opsets ${IMPORT_OPSETS.least} to ${IMPORT_OPSETS.most} are read: convert it with onnx.version_converter.convert_version(model, ${IMPORT_OPSETS.least}) (Python's onnx package)`);
    }
    if (opset > IMPORT_OPSETS.most) {
        throw fail(`the file is of opset ${opset}, newer than the ${IMPORT_OPSETS.most} read`);
    }
    return opset;
}

// Every node whose op is not in the table, listed with its name, in one error.
function requireKnownOps(nodes) {
    const unknown = nodes.filter((node) => !isDefault(node.domain) || !Object.hasOwn(ONNX_OPS, node.op));
    if (unknown.length > 0) {
        const listed = unknown.map((node) => `${isDefault(node.domain) ? "" : `${node.domain}.`}${node.op} ("${node.name || node.outputs[0]}")`);
        throw fail(`the file has ops that are not read: ${[...new Set(listed)].join(", ")}`);
    }
}

// The graph inputs of the model inputs (the inputs that are not initializers): their shapes, the
// batch first, other named dimensions from `shapes`; int64 taken as int32.
function modelInputs(model, initializers, shapes, notes) {
    const inputs = model.graph.inputs.filter((input) => !initializers.has(input.name));
    if (shapes !== undefined && (shapes === null || typeof shapes !== "object")) {
        throw new TypeError("model.import(): \"shapes\" gives the shapes of an ONNX file's inputs, as { name: [null, 128] }.");
    }
    for (const name of Object.keys(shapes ?? {})) {
        if (!inputs.some((input) => input.name === name)) {
            throw new TypeError(`model.import(): "shapes" names "${name}", which is not an input of the file (${inputs.map((input) => `"${input.name}"`).join(", ")}).`);
        }
    }
    return inputs.map(({ name, code, dims }) => {
        const dtype = DTYPES.get(code);
        if (dtype === undefined || dims === null) {
            throw fail(dims === null ? `input "${name}" has no shape in the file` : `input "${name}" is ${dtypeName(code)}, which GradWeaver has no dtype for`);
        }
        if (dtype === "int64") {
            notes.push({ "level": "info", "code": "import-int64-input", "message": `Input "${name}" is int64 in the ONNX file and int32 here (GradWeaver has no int64): give it int32 values.` });
        }
        const given = shapes?.[name];
        if (given !== undefined && (!Array.isArray(given) || given.length !== dims.length)) {
            throw new TypeError(`model.import(): the shape of input "${name}" in "shapes" must be a list of ${dims.length} sizes, as the file's [${dims.map((dim) => dim ?? "?").join(", ")}].`);
        }
        const shape = dims.map((dim, axis) => (axis === 0 ? BATCH : given?.[axis] ?? dim));
        const unknown = shape.filter((dim) => dim !== BATCH && !Number.isInteger(dim));
        if (dims.length === 0 || unknown.length > 0) {
            throw fail(dims.length === 0 ? `input "${name}" is a scalar, and a model input has the batch first` : `input "${name}" has the dimension${unknown.length > 1 ? "s" : ""} ${unknown.map((dim) => `"${dim}"`).join(", ")}, whose size the option "shapes" gives: { "shapes": { "${name}": [null, ${dims.slice(1).map((dim) => (typeof dim === "number" ? dim : 128)).join(", ")}] } }`);
        }
        return { name, shape, "dtype": dtype === "int64" ? "int32" : dtype, "fixed": typeof dims[0] === "number" ? dims[0] : null };
    });
}

// The file's outputs the model gives: all of them, or those `names` list, in that order; and the
// nodes they need, in the file's order (the others are not read: a head the caller leaves out, or
// what nothing reads, as a file the exporter did not optimize has: PyTorch's batch normalization's
// statistics of the batch, with optimize=False).
function chosenOutputs(graph, chosen) {
    const known = new Map(graph.outputs.map((output) => [output.name, output]));
    if (chosen !== undefined && (!Array.isArray(chosen) || chosen.length === 0 || chosen.some((name) => !known.has(name)) || new Set(chosen).size !== chosen.length)) {
        throw new TypeError(`model.import(): "outputs" lists outputs of the ONNX file by name, each once, and the file has ${[...known.keys()].map((name) => `"${name}"`).join(", ")}.`);
    }
    const names = chosen ?? [...known.keys()];
    const needed = new Set(names);
    const nodes = graph.nodes.toReversed().filter((node) => node.outputs.some((name) => needed.has(name)) && node.inputs.every((name) => needed.add(name)));
    return { "outputs": names.map((name) => known.get(name)), "nodes": nodes.reverse() };
}

/**
 * Reads an ONNX model from `bytes`: { saved: { graph, model }, incoming, notes }, the saved form
 * that rebuildModel() builds (a model without losses), the reading of its variables' values, and
 * what the import has to tell. Options: `shapes` (sizes of named dimensions, by input), `trainable`
 * (true, false or a function of an initializer's name), `files` (external data, by file name),
 * `channels` ("first", the file's layout, or "last": image inputs channels last), `outputs` (the
 * names of the file's outputs the model gives; all by default).
 */
export async function importOnnx(bytes, { shapes, trainable = true, files, channels = "first", "outputs": chosen } = {}) {
    if (typeof trainable !== "boolean" && typeof trainable !== "function") {
        throw new TypeError("model.import(): \"trainable\" must be true, false or a function of an initializer's name.");
    }
    if (channels !== "first" && channels !== "last") {
        throw new TypeError("model.import(): \"channels\" must be \"first\" (the file's layout, the default) or \"last\" (images [batch, ...sizes, channels]).");
    }
    const model = await readOnnx(bytes);
    const opset = opsetOf(model);
    const notes = [];
    if (model.functions > 0 || model.graph.sparse > 0) {
        throw fail(model.functions > 0 ? "the file has local functions, which are not read yet" : "the file has sparse initializers, which are not read");
    }
    const { "outputs": graphOutputs, nodes } = chosenOutputs(model.graph, chosen);
    requireKnownOps(nodes);
    const valuesOf = (name) => tensorValues(initializers.get(name).tensor, bytes, files, KIND);
    const initializers = new Map(model.graph.initializers.map((tensor) => [tensor.name, { tensor, "values": null }]));
    const records = new Map();
    for (const [name, initializer] of initializers) {
        const { tensor } = initializer;
        const float = tensor.dtype !== null && tensor.dtype !== "int64" && getDType(tensor.dtype).kind === "float";
        if (!float || countOf(tensor.dims) <= READ_EARLY) {
            initializer.values = await valuesOf(name);
        }
        // A float that a computation reads is a weight; anything else (integers, a float scalar) a constant.
        records.set(name, float && tensor.dims.length > 0
            ? { "kind": "weight", name, "permutation": identity(tensor.dims.length), "dims": tensor.dims, "values": initializer.values }
            : { "kind": "constant", "values": Array.from(initializer.values), "shape": tensor.dims, "dtype": tensor.dtype, "initializer": name });
    }
    for (const node of nodes) {
        for (const [key, value] of node.attributes) {
            if (value?.fields instanceof Map) {
                node.attributes.set(key, { "kind": "constant", "values": Array.from(await tensorValues(value, bytes, files, KIND)), "shape": value.dims, "dtype": value.dtype });
            }
        }
    }
    const inputs = modelInputs(model, initializers, shapes, notes);
    if (inputs.length === 0) {
        throw fail("the file's graph has no inputs");
    }
    const graph = new Graph();
    const ops = createBuilder(graph);
    // An image input channels last takes [batch, ...sizes, channels]; the graph sees the file's layout.
    const images = channels === "last" ? imageInputs(nodes, new Set(inputs.map(({ name }) => name))) : new Set();
    for (const { name, shape, dtype } of inputs) {
        const perm = images.has(name) && shape.length >= 3 ? toFirst(shape.length) : null;
        const tensor = ops.input(`input:${name}`, perm ? [shape[0], ...shape.slice(2), shape[1]] : shape, dtype);
        records.set(name, perm ? { "kind": "tensor", tensor, perm } : { "kind": "tensor", tensor });
    }
    const weights = new ImportedWeights(graph, initializers, trainable);
    let size = null;
    const batchSize = () => {
        size ??= ops.dim(records.get(inputs[0].name).tensor, 0);
        return size;
    };
    const outputs = {};
    // How many nodes and outputs read each value: a pattern is read as one op only where nothing else reads its middle.
    const uses = new Map();
    [...nodes.flatMap((node) => node.inputs), ...graphOutputs.map(({ name }) => name)].forEach((name) => uses.set(name, (uses.get(name) ?? 0) + 1));
    for (const pass of ["training", "inference"]) {
        const translation = new PassTranslation({ graph, ops, weights, records, "training": pass === "training", opset, batchSize, "fixedBatch": inputs[0].fixed, "table": ONNX_OPS, uses });
        for (const node of nodes) {
            translation.translate(node);
        }
        outputs[pass] = graphOutputs.map(({ name }) => translation.tensor(translation.record(name, { name, "op": "output", "outputs": [name] })));
    }
    const data = serializeGraph(graph);
    const ref = (tensor) => [tensor.node.id, tensor.index];
    const description = {
        "inputs": inputs.map(({ name }) => `input:${name}`),
        "targets": [],
        "outputs": { "training": outputs.training.map(ref), "inference": outputs.inference.map(ref), "master": null },
        "extraLosses": [],
        "trainingAssigns": [],
        "lossWeights": [],
        "losses": [],
        "metrics": { "names": [], "variables": [], "updates": { "training": [], "inference": [], "master": [] }, "results": [] },
        "sources": weights.sources
    };
    return { "saved": { "graph": data, "model": description }, "incoming": incomingWeights(weights.made, graph, initializers, valuesOf), notes };
}
