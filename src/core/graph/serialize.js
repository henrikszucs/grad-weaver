// Graph serialization and hashing. See "Compatibility" in docs/plans/core-architecture.md.
//
// A serialized graph is plain JSON-compatible data: op names and versions, attributes, and how
// nodes are connected. It holds nothing backend-specific. It is what saved models, compile
// cache keys and remote peers are built on. Variable values are not part of it; they are
// stored separately.

import { defineDType, getDType, hasDType } from "../dtype.js";
import { getOp } from "../../ops/registry.js";
import { BATCH } from "./batch.js";
import { Graph } from "./graph.js";
import { sizeOf } from "./shape.js";

// Raise when the meaning of the data changes. Format 2: constants of packed dtypes are stored
// as their packed codes, and codebook levels as float32 bytes. Format 3: a variable has a
// `masterDType`, what it is kept in (master weights), next to `dtype`, what it is used in.
export const GRAPH_FORMAT = 3;

// Raw bytes <-> text, for constants and codebook levels. Exact for every value, including NaN
// and -0, which JSON numbers cannot hold.
function bytesToText(bytes) {
    let binary = "";
    for (let i = 0; i < bytes.length; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
}

function textToBytes(text) {
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
}

function arrayBytes(array) {
    return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

// The values of a constant are stored as the dtype stores them: the bytes of its typed array
// for a native dtype, the packed codes for a packed one. Not as the array a packed dtype
// calculates in, which is internal and may change.
function encodeAttribute(value, attrs) {
    if (ArrayBuffer.isView(value)) {
        const { packed } = getDType(attrs.dtype);
        return { "bytes": bytesToText(packed ? packed.encode(value) : arrayBytes(value)) };
    }
    if (Array.isArray(value)) {
        return value.map((item) => (item === BATCH ? "batch" : item));
    }
    return value;
}

function decodeAttribute(value, spec, attrs) {
    if (spec.type === "values") {
        if (typeof value?.bytes !== "string") {
            throw new TypeError("The values of a constant must be stored as { bytes }.");
        }
        const dtype = getDType(attrs.dtype);
        const bytes = textToBytes(value.bytes);
        if (dtype.packed) {
            // Packed codes do not say how many there are; the shape does.
            const { shape } = attrs;
            if (!Array.isArray(shape) || !shape.every((dimension) => Number.isInteger(dimension) && dimension >= 0)) {
                throw new TypeError(`A constant of dtype ${dtype.name} needs a shape to read its values.`);
            }
            return dtype.packed.decode(bytes, sizeOf(shape));
        }
        const { array } = dtype;
        if (bytes.length % array.BYTES_PER_ELEMENT !== 0) {
            throw new RangeError(`A constant of dtype ${dtype.name} has ${bytes.length} bytes, which is not a whole number of elements.`);
        }
        return new array(bytes.buffer, 0, bytes.length / array.BYTES_PER_ELEMENT);
    }
    if (Array.isArray(value)) {
        return value.map((item) => (item === "batch" ? BATCH : item));
    }
    return value;
}

// The codebook dtypes a graph uses, with their levels. Every other dtype is described by its
// name alone; a codebook is not, so a graph could not be read without this.
function codebooksOf(graph) {
    const names = new Set();
    graph.variables.forEach((variable) => names.add(variable.dtype).add(variable.masterDType));
    for (const node of graph.nodes) {
        node.outputs.forEach((output) => names.add(output.dtype));
        if (typeof node.attrs.dtype === "string") {
            names.add(node.attrs.dtype);
        }
    }
    // Levels are float32 values. As bytes, -0 stays -0, which a JSON number would not.
    return [...names].sort().map((name) => getDType(name)).filter((dtype) => dtype.levels !== undefined)
        .map(({ name, bits, levels }) => ({ name, bits, "levels": { "bytes": bytesToText(arrayBytes(Float32Array.from(levels))) } }));
}

// Makes the codebook dtypes of a serialized graph known, so that their names can be used
// before the graph is read (a saved model's variables, say). A name that already exists must
// mean the same levels.
export function defineGraphDTypes(data) {
    defineCodebooks(data?.dtypes ?? []);
}

function defineCodebooks(dtypes) {
    if (!Array.isArray(dtypes)) {
        throw new TypeError("The dtypes of a graph must be stored as an array.");
    }
    for (const { name, bits, "levels": stored } of dtypes) {
        if (typeof stored?.bytes !== "string") {
            throw new TypeError(`The levels of dtype "${String(name)}" must be stored as { bytes }.`);
        }
        const bytes = textToBytes(stored.bytes);
        if (bytes.length % 4 !== 0) {
            throw new RangeError(`The levels of dtype "${String(name)}" have ${bytes.length} bytes, which is not a whole number of float32 values.`);
        }
        const levels = Array.from(new Float32Array(bytes.buffer, 0, bytes.length / 4));
        if (!hasDType(name)) {
            defineDType({ name, bits, levels });
            continue;
        }
        const existing = getDType(name);
        const same = existing.bits === bits && existing.levels?.length === levels.length
            && existing.levels.every((level, index) => Object.is(level, levels[index]));
        if (!same) {
            throw new Error(`The graph defines dtype "${String(name)}" differently from the dtype of that name that already exists.`);
        }
    }
}

/**
 * The graph as plain data:
 * { format, dtypes: [{ name, bits, levels: { bytes } }], variables: [{ name, shape, dtype, masterDType, trainable }],
 *   nodes: [{ op, version, inputs: [[node index, output index]], attrs, scope }] }
 * `dtypes` lists the codebook dtypes in use, with their levels as float32 bytes; the names of
 * all other dtypes say everything. `bytes` is base64 text.
 */
export function serializeGraph(graph) {
    return {
        "format": GRAPH_FORMAT,
        "dtypes": codebooksOf(graph),
        "variables": [...graph.variables.values()].map(({ name, shape, dtype, masterDType, trainable }) => ({ name, "shape": [...shape], dtype, masterDType, trainable })),
        "nodes": graph.nodes.map((node) => ({
            "op": node.op,
            "version": node.version,
            "inputs": node.inputs.map((input) => [input.node.id, input.index]),
            "attrs": Object.fromEntries(Object.entries(node.attrs).map(([name, value]) => [name, encodeAttribute(value, node.attrs)])),
            "scope": node.scope
        }))
    };
}

/**
 * The serialized form of only the nodes that the nodes at `roots` (positions in `data.nodes`)
 * depend on, in their order, with only the variables those nodes use. A saved model holds the
 * part of a model's graph that its layers, losses and metrics made (see model/build.js), and a
 * loaded model may leave out the losses or metrics it replaces. Returns { data, indexOf }:
 * indexOf maps a position in `data.nodes` to its position in the result.
 * The data may come from a file, so its references are checked on the way.
 */
export function pruneGraphData(data, roots) {
    if (!Array.isArray(data?.nodes) || !Array.isArray(data.variables)) {
        throw new TypeError("A graph must be stored with an array of nodes and an array of variables.");
    }
    const needed = new Set();
    const pending = [...roots];
    while (pending.length > 0) {
        const index = pending.pop();
        if (needed.has(index)) {
            continue;
        }
        const node = Number.isInteger(index) ? data.nodes[index] : undefined;
        if (node === undefined || node === null) {
            throw new RangeError(`Node ${String(index)} does not exist.`);
        }
        if (!Array.isArray(node.inputs)) {
            throw new TypeError(`Node ${index}: its inputs must be stored as an array.`);
        }
        needed.add(index);
        for (const input of node.inputs) {
            const source = Array.isArray(input) ? input[0] : undefined;
            if (!Number.isInteger(source) || source < 0 || source >= index) {
                throw new RangeError(`Node ${index} refers to node ${String(source)}, which does not exist before it.`);
            }
            pending.push(source);
        }
    }
    const kept = [...needed].sort((a, b) => a - b);
    const indexOf = new Map(kept.map((old, position) => [old, position]));
    const nodes = kept.map((old) => ({ ...data.nodes[old], "inputs": data.nodes[old].inputs.map(([source, output]) => [indexOf.get(source), output]) }));
    const used = new Set(nodes.filter((node) => node.op === "read" || node.op === "assign").map((node) => node.attrs?.variable));
    return { "data": { ...data, nodes, "variables": data.variables.filter((variable) => used.has(variable?.name)) }, indexOf };
}

/**
 * Rebuilds a graph from its serialized form. Every node is added through the op registry
 * again, so shapes and dtypes are checked, and nothing in the data can run code.
 * Variables come back without initial values; their values are loaded separately.
 */
export function deserializeGraph(data) {
    if (data === null || typeof data !== "object" || data.format !== GRAPH_FORMAT) {
        throw new Error(`Unknown graph format ${String(data?.format)}; this version reads format ${GRAPH_FORMAT}.`);
    }
    defineCodebooks(data.dtypes ?? []);
    const graph = new Graph();
    for (const { name, shape, dtype, masterDType, trainable } of data.variables) {
        if (typeof dtype !== "string" || typeof masterDType !== "string") {
            throw new TypeError(`Variable "${String(name)}": the dtype and the master dtype must be stored as names.`);
        }
        graph.addVariable(name, shape, { dtype, masterDType, trainable });
    }
    for (const [index, node] of data.nodes.entries()) {
        // Older versions of an op stay registered, so that graphs saved with them still load.
        if (!Number.isInteger(node.version)) {
            throw new TypeError(`Node ${index} ("${String(node.op)}") has no op version.`);
        }
        const op = getOp(node.op, node.version);
        if (node.scope !== null && node.scope !== undefined && typeof node.scope !== "string") {
            throw new TypeError(`Node ${index} ("${node.op}"): the scope must be a string.`);
        }
        const inputs = node.inputs.map(([source, output]) => {
            const produced = source < index ? graph.nodes[source]?.outputs[output] : undefined;
            if (!produced) {
                throw new RangeError(`Node ${index} ("${node.op}") refers to output ${output} of node ${source}, which does not exist before it.`);
            }
            return produced;
        });
        const attrs = {};
        for (const [name, value] of Object.entries(node.attrs)) {
            if (!Object.hasOwn(op.attrs, name)) {
                throw new TypeError(`Op "${node.op}" has no attribute "${name}".`);
            }
            attrs[name] = decodeAttribute(value, op.attrs[name], node.attrs);
        }
        graph.scope = node.scope ?? null;
        graph.addNode(node.op, inputs, attrs, node.version);
    }
    graph.scope = null;
    return graph;
}

// FNV-1a over a string, from a given starting value.
function fnv(text, start) {
    let hash = start;
    for (let i = 0; i < text.length; i++) {
        hash = Math.imul(hash ^ text.charCodeAt(i), 0x01000193) >>> 0;
    }
    return hash.toString(16).padStart(8, "0");
}

/**
 * A fingerprint of the graph: equal for graphs with the same nodes, attributes, variables and
 * scopes (the layer names that tools show for each node), different (with overwhelming
 * likelihood) otherwise. 16 hexadecimal digits.
 * Not a cryptographic hash: it identifies cache entries, it does not protect anything.
 */
export function hashGraph(graph) {
    const text = JSON.stringify(serializeGraph(graph));
    return fnv(text, 0x811c9dc5) + fnv(text, 0x9747b28c);
}
