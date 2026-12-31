// Graph serialization and hashing (see "Compatibility" in
// docs/plans/2026-11-27-core-architecture.md). A serialized graph is plain JSON-compatible data: op
// names and versions, attributes (encoded by encoding.js), how nodes are connected, and the
// codebook dtypes it uses (codebooks.js). It holds nothing backend-specific. It is what saved
// models and remote peers are built on (and hashGraph() what caches of compiled steps would be). Variable values are not part of it;
// they are stored separately.

import { getOp, hasOp } from "../../ops/registry.js";
import { hashString } from "../random.js";
import { codebooksOf, defineGraphDTypes } from "./codebooks.js";
import { decodeAttribute, encodeAttribute } from "./encoding.js";
import { Graph } from "./graph.js";


// Raise when the meaning of the data changes. Format 2: constants of packed dtypes are stored
// as their packed codes, and codebook levels as float32 bytes. Format 3: a variable has a
// `masterDType`, what it is kept in (master weights), next to `dtype`, what it is used in.
// Format 4: a shape may hold a multiple of the batch dimension, "batch*4". Format 5: a variable
// of a signed integer dtype may be kept in a float, a scaled weight (core/dtype/scaled.js), whose
// reads a fakeQuantize follows. Formats 3 and 4 are format 5 without those, so all three are read.
export const GRAPH_FORMAT = 5;
const READABLE_FORMATS = [3, 4, 5];

// Anything below U+0020, and U+007F.
const CONTROL_CHARACTER = /[\u0000-\u001f\u007f]/;

// True for an input as a node stores it: [node index, output index].
const isReference = (input) => Array.isArray(input) && input.length === 2 && input.every((part) => Number.isInteger(part));

/**
 * The graph as plain data:
 * { format, dtypes: [{ name, bits, levels: { bytes } }], variables: [{ name, shape, dtype, masterDType, trainable, frozen }],
 *   nodes: [{ op, version, inputs: [[node index, output index]], attrs, scope }] }
 * `dtypes` lists the codebook dtypes in use, with their levels as float32 bytes; the names of
 * all other dtypes say everything. `bytes` is base64 text. `frozen` is there only where true (a
 * reader that does not know it keeps the variable from training, as it is).
 */
export function serializeGraph(graph) {
    return {
        "format": GRAPH_FORMAT,
        "dtypes": codebooksOf(graph),
        "variables": [...graph.variables.values()].map(({ name, shape, dtype, masterDType, trainable, frozen }) => ({ name, "shape": [...shape], dtype, masterDType, trainable, ...(frozen ? { frozen } : {}) })),
        "nodes": graph.nodes.map((node) => ({
            "op": node.op,
            "version": node.version,
            "inputs": node.inputs.map((input) => [input.node.id, input.index]),
            "attrs": Object.fromEntries(Object.entries(node.attrs).map(([name, value]) => [name, encodeAttribute(value, node.attrs, node.op)])),
            "scope": node.scope
        }))
    };
}

/**
 * The serialized form of only the nodes that the nodes at `roots` (positions in `data.nodes`)
 * depend on, in their order, with only the variables those nodes use. A saved model holds the
 * part of a model's graph that its layers, losses and metrics made (see model/build/saved.js), and a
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
        if (!Array.isArray(node.inputs) || !node.inputs.every(isReference)) {
            throw new TypeError(`Node ${index}: its inputs must be stored as an array of pairs, [node, output], of whole numbers.`);
        }
        needed.add(index);
        for (const [source] of node.inputs) {
            if (source < 0 || source >= index) {
                throw new RangeError(`Node ${index} refers to node ${source}, which does not exist before it.`);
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
 * Variables come back without initial values; their values are loaded separately. Or, by name,
 * as `starts` says ({ initializer, initialValue, seedName } of a variable: those of the graph that
 * the data was made from, precision/uniform.js).
 */
export function deserializeGraph(data, starts) {
    if (data === null || typeof data !== "object" || !READABLE_FORMATS.includes(data.format)) {
        throw new Error(`Unknown graph format ${String(data?.format)}; this version reads formats ${READABLE_FORMATS.slice(0, -1).join(", ")} and ${READABLE_FORMATS.at(-1)}.`);
    }
    defineGraphDTypes(data);
    if (!Array.isArray(data.nodes) || !Array.isArray(data.variables)) {
        throw new TypeError("A graph must be stored with an array of nodes and an array of variables.");
    }
    const graph = new Graph();
    for (const { name, shape, dtype, masterDType, trainable, frozen = false } of data.variables) {
        if (typeof dtype !== "string" || typeof masterDType !== "string") {
            throw new TypeError(`Variable "${String(name)}": the dtype and the master dtype must be stored as names.`);
        }
        graph.addVariable(name, shape, { dtype, masterDType, trainable, frozen, ...starts?.get(name) });
    }
    for (const [index, node] of data.nodes.entries()) {
        // Data from a file or a peer: what is not a node is damage, said so, not a TypeError of
        // the code below.
        const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
        if (!isObject(node) || !Array.isArray(node.inputs) || !node.inputs.every(isReference) || !isObject(node.attrs)) {
            throw new TypeError(`Node ${index} ("${String(node?.op)}") is damaged: a node is stored as an object, with its inputs as an array of pairs of whole numbers and its attributes as an object.`);
        }
        // Older versions of an op stay registered, so that graphs saved with them still load.
        if (!Number.isInteger(node.version)) {
            throw new TypeError(`Node ${index} ("${String(node.op)}") has no op version.`);
        }
        if (!hasOp(node.op)) {
            throw new Error(`Unknown op "${String(node.op)}" (node ${index}): this process does not know it. An op of your own or of a plugin is defined with gw.ops.define() before a model that uses it is loaded.`);
        }
        const op = getOp(node.op, node.version);
        if (node.scope !== null && node.scope !== undefined && typeof node.scope !== "string") {
            throw new TypeError(`Node ${index} ("${node.op}"): the scope must be a string.`);
        }
        // A scope is a layer's name, which tools show and exports write: no line breaks or other
        // control characters, wherever the data comes from.
        if (typeof node.scope === "string" && CONTROL_CHARACTER.test(node.scope)) {
            throw new TypeError(`Node ${index} ("${node.op}"): the scope must not hold control characters.`);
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

// A 32-bit hash as 8 hexadecimal digits.
const hex = (hash) => hash.toString(16).padStart(8, "0");

/**
 * A fingerprint of the graph: equal for graphs with the same nodes, attributes, variables and
 * scopes (the layer names that tools show for each node), different (with overwhelming
 * likelihood) otherwise. 16 hexadecimal digits.
 * Not a cryptographic hash: it identifies cache entries, it does not protect anything.
 */
export function hashGraph(graph) {
    const text = JSON.stringify(serializeGraph(graph));
    return hex(hashString(text)) + hex(hashString(text, 0x9747b28c));
}
