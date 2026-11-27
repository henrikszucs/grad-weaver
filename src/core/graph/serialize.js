// Graph serialization and hashing. See "Compatibility" in docs/plans/core-architecture.md.
//
// A serialized graph is plain JSON-compatible data: op names and versions, attributes, and how
// nodes are connected. It holds nothing backend-specific. It is what saved models, compile
// cache keys and remote peers are built on. Variable values are not part of it; they are
// stored separately.

import { getDType } from "../dtype.js";
import { getOp } from "../../ops/registry.js";
import { BATCH } from "./batch.js";
import { Graph } from "./graph.js";

export const GRAPH_FORMAT = 1;

// Raw bytes <-> text, for constants. Exact for every value, including NaN and -0, which
// JSON numbers cannot hold.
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

function encodeAttribute(value) {
    if (ArrayBuffer.isView(value)) {
        return { "bytes": bytesToText(new Uint8Array(value.buffer, value.byteOffset, value.byteLength)) };
    }
    if (Array.isArray(value)) {
        return value.map((item) => (item === BATCH ? "batch" : item));
    }
    return value;
}

function decodeAttribute(value, spec, attrs) {
    if (spec.type === "values") {
        // The typed array is the one the constant's dtype calculates in.
        const { array } = getDType(attrs.dtype);
        const bytes = textToBytes(value.bytes);
        return new array(bytes.buffer, 0, bytes.length / array.BYTES_PER_ELEMENT);
    }
    if (Array.isArray(value)) {
        return value.map((item) => (item === "batch" ? BATCH : item));
    }
    return value;
}

/**
 * The graph as plain data:
 * { format, variables: [{ name, shape, dtype, trainable }],
 *   nodes: [{ op, version, inputs: [[node index, output index]], attrs, scope }] }
 */
export function serializeGraph(graph) {
    return {
        "format": GRAPH_FORMAT,
        "variables": [...graph.variables.values()].map(({ name, shape, dtype, trainable }) => ({ name, "shape": [...shape], dtype, trainable })),
        "nodes": graph.nodes.map((node) => ({
            "op": node.op,
            "version": node.version,
            "inputs": node.inputs.map((input) => [input.node.id, input.index]),
            "attrs": Object.fromEntries(Object.entries(node.attrs).map(([name, value]) => [name, encodeAttribute(value)])),
            "scope": node.scope
        }))
    };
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
    const graph = new Graph();
    for (const { name, shape, dtype, trainable } of data.variables) {
        graph.addVariable(name, shape, { dtype, trainable });
    }
    for (const [index, node] of data.nodes.entries()) {
        const op = getOp(node.op);
        if (op.version !== node.version) {
            throw new Error(`The graph uses op "${node.op}" version ${node.version}, but this version of GradWeaver has version ${op.version}.`);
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
        graph.addNode(node.op, inputs, attrs);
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
 * A fingerprint of the graph: equal for graphs with the same nodes, attributes and variables,
 * different (with overwhelming likelihood) otherwise. 16 hexadecimal digits.
 * Not a cryptographic hash: it identifies cache entries, it does not protect anything.
 */
export function hashGraph(graph) {
    const text = JSON.stringify(serializeGraph(graph));
    return fnv(text, 0x811c9dc5) + fnv(text, 0x9747b28c);
}
