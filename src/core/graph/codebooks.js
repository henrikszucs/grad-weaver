// The codebook dtypes that a serialized graph (serialize.js) carries, with their levels: listed
// when a graph is written, and defined when it is read, or before (a saved model's variables).

import { defineDType, getDType, hasDType } from "../dtype/index.js";
import { getOp } from "../../ops/registry.js";
import { arrayBytes, bytesToText, textToBytes } from "./encoding.js";

// The codebook dtypes a graph uses, with their levels. Every other dtype is described by its
// name alone; a codebook is not, so a graph could not be read without this.
export function codebooksOf(graph) {
    const names = new Set();
    graph.variables.forEach((variable) => names.add(variable.dtype).add(variable.masterDType));
    for (const node of graph.nodes) {
        node.outputs.forEach((output) => names.add(output.dtype));
        // Its attributes of the type "dtype", whatever their names (an lstm's productDType).
        for (const [name, spec] of Object.entries(getOp(node.op, node.version).attrs)) {
            if (spec.type === "dtype" && typeof node.attrs[name] === "string") {
                names.add(node.attrs[name]);
            }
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
    const dtypes = data?.dtypes ?? [];
    if (!Array.isArray(dtypes)) {
        throw new TypeError("The dtypes of a graph must be stored as an array.");
    }
    for (const { name, bits, "levels": stored } of dtypes) {
        if (typeof stored?.bytes !== "string") {
            throw new TypeError(`The levels of dtype "${String(name)}" must be stored as { bytes }.`);
        }
        const bytes = textToBytes(stored.bytes, `The levels of dtype "${String(name)}"`);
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
