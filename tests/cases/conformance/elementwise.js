// The conformance cases of the element-wise ops, made from each op's definition: every pair (or
// triple) of edge values through broadcasting, random values with the batch dimension, and a
// scalar and an empty tensor. See values.js for the dtypes and values. Free of Node.

import { BATCH } from "../../../src/core/graph/batch.js";
import { DTYPES } from "./values.js";

// As many edge values as a dtype has at most: shapes of this size meet every one.
const EDGES = 27;

// The dtype of each input where it is not the swept one: select's condition.
const INPUT_DTYPES = { "select": ["bool", "x", "x"] };

// Each input's edge values along an axis of its own, so that broadcasting meets every pair (or
// triple): [EDGES, 1] and [1, EDGES] for two inputs.
function crossed(count, index) {
    return Array.from({ "length": count }, (_, axis) => (axis === index ? EDGES : 1));
}

/**
 * The cases of an element-wise op with `count` inputs. The first input is swept over every
 * dtype ("x"); with `pairs` the others are swept over every dtype too ("y"), so that the
 * promotion of two dtypes is met, for the edge values.
 */
export function elementwiseCases(op) {
    const count = op.inputs.length;
    const dtypes = INPUT_DTYPES[op.name] ?? Array.from({ "length": count }, (_, index) => (index === 0 ? "x" : "y"));
    const input = (index, shape, extra = {}) => ({ shape, "dtype": dtypes[index], ...extra });
    const all = (make) => Array.from({ "length": count }, (_, index) => make(index));
    return [
        { "name": "edges", "pairs": count === 2, "inputs": all((index) => input(index, crossed(count, index), { "values": "edges" })) },
        { "name": "random, batch", "inputs": all((index) => input(index, [BATCH, 5], { "feed": [3, 5] })) },
        { "name": "scalar", "inputs": all((index) => input(index, index === 0 ? [2, 3] : [])) },
        { "name": "empty", "inputs": all((index) => input(index, index === 0 ? [0, 3] : [3])) }
    ];
}

// The cases of cast: from every dtype to every dtype, the edge values (each target a case).
export function castCases() {
    return DTYPES.map((dtype) => ({ "name": `to ${dtype}`, "attrs": { dtype }, "inputs": [{ "shape": [EDGES], "dtype": "x", "values": "edges" }] }));
}
