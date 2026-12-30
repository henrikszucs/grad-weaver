// The "js" kernel of argTopK (src/backend/js/kernels/top.js), which "wasm" inherits, against the
// interpreter, whose argTopK is argSort's first k: rows long enough for its heap and short enough
// for the whole order, k from 1 to the row, both directions, an inner axis, ties, NaN, infinities
// and -0, in a dtype of each kind; topK, made of it and takeAlong, beside it.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Random } from "../../../src/core/random.js";
import { compareWithInterpreter, CPU, newGraph, sizeOf } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "cpu-top" });
const random = new Random(12, "cpu-top");

// Values of a dtype with ties and its edges: whole numbers for integers and bool.
function valuesOf(dtype, count) {
    if (dtype === "bool") {
        return Array.from({ "length": count }, () => random.below(2));
    }
    if (dtype.startsWith("int") || dtype.startsWith("uint")) {
        return Array.from({ "length": count }, () => random.below(9) - (dtype.startsWith("u") ? 0 : 4));
    }
    const edges = [NaN, Infinity, -Infinity, -0, 0, 1.5];
    return Array.from({ "length": count }, () => (random.below(5) === 0 ? edges[random.below(edges.length)] : Math.round(random.normal() * 8) / 4));
}

test("argTopK on the CPU gives the interpreter's positions, by the kernel, and topK its values", () => {
    for (const dtype of ["float32", "float64", "int32", "uint8", "bool", "bfloat16", "float16", "int4"]) {
        for (const [shape, axis] of [[[3, 400], 1], [[2, 70, 3], 1], [[5, 9], -1], [[40, 2], 0]]) {
            const length = shape.at(axis);
            for (const k of new Set([1, 3, Math.floor(length / 8), length])) {
                for (const largest of [true, false]) {
                    const { graph, ops } = newGraph();
                    const x = ops.input("x", shape, dtype);
                    const fetches = [ops.argTopK(x, k, axis, largest), ops.topK(x, k, axis, largest)];
                    const feeds = { "x": [valuesOf(dtype, sizeOf(shape)), shape, dtype] };
                    const options = { "backend": CPU.name, device };
                    compareWithInterpreter(graph, { fetches }, feeds, options);
                    const executable = new Executable(graph, { fetches }, options);
                    const kernels = executable.plan().nodes.map((node) => node.kernel);
                    executable.dispose();
                    assert.ok(kernels.includes("js.argTopK.heap"), `${dtype} ${JSON.stringify(shape)} k ${k}: ${kernels.join(", ")}`);
                }
            }
        }
    }
});
