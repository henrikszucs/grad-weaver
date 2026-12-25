// The `accumulate` attribute of the products (matmul, matmulTransposed, dense): what their float
// sums are added up in, "float64" by default or "float32" (ops/definitions/linalg.js ACCUMULATE,
// the compile option of decision 1 of the inference-speed plan). Its rules, the graph's default
// (Graph's `accumulate`), which a product's gradients follow, and the reference's sums.

import assert from "node:assert/strict";
import { test } from "node:test";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { deserializeGraph, serializeGraph } from "../../../src/core/graph/serialize.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { newGraph } from "../../helpers/helpers.js";

test("matmul, matmulTransposed and dense take accumulate: float64 by default, or float32, and nothing else", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [3, 4]);
    const w = ops.input("w", [4, 5]);
    const bias = ops.input("bias", [5]);
    assert.equal(ops.matmul(x, w).node.attrs.accumulate, "float64");
    assert.equal(ops.matmul(x, w, "float32").node.attrs.accumulate, "float32");
    assert.equal(ops.matmulTransposed(x, ops.input("wt", [5, 4]), null, [1, 0]).node.attrs.accumulate, "float64");
    assert.equal(ops.dense(x, w, bias, "relu", "float32").node.attrs.accumulate, "float32");
    assert.throws(() => ops.matmul(x, w, "float16"), /matmul: "accumulate" must be "float64" or "float32", not "float16"/);
    assert.throws(() => ops.dense(x, w, bias, "linear", "half"), /"accumulate" must be "float64" or "float32"/);
    // The forward convolutions have it too; their gradients' ops sum in float64.
    const image = ops.input("image", [2, 5, 5, 3]);
    const kernel = ops.input("kernel", [3, 3, 3, 4]);
    assert.equal(ops.conv2d(image, kernel).node.attrs.accumulate, "float64");
    assert.equal(ops.conv2dBias(image, kernel, ops.input("offsets", [4]), [1, 1], "same", "relu", [1, 1], 1, null, "float32").node.attrs.accumulate, "float32");
    assert.throws(() => ops.conv2d(image, kernel, [1, 1], "same", [1, 1], 1, null, "float16"), /conv2d: "accumulate" must be/);
});

test("a graph's accumulate is given to the products made in it without one of their own, and to their gradients, and is saved", () => {
    const { graph, ops } = newGraph();
    graph.accumulate = "float32";
    const x = ops.input("x", [3, 4]);
    const w = ops.input("w", [4, 5]);
    const product = ops.matmul(x, w);
    const kept = ops.matmul(x, w, "float64");
    assert.equal(product.node.attrs.accumulate, "float32");
    assert.equal(kept.node.attrs.accumulate, "float64", "a product's own stays");
    assert.equal(ops.dense(x, w, ops.input("bias", [5])).node.attrs.accumulate, "float32");
    // Other ops have no such attribute and get none.
    assert.equal(ops.add(x, x).node.attrs.accumulate, undefined);
    const before = graph.nodes.length;
    const [gradient] = gradients(graph, ops, ops.reduceSum(product), [w]);
    assert.ok(gradient !== undefined);
    const made = graph.nodes.slice(before).filter((node) => node.op === "matmul");
    assert.ok(made.length > 0 && made.every((node) => node.attrs.accumulate === "float32"), "the gradient's products sum as the graph's");
    // A graph saved and read again has the attribute of each product as it was.
    const again = deserializeGraph(serializeGraph(graph));
    assert.deepEqual(again.nodes.filter((node) => node.op === "matmul").map((node) => node.attrs.accumulate), graph.nodes.filter((node) => node.op === "matmul").map((node) => node.attrs.accumulate));
});

test("the reference sums in float32 where accumulate says so: each product and each addition rounded, k ascending", () => {
    // ((0 + 1e8) + 1) - 1e8: 1 in doubles; in float32, 1e8 + 1 rounds to 1e8, and the sum is 0.
    const { graph, ops } = newGraph();
    const a = ops.input("a", [1, 3]);
    const b = ops.input("b", [3, 2]);
    const wide = ops.cast(a, "float64");
    const fetches = [
        ops.matmul(a, b), ops.matmul(a, b, "float32"),
        ops.dense(a, b, ops.input("bias", [2]), "linear", "float32"),
        ops.matmulTransposed(a, ops.transpose(b), null, [1, 0], "float32"),
        ops.conv2d(ops.reshape(a, [1, 1, 1, 3]), ops.reshape(b, [1, 1, 3, 2]), [1, 1], "valid", [1, 1], 1, null, "float32"),
        // float64 sums and integer ones are not affected.
        ops.matmul(wide, ops.cast(b, "float64"), "float32"),
        ops.matmul(ops.cast(a, "int32"), ops.cast(b, "int32"), "float32")
    ];
    const feeds = {
        "a": new Tensor([1e8, 1, -1e8], [1, 3]),
        "b": new Tensor([1, 2, 1, 2, 1, 2], [3, 2]),
        "bias": new Tensor([0.5, 0.5], [2])
    };
    const results = run(graph, { feeds, fetches }).map((tensor) => Array.from(tensor[VALUES]));
    assert.deepEqual(results[0], [1, 2]);
    assert.deepEqual(results[1], [0, 0]);
    assert.deepEqual(results[2], [0.5, 0.5]);
    assert.deepEqual(results[3], [0, 0]);
    assert.deepEqual(results[4], [0, 0]);
    assert.deepEqual(results[5], [1, 2]);
    assert.deepEqual(results[6], [1, 2]);
});

test("integers of every width sum exactly under accumulate float32: only floats below float64 are rounded", () => {
    // 32767 * 32767 = 1073676289, whose low 16 bits are 1; summed in float32 it rounds to a
    // multiple of 64, and the result would be 0. 300 products of 255 * 255 are 19507500, 44 in uint8.
    const { graph, ops } = newGraph();
    const a = ops.input("a", [1, 1], "int16");
    const bytes = ops.input("bytes", [1, 300], "uint8");
    const fetches = [
        ops.matmul(a, a, "float32"),
        ops.matmul(bytes, ops.transpose(bytes), "float32"),
        ops.conv2d(ops.reshape(a, [1, 1, 1, 1]), ops.reshape(a, [1, 1, 1, 1]), [1, 1], "valid", [1, 1], 1, null, "float32")
    ];
    const feeds = { "a": new Tensor([32767], [1, 1], { "dtype": "int16" }), "bytes": new Tensor(new Array(300).fill(255), [1, 300], { "dtype": "uint8" }) };
    const results = run(graph, { feeds, fetches }).map((tensor) => Array.from(tensor[VALUES]));
    assert.deepEqual(results, [[1], [44], [1]]);
});
