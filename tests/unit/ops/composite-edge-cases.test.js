// Edge cases of the composite ops (src/ops/definitions/composite/): integer and bool inputs of
// the ops that calculate in floats, reduceMaxGrad with a gradient that is no native float, and
// attentionGrad (and attentionDropoutGrad) of an empty batch. Each a fixed bug; the compiled step agrees with the
// interpreter bit for bit.

import assert from "node:assert/strict";
import { test } from "node:test";
import "../../../src/backend/js/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { BinaryCrossEntropy } from "../../../src/losses/index.js";
import { assertClose, compareWithInterpreter, CPU, evaluate, newGraph } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "composite-edge-cases" });

// Runs a step with the interpreter and as compiled, and checks that the results are identical.
const runBoth = (graph, step, feeds = {}) => compareWithInterpreter(graph, step, feeds, { "backend": CPU.name, device });

const INTEGERS = [["uint8", [0, 1, 2, 200, 255, 3]], ["int8", [-128, -100, 0, 1, 100, 127]], ["uint32", [0, 1, 3, 20, 4294967295, 7]], ["bool", [0, 1, 1, 0, 0, 1]], ["int32", [-70000, -1, 0, 2, 5, 70000]]];

// A fixed bug: sigmoid negated |x| in the dtype of x, which wraps for an unsigned integer (so
// every positive value gave 0), and softmax and logSoftmax subtracted the largest value in it,
// which wraps too (NaN for uint8, the wrong class for int8 scores far apart).
test("sigmoid, softmax and logSoftmax of integers and bools are those of the same values as float32", async () => {
    for (const [dtype, values] of INTEGERS) {
        for (const build of [(ops, x) => ops.sigmoid(x), (ops, x) => ops.softmax(x), (ops, x) => ops.logSoftmax(x), (ops, x) => ops.softmax(x, 0), (ops, x) => ops.logSoftmax(x, 0)]) {
            const results = [];
            for (const each of [dtype, "float32"]) {
                const { graph, ops } = newGraph();
                const result = build(ops, ops.input("x", [2, 3], each));
                assert.equal(result.dtype, "float32");
                // Bit for bit as compiled, with the batch dimension and without it.
                results.push(runBoth(graph, { "fetches": [result] }, { "x": [values, [2, 3], each] })[0]);
                const batched = newGraph();
                runBoth(batched.graph, { "fetches": [build(batched.ops, batched.ops.input("x", [BATCH, 3], each))] }, { "x": [values, [2, 3], each] });
            }
            // float32 holds every one of these values but 2^32 - 1, which it rounds to 2^32.
            assert.deepEqual(results[0], results[1], dtype);
        }
    }
    const { graph, ops } = newGraph();
    const [sigmoid, softmax] = await evaluate(graph, [ops.sigmoid(ops.constant([0, 1, 255], [3], "uint8")), ops.softmax(ops.constant([-100, 100], [2], "int8"))]);
    assertClose(sigmoid.values, [0.5, 1 / (1 + Math.exp(-1)), 1]);
    assert.deepEqual(softmax.values, [0, 1]);
});

test("binary cross-entropy of integer scores is that of the same scores as float32", () => {
    const loss = new BinaryCrossEntropy();
    const results = [];
    for (const dtype of ["uint8", "float32"]) {
        const { graph, ops } = newGraph();
        const perSample = loss.call(ops.input("y", [BATCH, 3], dtype), ops.input("x", [BATCH, 3], dtype), ops);
        assert.equal(perSample.dtype, "float32");
        results.push(runBoth(graph, { "fetches": [perSample] }, { "x": [[0, 1, 200, 3, 0, 2], [2, 3], dtype], "y": [[1, 0, 1, 1, 0, 0], [2, 3], dtype] })[0]);
    }
    assert.deepEqual(results[0], results[1]);
    // -log(sigmoid) of the true answers: log 2, 1 + log(1 + e^-1), 0; and of the second sample.
    const softplus = (score) => Math.max(score, 0) + Math.log1p(Math.exp(-Math.abs(score)));
    assertClose(results[0], [(softplus(0) + softplus(1) + softplus(200) - 200) / 3, (softplus(3) - 3 + softplus(0) + softplus(2)) / 3]);
});

// A fixed bug: the op declared the dtype of g, and its decomposition divides, which gives a
// float: "The decomposition of op reduceMaxGrad gives float32, but the op int32".
test("reduceMaxGrad takes a gradient of integers, bools or a packed float", async () => {
    const x = [3, 7, 7, 1, 5, 5];
    for (const [dtype, expected] of [["int32", "float32"], ["uint8", "float32"], ["bool", "float32"], ["fp8_e4m3", "fp8_e4m3"], ["float16", "float16"], ["float64", "float64"]]) {
        const g = dtype === "bool" ? [1, 1] : [6, 3];
        for (const keepDims of [false, true]) {
            const { graph, ops } = newGraph();
            const values = ops.input("x", [2, 3], "float32");
            const largest = ops.reduceMax(values, [1], keepDims);
            const shape = keepDims ? [2, 1] : [2];
            const result = ops.reduceMaxGrad(values, largest, ops.input("g", shape, dtype), [1], keepDims);
            assert.equal(result.dtype, expected, dtype);
            const [shares] = runBoth(graph, { "fetches": [result] }, { "x": [x, [2, 3], "float32"], "g": [g, shape, dtype] });
            // The two elements that tie share the gradient.
            assert.deepEqual(shares, dtype === "bool" ? [0, 0.5, 0.5, 0, 0.5, 0.5] : [0, 3, 3, 0, 1.5, 1.5], `${dtype}, keepDims ${keepDims}`);
        }
    }
});

// A fixed bug: the decomposition left the size of each flattened gradient to a -1, which a
// batch of 0 leaves open, so the interpreter threw where the compiled step gave a result. So also
// with dropout (attentionDropout), whose gradient's decomposition is attentionGrad's.
test("attention and attentionGrad of an empty batch give empty results, compiled or not, also with dropout", () => {
    for (const [causal, dropout] of [[false, false], [true, false], [true, true]]) {
        const { graph, ops } = newGraph();
        const query = ops.input("query", [BATCH, 2, 1, 3]);
        const key = ops.input("key", [BATCH, 4, 1, 3]);
        const value = ops.input("value", [BATCH, 4, 1, 2]);
        const mask = ops.constant(1, [], "bool");
        const gradient = ops.input("gradient", [BATCH, 2, 1, 2]);
        const step = ops.constant(4, [], "uint32");
        const output = dropout ? ops.attentionDropout(query, key, value, mask, step, causal, 0.3) : ops.attention(query, key, value, mask, causal);
        const all = dropout
            ? ops.attentionDropoutGrad(query, key, value, mask, step, output, gradient, causal, 0.3)
            : ops.attentionGrad(query, key, value, mask, output, gradient, causal);
        assert.deepEqual(all.shape, [BATCH, 6 + 12 + 8]);
        const feeds = { "query": [[], [0, 2, 1, 3]], "key": [[], [0, 4, 1, 3]], "value": [[], [0, 4, 1, 2]], "gradient": [[], [0, 2, 1, 2]] };
        assert.deepEqual(runBoth(graph, { "fetches": [output, all] }, feeds), [[], []]);
        // And of a batch of one, as before.
        const numbers = (count, seed) => Array.from({ "length": count }, (_, index) => Math.sin(index * 1.3 + seed));
        const one = { "query": [numbers(6, 1), [1, 2, 1, 3]], "key": [numbers(12, 2), [1, 4, 1, 3]], "value": [numbers(8, 3), [1, 4, 1, 2]], "gradient": [numbers(4, 4), [1, 2, 1, 2]] };
        assert.equal(runBoth(graph, { "fetches": [output, all] }, one)[1].length, 26);
    }
});
