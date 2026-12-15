// The ONNX import reads attention written out (a MatMul, a Softmax over its last axis and a
// MatMul, around heads laid out by transposes, as PyTorch's scaled_dot_product_attention is
// exported) as the `attention` op, on files made by hand against the formula in doubles: the
// scale on the query and the key, on the scores (times a number, or divided by one), or none; and
// what keeps its three nodes: weights that another node reads, a mask added to the scores, heads
// too wide for the op to pay.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { INTERNALS } from "../../../src/model/model.js";
import { attribute, onnxFile } from "../../helpers/onnx-files.js";

const [BATCH, STEPS, POSITIONS] = [2, 5, 7];
const values = (count, scale) => Float32Array.from({ "length": count }, (_, index) => Math.sin(index * scale + 1) * 1.5);

/**
 * Attention in doubles: q [batch, steps, heads * size], k and v [batch, positions, heads * size],
 * the scores times `scale`, plus `mask` [steps, positions] if given; [batch, steps, heads * size],
 * with `extra` (the weights of each step summed over heads and positions, times it) added.
 */
function attended(q, k, v, heads, size, scale, { mask = null, extra = 0 } = {}) {
    const result = new Float64Array(BATCH * STEPS * heads * size);
    for (let b = 0; b < BATCH; b++) {
        for (let step = 0; step < STEPS; step++) {
            let total = 0;
            for (let h = 0; h < heads; h++) {
                const at = (length, index) => ((b * length + index) * heads + h) * size;
                const scores = Array.from({ "length": POSITIONS }, (_, position) => {
                    let sum = 0;
                    for (let d = 0; d < size; d++) {
                        sum += q[at(STEPS, step) + d] * k[at(POSITIONS, position) + d];
                    }
                    return sum * scale + (mask ? mask[step * POSITIONS + position] : 0);
                });
                const largest = Math.max(...scores);
                const exps = scores.map((score) => Math.exp(score - largest));
                const sum = exps.reduce((a, c) => a + c, 0);
                exps.forEach((exp, position) => {
                    total += exp / sum;
                    for (let d = 0; d < size; d++) {
                        result[at(STEPS, step) + d] += exp / sum * v[at(POSITIONS, position) + d];
                    }
                });
            }
            for (let index = 0; index < heads * size; index++) {
                result[(b * STEPS + step) * heads * size + index] += extra * total;
            }
        }
    }
    return [...result];
}

/**
 * A file of attention over inputs q, k and v, of `heads` heads of `size`. `scaled`: "operands"
 * (the query and the key times the root of `scale` each), "mul", "mul first" or "div" (the scores
 * times `scale`, as either operand, or divided by its inverse), or null; `mask`: added to the
 * scores; `shared`: the weights also summed and added to the result.
 */
function attentionFile(heads, size, scale, { scaled = null, mask = null, shared = false } = {}) {
    const width = heads * size;
    const number = (graph, value) => graph.constant(Float32Array.of(value), [1], "float32");
    const build = (graph) => {
        const split = (name, length, perm, by) => {
            const laid = graph.node("Transpose", [graph.node("Reshape", [name, graph.int64([0, length, heads, size])])], { "perm": attribute.ints(perm) });
            return by === null ? laid : graph.node("Mul", [laid, number(graph, by)]);
        };
        const root = scaled === "operands" ? Math.sqrt(scale) : null;
        let scores = graph.node("MatMul", [split("q", STEPS, [0, 2, 1, 3], root), split("k", POSITIONS, [0, 2, 3, 1], root)]);
        if (scaled === "mul" || scaled === "mul first") {
            scores = graph.node("Mul", scaled === "mul" ? [scores, number(graph, scale)] : [number(graph, scale), scores]);
        } else if (scaled === "div") {
            scores = graph.node("Div", [scores, number(graph, 1 / scale)]);
        }
        if (mask) {
            scores = graph.node("Add", [scores, graph.constant(Float32Array.from(mask), [STEPS, POSITIONS], "float32")]);
        }
        const weights = graph.node("Softmax", [scores], { "axis": attribute.int(-1) });
        const mixed = graph.node("MatMul", [weights, split("v", POSITIONS, [0, 2, 1, 3], null)]);
        const joined = graph.node("Reshape", [graph.node("Transpose", [mixed], { "perm": attribute.ints([0, 2, 1, 3]) }), graph.int64([0, STEPS, width])], {}, shared ? {} : { "named": "y" });
        if (shared) {
            const sums = graph.node("ReduceSum", [graph.node("ReduceSum", [weights, graph.int64([3])], { "keepdims": attribute.int(0) }), graph.int64([1])], { "keepdims": attribute.int(0) });
            graph.node("Add", [joined, graph.node("Reshape", [sums, graph.int64([0, STEPS, 1])])], {}, { "named": "y" });
        }
    };
    const input = (name, length) => ({ name, "dtype": "float32", "dims": ["batch", length, width] });
    return onnxFile({ "opset": 17, "inputs": [input("q", STEPS), input("k", POSITIONS), input("v", POSITIONS)], "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch", STEPS, width] }], build });
}

// The ops of the imported file's prediction, and what it predicts for q, k and v.
async function imported(files, q, k, v, width) {
    const model = await gw.model.import(files["model.onnx"]);
    const ops = [...neededNodes(model[INTERNALS]().built.predict.fetches, [])].map((node) => node.op);
    const tensors = [[q, STEPS], [k, POSITIONS], [v, POSITIONS]].map(([data, length]) => new gw.data.Tensor(data, [BATCH, length, width]));
    const [result] = await model.predict(tensors);
    const numbers = [...await result.data()];
    [...tensors, result].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return { ops, numbers };
}

const close = (actual, expected, what) => {
    assert.equal(actual.length, expected.length, what);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 2e-5, `${what}: ${value} for ${expected[index]} at ${index}`));
};
const count = (ops, op) => ops.filter((each) => each === op).length;

test("attention written as MatMul, Softmax, MatMul is one attention op, whichever way it is scaled, and no transpose", async () => {
    const [heads, size] = [2, 4];
    const [q, k, v] = [values(BATCH * STEPS * 8, 0.37), values(BATCH * POSITIONS * 8, 0.53), values(BATCH * POSITIONS * 8, 0.71)];
    for (const [scaled, scale] of [["operands", 0.5], ["mul", 0.5], ["mul first", 0.25], ["div", 0.5], [null, 1]]) {
        const { ops, numbers } = await imported(await attentionFile(heads, size, scale, { scaled }), q, k, v, heads * size);
        close(numbers, attended(q, k, v, heads, size, scale), `scaled by ${scaled}`);
        assert.equal(count(ops, "attention"), 1, `scaled by ${scaled}: ${ops.join(" ")}`);
        // The heads' transposes meet the op's layout and go, the scale's product moved before them.
        assert.deepEqual(["softmax", "matmul", "transpose"].map((op) => count(ops, op)), [0, 0, 0], `scaled by ${scaled}: ${ops.join(" ")}`);
    }
});

test("what is not read as attention keeps its nodes: shared weights, a mask added, heads too wide to pay", async () => {
    const [q, k, v] = [values(BATCH * STEPS * 8, 0.37), values(BATCH * POSITIONS * 8, 0.53), values(BATCH * POSITIONS * 8, 0.71)];
    const parts = (ops, what) => {
        assert.equal(count(ops, "attention"), 0, `${what}: ${ops.join(" ")}`);
        assert.equal(count(ops, "softmax"), 1, `${what}: ${ops.join(" ")}`);
    };
    // Another node reads the weights: they are made anyway.
    const shared = await imported(await attentionFile(2, 4, 0.5, { "scaled": "operands", "shared": true }), q, k, v, 8);
    close(shared.numbers, attended(q, k, v, 2, 4, 0.5, { "extra": 1 }), "shared weights");
    parts(shared.ops, "shared weights");
    // A mask of floats added to the scores, as a causal mask is exported.
    const mask = Array.from({ "length": STEPS * POSITIONS }, (_, index) => (index % POSITIONS <= Math.floor(index / POSITIONS) ? 0 : -1e9));
    const masked = await imported(await attentionFile(2, 4, 0.5, { "scaled": "mul", mask }), q, k, v, 8);
    close(masked.numbers, attended(q, k, v, 2, 4, 0.5, { mask }), "a mask added");
    parts(masked.ops, "a mask added");
    // One head of 48 numbers over few pairs: the op would be lowered to these nodes again.
    const [wideQ, wideK, wideV] = [values(BATCH * STEPS * 48, 0.37), values(BATCH * POSITIONS * 48, 0.53), values(BATCH * POSITIONS * 48, 0.71)];
    const wide = await imported(await attentionFile(1, 48, 0.1, { "scaled": "operands" }), wideQ, wideK, wideV, 48);
    close(wide.numbers, attended(wideQ, wideK, wideV, 1, 48, 0.1), "a wide head");
    parts(wide.ops, "a wide head");
});
