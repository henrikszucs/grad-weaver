// The ONNX import's ops of transformers, each on a file made by hand and compared with the same
// computation in plainer ONNX ops (MatMul, Transpose, ReduceSum, Softmax, Where): Einsum's products
// after transposes (batches, sums, "...", one operand), Trilu, Attention
// (causal, with a mask, a scale, three dimensions with its heads named), shapes computed at run
// time from the batch, and what is refused by name.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { attribute, onnxFile } from "../../helpers/onnx-files.js";

const values = (count, scale) => Float32Array.from({ "length": count }, (_, index) => Math.sin(index * scale + 1) / 2);

// The predictions of a file of one output "y" on inputs { name: [values, shape] }.
async function predicted(build, inputs, outputDims, opset = 18) {
    const files = await onnxFile({
        opset,
        "inputs": Object.entries(inputs).map(([name, [, shape]]) => ({ name, "dtype": "float32", "dims": ["batch", ...shape.slice(1)] })),
        "outputs": [{ "name": "y", "dtype": "float32", "dims": outputDims }],
        build
    });
    const model = await gw.model.import(files["model.onnx"]);
    const tensors = Object.values(inputs).map(([data, shape]) => new gw.data.Tensor(data, shape));
    const given = await model.predict(tensors.length === 1 ? tensors[0] : tensors);
    const result = Array.isArray(given) ? given[0] : given;
    const numbers = [...await result.data()];
    [...tensors, result].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return numbers;
}

const close = (actual, expected, what) => {
    assert.equal(actual.length, expected.length, what);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-5, `${what}: ${value} for ${expected[index]}`));
};

test("Einsum: products after transposes, sums, \"...\" and one operand, as MatMul, Transpose and ReduceSum", async () => {
    const [a, b] = [values(2 * 3 * 4 * 5, 0.3), values(2 * 3 * 6 * 5, 0.7)];
    const inputs = { "a": [a, [2, 3, 4, 5]], "b": [b, [2, 3, 6, 5]] };
    const plain = await predicted((graph) => graph.node("MatMul", ["a", graph.node("Transpose", ["b"], { "perm": attribute.ints([0, 1, 3, 2]) })], {}, { "named": "y" }), inputs, ["batch", 3, 4, 6]);
    for (const equation of ["bhqd,bhkd->bhqk", "...qd,...kd->...qk"]) {
        close(await predicted((graph) => graph.node("Einsum", ["a", "b"], { "equation": attribute.string(equation) }, { "named": "y" }), inputs, ["batch", 3, 4, 6]), plain, equation);
    }
    // Rows and columns in another order than the operands', and a sum over two letters.
    const swapped = await predicted((graph) => graph.node("Transpose", [graph.node("MatMul", ["a", graph.node("Transpose", ["b"], { "perm": attribute.ints([0, 1, 3, 2]) })])], { "perm": attribute.ints([0, 3, 1, 2]) }, { "named": "y" }), inputs, ["batch", 6, 3, 4]);
    close(await predicted((graph) => graph.node("Einsum", ["a", "b"], { "equation": attribute.string("bhqd,bhkd->bkhq") }, { "named": "y" }), inputs, ["batch", 6, 3, 4]), swapped, "bhqd,bhkd->bkhq");
    const summed = await predicted((graph) => graph.node("ReduceSum", ["a", graph.int64([1, 3])], { "keepdims": attribute.int(0) }, { "named": "y" }), { "a": inputs.a }, ["batch", 4]);
    close(await predicted((graph) => graph.node("Einsum", ["a"], { "equation": attribute.string("bhqd->bq") }, { "named": "y" }), { "a": inputs.a }, ["batch", 4]), summed, "bhqd->bq");
    const files = await onnxFile({
        "inputs": [{ "name": "a", "dtype": "float32", "dims": ["batch", 3, 3] }],
        "outputs": [{ "name": "y", "dtype": "float32", "dims": ["batch"] }],
        "build": (graph) => graph.node("Einsum", ["a"], { "equation": attribute.string("bii->b") }, { "named": "y" })
    });
    await assert.rejects(gw.model.import(files["model.onnx"]), /takes a diagonal \("bii->b"\)/);
});

test("Trilu and Attention: causal, with a mask and a scale, in four dimensions and in three, as their parts", async () => {
    const [q, k, v] = [values(2 * 2 * 4 * 8, 0.3), values(2 * 2 * 4 * 8, 0.5), values(2 * 2 * 4 * 8, 0.9)];
    const inputs = { "q": [q, [2, 2, 4, 8]], "k": [k, [2, 2, 4, 8]], "v": [v, [2, 2, 4, 8]] };
    const dims = ["batch", 2, 4, 8];
    // softmax(q k^T * scale, masked to the lower triangle) v, in plain ops.
    const parts = (scale) => (graph) => {
        const scores = graph.node("Mul", [graph.node("MatMul", ["q", graph.node("Transpose", ["k"], { "perm": attribute.ints([0, 1, 3, 2]) })]), graph.constant(new Float32Array([scale]), [], "float32")]);
        const lower = graph.node("Cast", [graph.node("Trilu", [graph.constant(new Float32Array(16).fill(1), [4, 4], "float32")], { "upper": attribute.int(0) })], { "to": attribute.int(9) });
        const masked = graph.node("Where", [lower, scores, graph.constant(new Float32Array([-Infinity]), [], "float32")]);
        graph.node("MatMul", [graph.node("Softmax", [masked], { "axis": attribute.int(-1) }), "v"], {}, { "named": "y" });
    };
    const expected = await predicted(parts(1 / Math.sqrt(8)), inputs, dims);
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v"], { "is_causal": attribute.int(1) }, { "named": "y" }), inputs, dims, 23), expected, "causal");
    const mask = (graph) => graph.node("Cast", [graph.node("Trilu", [graph.constant(new Float32Array(16).fill(1), [4, 4], "float32")], { "upper": attribute.int(0) })], { "to": attribute.int(9) });
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v", mask(graph)], {}, { "named": "y" }), inputs, dims, 23), expected, "a mask");
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v"], { "is_causal": attribute.int(1), "scale": attribute.float(0.25) }, { "named": "y" }), inputs, dims, 23), await predicted(parts(0.25), inputs, dims), "a scale");
    // Three dimensions, the heads named: [batch, steps, heads * size].
    const flat = (data) => {
        const result = new Float32Array(data.length);
        data.forEach((value, index) => {
            const [sample, head, step, at] = [Math.floor(index / 64), Math.floor(index / 32) % 2, Math.floor(index / 8) % 4, index % 8];
            result[sample * 64 + step * 16 + head * 8 + at] = value;
        });
        return result;
    };
    const three = Object.fromEntries(Object.entries(inputs).map(([name, [data]]) => [name, [flat(data), [2, 4, 16]]]));
    const heads = { "is_causal": attribute.int(1), "q_num_heads": attribute.int(2), "kv_num_heads": attribute.int(2) };
    close(await predicted((graph) => graph.node("Attention", ["q", "k", "v"], heads, { "named": "y" }), three, ["batch", 4, 16], 23), [...flat(Float32Array.from(expected))], "three dimensions");
});

test("shapes computed from the batch when the model runs: Shape, Gather, Concat, Expand, ConstantOfShape", async () => {
    const x = values(3 * 4, 0.4);
    // y = x + ones of x's shape, the shape computed from x: [batch, 4] made of Shape and Concat.
    const y = await predicted((graph) => {
        const batch = graph.node("Gather", [graph.node("Shape", ["x"]), graph.int64([0], true)], { "axis": attribute.int(0) });
        const shape = graph.node("Concat", [graph.node("Unsqueeze", [batch, graph.int64([0])]), graph.int64([4])], { "axis": attribute.int(0) });
        const ones = graph.node("ConstantOfShape", [shape], { "value": attribute.tensor({ "shape": [1], "dtype": "float32", "values": new Float32Array([1]) }) });
        const expanded = graph.node("Expand", [graph.constant(new Float32Array([0, 1, 2, 3]), [4], "float32"), shape]);
        graph.node("Add", [graph.node("Add", ["x", ones]), expanded], {}, { "named": "y" });
    }, { "x": [x, [3, 4]] }, ["batch", 4]);
    close(y, [...x].map((value, index) => value + 1 + index % 4), "x + 1 + [0, 1, 2, 3]");
});
