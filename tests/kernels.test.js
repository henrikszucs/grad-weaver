// Checks every reference kernel against values worked out by hand.

import assert from "node:assert/strict";
import { test } from "node:test";
import { BATCH } from "../src/core/graph/batch.js";
import { Random } from "../src/core/random.js";
import { assertClose, evaluate, newGraph } from "./helpers.js";

// Builds a graph with one float32 input per entry of `inputs`, applies `build`, and runs it.
async function compute(inputs, build) {
    const { graph, ops } = newGraph();
    const feeds = {};
    const symbols = inputs.map(([values, shape, dtype], index) => {
        feeds[`input${index}`] = [values, shape, dtype];
        return ops.input(`input${index}`, shape, dtype);
    });
    const [result] = await evaluate(graph, [build(ops, ...symbols)], { feeds });
    return result;
}

test("add, sub, mul, div on equal shapes", async () => {
    const a = [[1, 2, 3, 4], [2, 2]];
    const b = [[10, 20, 30, 40], [2, 2]];
    assert.deepEqual((await compute([a, b], (ops, x, y) => ops.add(x, y))).values, [11, 22, 33, 44]);
    assert.deepEqual((await compute([a, b], (ops, x, y) => ops.sub(x, y))).values, [-9, -18, -27, -36]);
    assert.deepEqual((await compute([a, b], (ops, x, y) => ops.mul(x, y))).values, [10, 40, 90, 160]);
    assertClose((await compute([a, b], (ops, x, y) => ops.div(x, y))).values, [0.1, 0.1, 0.1, 0.1]);
});

test("broadcasting: a row, a column and a scalar", async () => {
    const matrix = [[1, 2, 3, 4, 5, 6], [2, 3]];
    const row = [[10, 20, 30], [3]];
    const column = [[100, 200], [2, 1]];

    const withRow = await compute([matrix, row], (ops, x, y) => ops.add(x, y));
    assert.deepEqual(withRow.shape, [2, 3]);
    assert.deepEqual(withRow.values, [11, 22, 33, 14, 25, 36]);

    const withColumn = await compute([matrix, column], (ops, x, y) => ops.add(x, y));
    assert.deepEqual(withColumn.values, [101, 102, 103, 204, 205, 206]);

    const outer = await compute([column, row], (ops, x, y) => ops.mul(x, y));
    assert.deepEqual(outer.shape, [2, 3]);
    assert.deepEqual(outer.values, [1000, 2000, 3000, 2000, 4000, 6000]);

    const scaled = await compute([matrix], (ops, x) => ops.mul(x, 2));
    assert.deepEqual(scaled.values, [2, 4, 6, 8, 10, 12]);
});

test("integer arithmetic stays integer, and division is true division", async () => {
    const a = [[7, -7, 9], [3], "int32"];
    const b = [[2, 2, 3], [3], "int32"];
    const sum = await compute([a, b], (ops, x, y) => ops.add(x, y));
    assert.equal(sum.dtype, "int32");
    assert.deepEqual(sum.values, [9, -5, 12]);

    const quotient = await compute([a, b], (ops, x, y) => ops.div(x, y));
    assert.equal(quotient.dtype, "float32");
    assert.deepEqual(quotient.values, [3.5, -3.5, 3]);
});

test("every dtype computes in its own precision and range", async () => {
    // float64 keeps full double precision; float32 does not.
    const doubles = await compute([[[0.1], [1], "float64"], [[0.2], [1], "float64"]], (ops, x, y) => ops.add(x, y));
    assert.equal(doubles.dtype, "float64");
    assert.equal(doubles.values[0], 0.1 + 0.2);
    const singles = await compute([[[0.1], [1]], [[0.2], [1]]], (ops, x, y) => ops.add(x, y));
    assert.notEqual(singles.values[0], 0.1 + 0.2);

    // float16 has 11 significant bits: 2049 is not representable and rounds to 2048.
    const halves = await compute([[[2048], [1], "float16"]], (ops, x) => ops.add(x, 1));
    assert.equal(halves.dtype, "float16");
    assert.deepEqual(halves.values, [2048]);

    // Integers wrap at the edge of their range.
    assert.deepEqual((await compute([[[250], [1], "uint8"]], (ops, x) => ops.add(x, 10))).values, [4]);
    assert.deepEqual((await compute([[[127], [1], "int8"]], (ops, x) => ops.add(x, 1))).values, [-128]);
    assert.deepEqual((await compute([[[65535], [1], "uint16"]], (ops, x) => ops.add(x, 1))).values, [0]);
    assert.deepEqual((await compute([[[2 ** 32 - 1], [1], "uint32"]], (ops, x) => ops.sub(x, 1))).values, [2 ** 32 - 2]);
    assert.deepEqual((await compute([[[-3, 3], [2], "int16"]], (ops, x) => ops.abs(x))).values, [3, 3]);

    // Signed with unsigned widens instead of wrapping.
    const mixed = await compute([[[200], [1], "uint8"], [[-100], [1], "int8"]], (ops, x, y) => ops.add(x, y));
    assert.equal(mixed.dtype, "int16");
    assert.deepEqual(mixed.values, [100]);

    // Reductions and matmul work for every dtype.
    const sum = await compute([[[200, 100], [2], "uint8"]], (ops, x) => ops.reduceSum(x));
    assert.equal(sum.dtype, "uint8");
    assert.deepEqual(sum.values, [44]);
    const mean = await compute([[[200, 100], [2], "uint8"]], (ops, x) => ops.reduceMean(x));
    assert.equal(mean.dtype, "float32");
    assert.deepEqual(mean.values, [150]);
    const product = await compute([[[1, 2], [1, 2], "int8"], [[3, 4], [2, 1], "int8"]], (ops, x, y) => ops.matmul(x, y));
    assert.equal(product.dtype, "int8");
    assert.deepEqual(product.values, [11]);
});

test("neg, abs, relu, sqrt, exp, log", async () => {
    const x = [[-2, -0.5, 0, 0.5, 2], [5]];
    assert.deepEqual((await compute([x], (ops, v) => ops.neg(v))).values, [2, 0.5, -0, -0.5, -2]);
    assert.deepEqual((await compute([x], (ops, v) => ops.abs(v))).values, [2, 0.5, 0, 0.5, 2]);
    assert.deepEqual((await compute([x], (ops, v) => ops.relu(v))).values, [0, 0, 0, 0.5, 2]);

    const positive = [[1, 4, 9], [3]];
    assert.deepEqual((await compute([positive], (ops, v) => ops.sqrt(v))).values, [1, 2, 3]);
    assertClose((await compute([positive], (ops, v) => ops.exp(v))).values, [Math.E, Math.exp(4), Math.exp(9)]);
    assertClose((await compute([positive], (ops, v) => ops.log(v))).values, [0, Math.log(4), Math.log(9)]);
});

test("NaN and infinity follow IEEE rules", async () => {
    const x = [[-1, 0, NaN], [3]];
    assertClose((await compute([x], (ops, v) => ops.sqrt(v))).values, [NaN, 0, NaN]);
    assert.deepEqual((await compute([x], (ops, v) => ops.log(v))).values, [NaN, -Infinity, NaN]);
    assertClose((await compute([x], (ops, v) => ops.relu(v))).values, [0, 0, NaN]);
    assert.deepEqual((await compute([x], (ops, v) => ops.div(1, v))).values, [-1, Infinity, NaN]);
});

test("greater and select", async () => {
    const a = [[1, 5, 3], [3]];
    const b = [[4, 2, 3], [3]];
    const mask = await compute([a, b], (ops, x, y) => ops.greater(x, y));
    assert.equal(mask.dtype, "bool");
    assert.deepEqual(mask.values, [0, 1, 0]);

    const larger = await compute([a, b], (ops, x, y) => ops.select(ops.greater(x, y), x, y));
    assert.deepEqual(larger.values, [4, 5, 3]);

    // A leaky relu, as in examples/getting-started/02-custom-layers.mjs: the condition and scalars broadcast.
    const leaky = await compute([[[-10, 10], [2]]], (ops, x) => ops.select(ops.greater(x, 0), x, ops.mul(x, 0.5)));
    assert.deepEqual(leaky.values, [-5, 10]);

    const flags = await compute([a], (ops, x) => ops.select(ops.greater(x, 2), 1, 0));
    assert.deepEqual(flags.values, [0, 1, 1]);
});

test("cast", async () => {
    const x = [[-1.7, 0, 2.9], [3]];
    const ints = await compute([x], (ops, v) => ops.cast(v, "int32"));
    assert.equal(ints.dtype, "int32");
    assert.deepEqual(ints.values, [-1, 0, 2]);
    assert.deepEqual((await compute([x], (ops, v) => ops.cast(v, "bool"))).values, [1, 0, 1]);
    assert.deepEqual((await compute([[[0, 1], [2], "bool"]], (ops, v) => ops.cast(v, "float32"))).values, [0, 1]);
});

test("reshape keeps the order of elements", async () => {
    const x = [[1, 2, 3, 4, 5, 6], [2, 3]];
    const result = await compute([x], (ops, v) => ops.reshape(v, [3, 2]));
    assert.deepEqual(result.shape, [3, 2]);
    assert.deepEqual(result.values, [1, 2, 3, 4, 5, 6]);
});

test("transpose", async () => {
    const matrix = [[1, 2, 3, 4, 5, 6], [2, 3]];
    const flipped = await compute([matrix], (ops, v) => ops.transpose(v));
    assert.deepEqual(flipped.shape, [3, 2]);
    assert.deepEqual(flipped.values, [1, 4, 2, 5, 3, 6]);

    // [2, 3, 2] with axes [1, 0, 2]: result[i][j][k] = x[j][i][k].
    const cube = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [2, 3, 2]];
    const moved = await compute([cube], (ops, v) => ops.transpose(v, [1, 0, 2]));
    assert.deepEqual(moved.shape, [3, 2, 2]);
    assert.deepEqual(moved.values, [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]);

    const negative = await compute([cube], (ops, v) => ops.transpose(v, [-1, 0, 1]));
    assert.deepEqual(negative.shape, [2, 2, 3]);
    assert.deepEqual(negative.values, [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]);
});

test("broadcastTo", async () => {
    const row = [[1, 2, 3], [3]];
    const result = await compute([row], (ops, v) => ops.broadcastTo(v, [2, 3]));
    assert.deepEqual(result.shape, [2, 3]);
    assert.deepEqual(result.values, [1, 2, 3, 1, 2, 3]);

    const column = [[1, 2], [2, 1]];
    assert.deepEqual((await compute([column], (ops, v) => ops.broadcastTo(v, [2, 3]))).values, [1, 1, 1, 2, 2, 2]);
});

test("matmul", async () => {
    const a = [[1, 2, 3, 4, 5, 6], [2, 3]];
    const b = [[7, 8, 9, 10, 11, 12], [3, 2]];
    const result = await compute([a, b], (ops, x, y) => ops.matmul(x, y));
    assert.deepEqual(result.shape, [2, 2]);
    assert.deepEqual(result.values, [58, 64, 139, 154]);
});

test("reduceSum and reduceMean over chosen axes", async () => {
    const x = [[1, 2, 3, 4, 5, 6], [2, 3]];

    const all = await compute([x], (ops, v) => ops.reduceSum(v));
    assert.deepEqual(all.shape, []);
    assert.deepEqual(all.values, [21]);

    const columns = await compute([x], (ops, v) => ops.reduceSum(v, [0]));
    assert.deepEqual(columns.shape, [3]);
    assert.deepEqual(columns.values, [5, 7, 9]);

    const rows = await compute([x], (ops, v) => ops.reduceSum(v, [1], true));
    assert.deepEqual(rows.shape, [2, 1]);
    assert.deepEqual(rows.values, [6, 15]);

    assert.deepEqual((await compute([x], (ops, v) => ops.reduceSum(v, [-1]))).values, [6, 15]);
    assert.deepEqual((await compute([x], (ops, v) => ops.reduceMean(v, [0]))).values, [2.5, 3.5, 4.5]);
    assert.deepEqual((await compute([x], (ops, v) => ops.reduceMean(v))).values, [3.5]);

    // The middle axis of [2, 2, 2].
    const cube = [[1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2]];
    assert.deepEqual((await compute([cube], (ops, v) => ops.reduceSum(v, [1]))).values, [4, 6, 12, 14]);
    assert.deepEqual((await compute([cube], (ops, v) => ops.reduceSum(v, [0, 2]))).values, [14, 22]);
});

test("reductions of integers and booleans", async () => {
    const ints = [[1, 2, 4], [3], "int32"];
    const sum = await compute([ints], (ops, v) => ops.reduceSum(v));
    assert.equal(sum.dtype, "int32");
    assert.deepEqual(sum.values, [7]);

    const mean = await compute([ints], (ops, v) => ops.reduceMean(v));
    assert.equal(mean.dtype, "float32");
    assertClose(mean.values, [7 / 3]);

    const count = await compute([[[1, 0, 1, 1], [4], "bool"]], (ops, v) => ops.reduceSum(v));
    assert.equal(count.dtype, "int32");
    assert.deepEqual(count.values, [3]);
});

test("sums are accumulated in double precision", async () => {
    // In float32, adding 1 to 2^24 is lost each time; accumulated in float64 it is not.
    const values = [2 ** 24, ...new Array(8).fill(1)];
    const sum = await compute([[values, [9]]], (ops, v) => ops.reduceSum(v));
    assert.deepEqual(sum.values, [2 ** 24 + 8]);
});

test("dim gives the real batch size", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const [size, features] = await evaluate(graph, [ops.dim(x, 0), ops.dim(x, -1)], {
        "feeds": { "x": [[1, 2, 3, 4, 5, 6], [3, 2]] }
    });
    assert.deepEqual(size.values, [3]);
    assert.equal(size.dtype, "int32");
    assert.deepEqual(features.values, [2]);
});

test("empty tensors and scalars", async () => {
    const empty = await compute([[[], [0, 3]]], (ops, v) => ops.reduceSum(v, [0]));
    assert.deepEqual(empty.shape, [3]);
    assert.deepEqual(empty.values, [0, 0, 0]);

    const scalar = await compute([[[3], []]], (ops, v) => ops.transpose(ops.mul(v, v)));
    assert.deepEqual(scalar.shape, []);
    assert.deepEqual(scalar.values, [9]);
});

test("reduceMax: Math.max over chosen axes, with NaN, signed zeros, integers, bools and empty axes", async () => {
    const x = [[1, 5, 3, 4, 2, 6], [2, 3]];
    assert.deepEqual((await compute([x], (ops, v) => ops.reduceMax(v))).values, [6]);
    assert.deepEqual((await compute([x], (ops, v) => ops.reduceMax(v, [0]))).values, [4, 5, 6]);
    const rows = await compute([x], (ops, v) => ops.reduceMax(v, [1], true));
    assert.deepEqual(rows.shape, [2, 1]);
    assert.deepEqual(rows.values, [5, 6]);

    // NaN wins; of two zeros +0 is the larger; only zeros that are all -0 give -0.
    const special = await compute([[[1, NaN, 2, -0, 0, -1, -0, -0, -5], [3, 3]]], (ops, v) => ops.reduceMax(v, [1]));
    assert.ok(Number.isNaN(special.values[0]));
    assert.ok(Object.is(special.values[1], 0));
    assert.ok(Object.is(special.values[2], -0));

    const small = await compute([[[-5, -3, -100], [3], "int8"]], (ops, v) => ops.reduceMax(v));
    assert.equal(small.dtype, "int8");
    assert.deepEqual(small.values, [-3]);
    assert.deepEqual((await compute([[[4000000000, 1, 3000000000], [3], "uint32"]], (ops, v) => ops.reduceMax(v))).values, [4000000000]);
    const flags = await compute([[[0, 1, 0, 0], [2, 2], "bool"]], (ops, v) => ops.reduceMax(v, [1]));
    assert.equal(flags.dtype, "bool");
    assert.deepEqual(flags.values, [1, 0]);
    // A packed dtype: the largest of its values (2.7 is stored as 2.75).
    const narrow = await compute([[[0.3, 2.7, -1], [3], "fp8_e4m3"]], (ops, v) => ops.reduceMax(v));
    assert.equal(narrow.dtype, "fp8_e4m3");
    assert.deepEqual(narrow.values, [2.75]);

    // The largest of nothing is the smallest value.
    assert.deepEqual((await compute([[[], [0, 2]]], (ops, v) => ops.reduceMax(v, [0]))).values, [-Infinity, -Infinity]);
    assert.deepEqual((await compute([[[], [0], "int8"]], (ops, v) => ops.reduceMax(v))).values, [-128]);
    assert.deepEqual((await compute([[[], [0], "uint16"]], (ops, v) => ops.reduceMax(v))).values, [0]);
});

test("softmax, logSoftmax and sigmoid, also for extreme values", async () => {
    const x = [[1, 2, 3, 1000, 0, -1000], [2, 3]];
    const exps = [Math.exp(1), Math.exp(2), Math.exp(3)];
    const sum = exps[0] + exps[1] + exps[2];
    assertClose((await compute([x], (ops, v) => ops.softmax(v))).values, [exps[0] / sum, exps[1] / sum, exps[2] / sum, 1, 0, 0]);
    const logs = (await compute([x], (ops, v) => ops.logSoftmax(v))).values;
    assertClose(logs.slice(0, 3), [1 - Math.log(sum), 2 - Math.log(sum), 3 - Math.log(sum)]);
    assert.deepEqual(logs.slice(3), [0, -1000, -2000]);
    // Along the first axis: columns [1, 3] and [1, 1] after exp().
    assertClose((await compute([[[0, 0, Math.log(3), 0], [2, 2]]], (ops, v) => ops.softmax(v, 0))).values, [0.25, 0.5, 0.75, 0.5]);
    assertClose((await compute([[[-1000, -1, 0, 1, 1000], [5]]], (ops, v) => ops.sigmoid(v))).values, [0, 1 / (1 + Math.E), 0.5, 1 / (1 + Math.exp(-1)), 1]);
});

test("conv2d: valid and same padding, strides, channels, and 32-bit integers that wrap", async () => {
    const image = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 3, 3, 1]];
    const ones = [[1, 1, 1, 1], [2, 2, 1, 1]];
    const valid = await compute([image, ones], (ops, x, k) => ops.conv2d(x, k));
    assert.deepEqual(valid.shape, [1, 2, 2, 1]);
    assert.deepEqual(valid.values, [12, 16, 24, 28]);
    // The extra zero of an odd padding goes after the image, as in TensorFlow.
    const same = await compute([image, ones], (ops, x, k) => ops.conv2d(x, k, [1, 1], "same"));
    assert.deepEqual(same.values, [12, 16, 9, 24, 28, 15, 15, 17, 9]);
    assert.deepEqual((await compute([image, ones], (ops, x, k) => ops.conv2d(x, k, [2, 2], "same"))).values, [12, 9, 15, 9]);

    // Two channels in and out with a 1 x 1 kernel: each output channel weighs the input channels.
    const pixels = [[1, 10, 2, 20], [1, 1, 2, 2]];
    const mix = [[1, 2, 3, 4], [1, 1, 2, 2]];
    assert.deepEqual((await compute([pixels, mix], (ops, x, k) => ops.conv2d(x, k))).values, [31, 42, 62, 84]);

    // int32 wraps as matmul does: 3 * 2^30 is -2^30 in 32 bits.
    const wrapped = await compute([[[2 ** 30, 3], [1, 1, 1, 2], "int32"], [[3, 5], [1, 1, 2, 1], "int32"]], (ops, x, k) => ops.conv2d(x, k));
    assert.equal(wrapped.dtype, "int32");
    assert.deepEqual(wrapped.values, [-(2 ** 30) + 15]);
});

test("conv2dTranspose and conv2dKernelGradient are the adjoints of conv2d", async () => {
    // <conv2d(x, k), g> = <x, conv2dTranspose(g, k)> = <k, conv2dKernelGradient(x, g)>, which is
    // what makes the two conv2d's gradients.
    const random = new Random(6, "adjoint");
    const values = (count) => Array.from({ "length": count }, () => random.normal());
    const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
    for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding] of [
        [5, 5, 3, 3, 2, 3, [1, 1], "valid"], [5, 5, 3, 3, 2, 3, [1, 1], "same"], [6, 7, 3, 2, 1, 2, [2, 2], "same"],
        [7, 6, 3, 3, 2, 2, [2, 3], "valid"], [9, 9, 5, 5, 2, 2, [3, 3], "same"]
    ]) {
        const x = [values(2 * height * width * inChannels), [2, height, width, inChannels], "float64"];
        const kernel = [values(kernelHeight * kernelWidth * inChannels * outChannels), [kernelHeight, kernelWidth, inChannels, outChannels], "float64"];
        const y = await compute([x, kernel], (ops, image, k) => ops.conv2d(image, k, strides, padding));
        const g = [values(y.values.length), y.shape, "float64"];
        const back = await compute([g, kernel], (ops, gradient, k) => ops.conv2dTranspose(gradient, k, [height, width], strides, padding));
        const kernelGradient = await compute([x, g], (ops, image, gradient) => ops.conv2dKernelGradient(image, gradient, [kernelHeight, kernelWidth], strides, padding));
        const expected = dot(y.values, g[0]);
        assertClose([dot(x[0], back.values), dot(kernel[0], kernelGradient.values)], [expected, expected], 1e-12);
    }
});
