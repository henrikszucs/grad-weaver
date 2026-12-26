// Checks every reference kernel against values worked out by hand.

import assert from "node:assert/strict";
import { test } from "node:test";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { dtypes } from "../../../src/index.js";
import { quantizeValues } from "../../../src/model/quantize.js";
import { erf } from "../../../src/ops/reference/functions.js";
import { assertClose, assertSameValues, evaluate, newGraph } from "../../helpers/helpers.js";
import { numbers, referenceRecurrent } from "../../helpers/recurrent-reference.js";

// Builds a graph with one float32 input per entry of `inputs`, applies `build`, and runs it.
// `opArithmetic`: built as an op's own arithmetic is (Graph's opArithmetic: a plain number next to
// bfloat16 is float32 there).
async function compute(inputs, build, { opArithmetic = false } = {}) {
    const { graph, ops } = newGraph();
    graph.opArithmetic = opArithmetic;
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

test("tanh: from -1 to 1, odd, with signed zeros, NaN and infinities, and integers as floats", async () => {
    const x = [-Infinity, -20, -1, -0.5, -0, 0, 1e-8, 0.5, 1, 20, Infinity, NaN];
    const doubles = await compute([[x, [x.length], "float64"]], (ops, v) => ops.tanh(v));
    assert.equal(doubles.dtype, "float64");
    assert.deepEqual(doubles.values, x.map(Math.tanh));
    assert.ok(Object.is(doubles.values[4], -0) && Object.is(doubles.values[5], 0));
    // float32 rounds tanh's double result, as every float32 kernel does.
    assert.deepEqual((await compute([[x, [x.length]]], (ops, v) => ops.tanh(v))).values, x.map((value) => Math.fround(Math.tanh(Math.fround(value)))));
    assert.deepEqual((await compute([[[0.5, -2], [2], "float16"]], (ops, v) => ops.tanh(v))).values, [Math.f16round(Math.tanh(0.5)), Math.f16round(Math.tanh(-2))]);
    const ints = await compute([[[-3, 0, 2], [3], "int8"]], (ops, v) => ops.tanh(v));
    assert.equal(ints.dtype, "float32");
    assert.deepEqual(ints.values, [-3, 0, 2].map((value) => Math.fround(Math.tanh(value))));
    // A packed float: rounded to its values (tanh(1) = 0.76 is 0.75 in fp8_e4m3).
    const narrow = await compute([[[1, -1, 10], [3], "fp8_e4m3"]], (ops, v) => ops.tanh(v));
    assert.equal(narrow.dtype, "fp8_e4m3");
    assert.deepEqual(narrow.values, [0.75, -0.75, 1]);
});

test("maximum and minimum: Math.max and Math.min, with NaN, signed zeros, broadcasting and every dtype", async () => {
    const a = [[1, -2, NaN, 3, 0, -0, -0, Infinity, -Infinity], [9]];
    const b = [[2, -3, 4, NaN, -0, 0, -0, 5, 5], [9]];
    const larger = await compute([a, b], (ops, x, y) => ops.maximum(x, y));
    const smaller = await compute([a, b], (ops, x, y) => ops.minimum(x, y));
    assert.deepEqual(larger.values, a[0].map((value, index) => Math.max(value, b[0][index])));
    assert.deepEqual(smaller.values, a[0].map((value, index) => Math.min(value, b[0][index])));
    // NaN wins; of +0 and -0, +0 is the larger and -0 the smaller, in either order.
    assert.ok(Number.isNaN(larger.values[2]) && Number.isNaN(larger.values[3]) && Number.isNaN(smaller.values[3]));
    assert.deepEqual([4, 5, 6].map((index) => Object.is(larger.values[index], -0)), [false, false, true]);
    assert.deepEqual([4, 5, 6].map((index) => Object.is(smaller.values[index], -0)), [true, true, true]);

    // A row, a column and a scalar broadcast.
    const matrix = [[1, 5, 3, 4, 2, 6], [2, 3]];
    assert.deepEqual((await compute([matrix, [[2, 4, 6], [3]]], (ops, x, y) => ops.maximum(x, y))).values, [2, 5, 6, 4, 4, 6]);
    assert.deepEqual((await compute([matrix, [[3, 4], [2, 1]]], (ops, x, y) => ops.minimum(x, y))).values, [1, 3, 3, 4, 2, 4]);
    assert.deepEqual((await compute([matrix], (ops, x) => ops.minimum(ops.maximum(x, 2), 5))).values, [2, 5, 3, 4, 2, 5]);

    // Integers exactly, also mixed: int8 with uint8 is int16, and 32-bit integers keep every bit.
    const mixed = await compute([[[-100, 100], [2], "int8"], [[200, 50], [2], "uint8"]], (ops, x, y) => ops.maximum(x, y));
    assert.equal(mixed.dtype, "int16");
    assert.deepEqual(mixed.values, [200, 100]);
    assert.deepEqual((await compute([[[2 ** 31 - 1, -(2 ** 31)], [2], "int32"], [[2 ** 31 - 2, 7], [2], "int32"]], (ops, x, y) => ops.minimum(x, y))).values, [2 ** 31 - 2, -(2 ** 31)]);
    assert.deepEqual((await compute([[[4000000000, 1], [2], "uint32"], [[3, 4000000001], [2], "uint32"]], (ops, x, y) => ops.maximum(x, y))).values, [4000000000, 4000000001]);
    // Two bools stay bool: the larger is "or", the smaller "and".
    const p = [[0, 0, 1, 1], [4], "bool"];
    const q = [[0, 1, 0, 1], [4], "bool"];
    assert.deepEqual(await compute([p, q], (ops, x, y) => ops.maximum(x, y)), { "shape": [4], "dtype": "bool", "values": [0, 1, 1, 1] });
    assert.deepEqual(await compute([p, q], (ops, x, y) => ops.minimum(x, y)), { "shape": [4], "dtype": "bool", "values": [0, 0, 0, 1] });
    // Narrow dtypes give one of their own values; floats of two widths give the wider one.
    const narrow =await compute([[[0.3, -2.7], [2], "fp8_e4m3"], [[0.25, 1], [2], "fp8_e4m3"]], (ops, x, y) => ops.maximum(x, y));
    assert.deepEqual(narrow, { "shape": [2], "dtype": "fp8_e4m3", "values": [0.3125, 1] });
    assert.deepEqual((await compute([[[7, -9], [2], "int4"], [[5, -20], [2], "int4"]], (ops, x, y) => ops.minimum(x, y))).values, [5, -8]);
    assert.deepEqual((await compute([[[0.1], [1], "float64"], [[0.1], [1]]], (ops, x, y) => ops.maximum(x, y))).values, [Math.fround(0.1)]);
    assert.deepEqual((await compute([[[2049, 1], [2], "float32"], [[1, 2], [2], "float16"]], (ops, x, y) => ops.maximum(x, y))).values, [2049, 2]);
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

// The values of a unary op on float64 inputs, and on float32 ones (rounded once, as stored).
async function unaryOf(name, x) {
    const doubles = await compute([[x, [x.length], "float64"]], (ops, v) => ops[name](v));
    const singles = await compute([[x, [x.length]]], (ops, v) => ops[name](v));
    return { "doubles": doubles.values, "singles": singles.values };
}

test("pow: Math.pow, for negative bases, zeros, NaN and infinities too; integers give float32", async () => {
    const x = [2, -2, -2, -8, 0, -0, -0, 0, NaN, 1, 4, Infinity, -Infinity, 1.1];
    const y = [10, 3, 0.5, 1 / 3, -1, -3, 3, 0, 0, NaN, -0.5, -1, 3, 3];
    const doubles = await compute([[x, [x.length], "float64"], [y, [y.length], "float64"]], (ops, a, b) => ops.pow(a, b));
    assert.deepEqual(doubles.values, x.map((value, i) => Math.pow(value, y[i])));
    // A negative base to an odd power, -0 to a negative odd one, NaN to the power 0, and NaN for a
    // negative base to a fraction and for 1 to the power NaN (where C's pow gives 1).
    assert.deepEqual([doubles.values[1], doubles.values[5], doubles.values[8]], [-8, -Infinity, 1]);
    assert.ok([2, 3, 9].every((i) => Number.isNaN(doubles.values[i])));
    const ints = await compute([[[2, 3, -2], [3], "int32"], [[-1, 2, 3], [3], "int8"]], (ops, a, b) => ops.pow(a, b));
    assert.equal(ints.dtype, "float32");
    assert.deepEqual(ints.values, [0.5, 9, -8]);
    assert.deepEqual((await compute([[[1.1], [1]]], (ops, a) => ops.pow(a, 3))).values, [Math.fround(Math.pow(Math.fround(1.1), 3))]);
});

test("sin and cos: Math.sin and Math.cos, with signed zeros, NaN and infinities", async () => {
    const x = [-Math.PI, -1, -0, 0, 0.5, Math.PI / 2, 100, 1e6, NaN, Infinity];
    for (const [name, exact] of [["sin", Math.sin], ["cos", Math.cos]]) {
        const { doubles, singles } = await unaryOf(name, x);
        assert.deepEqual(doubles, x.map(exact), name);
        assert.deepEqual(singles, x.map((value) => Math.fround(exact(Math.fround(value)))), name);
    }
    assert.ok(Object.is((await unaryOf("sin", [-0])).doubles[0], -0));
    assert.deepEqual((await compute([[[-1, 0, 3], [3], "int8"]], (ops, v) => ops.cos(v))).values, [-1, 0, 3].map((value) => Math.fround(Math.cos(value))));
});

test("floor, ceil, round and trunc: halfway cases to the even integer, -0 kept; integers stay", async () => {
    const x = [-2.5, -1.5, -0.5, -0.3, -0, 0, 0.3, 0.5, 1.5, 2.5, 2.7, -2.7, 2 ** 52 - 0.5, NaN, Infinity];
    const rounded = [-2, -2, -0, -0, -0, 0, 0, 0, 2, 2, 3, -3, 2 ** 52, NaN, Infinity];
    for (const [name, expected] of [["floor", x.map(Math.floor)], ["ceil", x.map(Math.ceil)], ["round", rounded], ["trunc", x.map(Math.trunc)]]) {
        assert.deepEqual((await unaryOf(name, x)).doubles, expected, name);
        assert.deepEqual(await compute([[[-3, 0, 5], [3], "int8"]], (ops, v) => ops[name](v)), { "shape": [3], "dtype": "int8", "values": [-3, 0, 5] }, name);
        assert.deepEqual(await compute([[[1, 0], [2], "bool"]], (ops, v) => ops[name](v)), { "shape": [2], "dtype": "int32", "values": [1, 0] }, name);
    }
    assert.deepEqual((await compute([[[0.5, 1.5, 2.5, -3.5], [4], "float16"]], (ops, v) => ops.round(v))).values, [0, 2, 2, -4]);
});

test("sign: Math.sign, with -0 and NaN as they are; of integers and bools", async () => {
    assert.deepEqual((await unaryOf("sign", [-3, -0, 0, 2.5, NaN, -Infinity])).doubles, [-1, -0, 0, 1, NaN, -1]);
    assert.deepEqual((await compute([[[-5, 0, 5], [3], "int8"]], (ops, v) => ops.sign(v))).values, [-1, 0, 1]);
    assert.deepEqual((await compute([[[0, 7], [2], "uint8"]], (ops, v) => ops.sign(v))).values, [0, 1]);
});

test("mod: the floored remainder, with the sign of the divisor; by 0, NaN in a float and 0 in an integer", async () => {
    const a = [5, -5, 5, -5, 5.5, -0, 4, -4, 1, Infinity, 3];
    const b = [3, 3, -3, -3, 2, 3, 2, 2, 0, 2, Infinity];
    const floats = await compute([[a, [a.length], "float64"], [b, [b.length], "float64"]], (ops, x, y) => ops.mod(x, y));
    assert.deepEqual(floats.values, [2, 1, -1, -2, 1.5, -0, 0, -0, NaN, NaN, 3]);
    const ints = await compute([[[7, -7, 7, -7, 5, -(2 ** 31), 0], [7], "int32"], [[3, 3, -3, -3, 0, -1, 5], [7], "int32"]], (ops, x, y) => ops.mod(x, y));
    assert.deepEqual(ints, { "shape": [7], "dtype": "int32", "values": [1, 2, -2, -1, 0, 0, 0] });
    assert.deepEqual((await compute([[[250, 7], [2], "uint8"]], (ops, x) => ops.mod(x, ops.constant([7, 0], [2], "uint8")))).values, [5, 0]);
    // A plain number takes the dtype of x; float32 rounds the double result once.
    assert.deepEqual((await compute([[[-5.3, 5.3], [2]]], (ops, x) => ops.mod(x, 2))).values, [-5.3, 5.3].map((value) => Math.fround(((Math.fround(value) % 2) + 2) % 2)));
});

test("erf: fdlibm's, within a unit in the last place of the true value; odd, with signed zeros, NaN and infinities", async () => {
    // erf to the nearest double (mpmath, with 200 bits).
    const exact = [[1e-10, 1.1283791670955126e-10], [0.25, 0.27632639016823696], [0.5, 0.5204998778130465], [0.84375, 0.7672256612323416], [1, 0.8427007929497149],
        [1.25, 0.9229001282564583], [2, 0.9953222650189527], [3, 0.9999779095030014], [4, 0.9999999845827421], [5.9, 0.9999999999999999]];
    const x = exact.flatMap(([value]) => [value, -value]);
    const { doubles, singles } = await unaryOf("erf", x);
    exact.forEach(([value, expected], k) => {
        for (const [sign, got] of [[1, doubles[2 * k]], [-1, doubles[2 * k + 1]]]) {
            assert.ok(Math.abs(got - sign * expected) <= 2 ** -52 * expected, `erf(${sign * value}) = ${got}, not ${sign * expected}`);
        }
    });
    assert.deepEqual(singles, doubles.map((value, k) => Math.fround(erf(Math.fround(x[k])))));
    assert.deepEqual((await unaryOf("erf", [-0, 0, 6, -100, NaN, Infinity, -Infinity])).doubles, [-0, 0, 1, -1, NaN, 1, -1]);
});

test("log1p and expm1: Math.log1p and Math.expm1, accurate near 0", async () => {
    const x = [-1, -0.5, -0, 0, 1e-10, 1, 1e300, NaN, Infinity, -2];
    assert.deepEqual((await unaryOf("log1p", x)).doubles, x.map(Math.log1p));
    assert.deepEqual((await unaryOf("expm1", [-Infinity, -1, -0, 0, 1e-10, 1, 710, NaN])).doubles, [-Infinity, -1, -0, 0, 1e-10, 1, 710, NaN].map(Math.expm1));
    // Where log(1 + x) loses every digit.
    assert.equal((await unaryOf("log1p", [1e-17])).doubles[0], 1e-17);
    assert.equal((await unaryOf("expm1", [1e-17])).singles[0], Math.fround(1e-17));
});

test("equal, and less, lessEqual, greaterEqual and notEqual made of it and greater: as numbers, false for NaN", async () => {
    const a = [[1, 0, -0, NaN, 2, 3, NaN], [7]];
    const b = [[1, -0, 0, NaN, 3, 2, 1], [7]];
    for (const [name, expected] of [["equal", [1, 1, 1, 0, 0, 0, 0]], ["notEqual", [0, 0, 0, 1, 1, 1, 1]], ["less", [0, 0, 0, 0, 1, 0, 0]],
        ["lessEqual", [1, 1, 1, 0, 1, 0, 0]], ["greaterEqual", [1, 1, 1, 0, 0, 1, 0]]]) {
        assert.deepEqual(await compute([a, b], (ops, x, y) => ops[name](x, y)), { "shape": [7], "dtype": "bool", "values": expected }, name);
    }
    // Of different dtypes, as numbers: -1 is not 4294967295, and an int8 -1 is a float -1.
    assert.deepEqual((await compute([[[-1, 7], [2], "int32"], [[4294967295, 7], [2], "uint32"]], (ops, x, y) => ops.equal(x, y))).values, [0, 1]);
    assert.deepEqual((await compute([[[-1, 2], [2], "int8"], [[-1, 2.5], [2]]], (ops, x, y) => ops.equal(x, y))).values, [1, 0]);
    assert.deepEqual((await compute([[[3, 0, 5], [3], "uint8"]], (ops, x) => ops.lessEqual(x, 3))).values, [1, 1, 0]);
});

test("logicalAnd, logicalOr, logicalNot and logicalXor of bools, broadcast", async () => {
    const a = [[0, 0, 1, 1], [4], "bool"];
    const b = [[0, 1, 0, 1], [4], "bool"];
    for (const [name, expected] of [["logicalAnd", [0, 0, 0, 1]], ["logicalOr", [0, 1, 1, 1]], ["logicalXor", [0, 1, 1, 0]]]) {
        assert.deepEqual(await compute([a, b], (ops, x, y) => ops[name](x, y)), { "shape": [4], "dtype": "bool", "values": expected }, name);
    }
    assert.deepEqual((await compute([a], (ops, x) => ops.logicalNot(x))).values, [1, 1, 0, 0]);
    const column = [[1, 0], [2, 1], "bool"];
    assert.deepEqual(await compute([column, a], (ops, x, y) => ops.logicalAnd(x, y)), { "shape": [2, 4], "dtype": "bool", "values": [0, 0, 1, 1, 0, 0, 0, 0] });
});

test("isNaN and isFinite: an integer is never NaN, and always finite", async () => {
    const x = [NaN, Infinity, -Infinity, 0, -1e308];
    assert.deepEqual(await compute([[x, [5], "float64"]], (ops, v) => ops.isNaN(v)), { "shape": [5], "dtype": "bool", "values": [1, 0, 0, 0, 0] });
    assert.deepEqual((await compute([[x, [5], "float64"]], (ops, v) => ops.isFinite(v))).values, [0, 0, 0, 1, 1]);
    // float32 holds no -1e308: it is -Infinity there.
    assert.deepEqual((await compute([[x, [5]]], (ops, v) => ops.isFinite(v))).values, [0, 0, 0, 1, 0]);
    assert.deepEqual((await compute([[[-128, 0], [2], "int8"]], (ops, v) => ops.isNaN(v))).values, [0, 0]);
    assert.deepEqual((await compute([[[-128, 0], [2], "int8"]], (ops, v) => ops.isFinite(v))).values, [1, 1]);
});

test("square, reciprocal, rsqrt, clip and the activations' ops calculate their decompositions", async () => {
    // An int32 square wraps, as mul does.
    assert.deepEqual((await compute([[[46341, -3], [2], "int32"]], (ops, v) => ops.square(v))).values, [Math.imul(46341, 46341), 9]);
    assert.deepEqual(await compute([[[2, 0, -4], [3], "int32"]], (ops, v) => ops.reciprocal(v)), { "shape": [3], "dtype": "float32", "values": [0.5, Infinity, -0.25] });
    assert.deepEqual((await unaryOf("rsqrt", [4, 0, -1, 0.25])).doubles, [0.5, Infinity, NaN, 2]);
    // NaN stays NaN; where min is above max, every value is max.
    const x = [[-5, 0.5, 5, NaN, -0], [5], "float64"];
    assert.deepEqual((await compute([x], (ops, v) => ops.clip(v, -1, 1))).values, [-1, 0.5, 1, NaN, -0]);
    assert.deepEqual((await compute([x], (ops, v) => ops.clip(v, 2, 1))).values, [1, 1, 1, NaN, 1]);
    const softplus = (value) => Math.max(value, 0) + Math.log1p(Math.exp(-Math.abs(value)));
    const points = [-1000, -1, 0, 1, 1000];
    const of = async (name) => (await unaryOf(name, points)).doubles;
    assert.deepEqual(await of("softplus"), points.map(softplus));
    assert.deepEqual(await of("logSigmoid"), points.map((value) => -softplus(-value)));
    assert.deepEqual(await of("softsign"), points.map((value) => value / (Math.abs(value) + 1)));
    assert.deepEqual(await of("mish"), points.map((value) => value * Math.tanh(softplus(value))));
    assert.deepEqual(await of("hardSigmoid"), points.map((value) => Math.min(Math.max(value + 3, 0), 6) / 6));
    assert.deepEqual((await compute([[points, [5], "float64"]], (ops, v) => ops.elu(v, 0.5))).values, points.map((value) => (value > 0 ? value : Math.expm1(value) * 0.5)));
    // gelu, geluExact and silu give what their activations, written in these ops before, gave.
    const written = {
        "gelu": (ops, v) => ops.mul(ops.mul(v, 0.5), ops.add(ops.tanh(ops.mul(ops.add(v, ops.mul(ops.mul(ops.mul(v, v), v), 0.044715)), Math.sqrt(2 / Math.PI))), 1)),
        "geluExact": (ops, v) => ops.mul(ops.mul(v, 0.5), ops.add(ops.erf(ops.mul(v, Math.SQRT1_2)), 1)),
        "silu": (ops, v) => ops.mul(v, ops.sigmoid(v))
    };
    for (const [name, calculate] of Object.entries(written)) {
        for (const dtype of ["float64", "float32", "bfloat16"]) {
            const given = [[-1000, -3, -1, -0, 0.5, 2, 1000, NaN], [8], dtype];
            const asOp = await compute([given], (ops, v) => ops[name](v));
            // As the activations were written, when a number next to bfloat16 was float32 everywhere.
            const asWritten = await compute([given], (ops, v) => (dtype === "bfloat16" ? ops.cast(calculate(ops, v), dtype) : calculate(ops, v)), { "opArithmetic": true });
            assert.deepEqual(asOp, asWritten, `${name} of ${dtype}`);
        }
    }
    // A packed float: calculated in float32, rounded to its values once (elu(-1) = -0.63 is -0.625).
    assert.deepEqual((await compute([[[-1, 2], [2], "fp8_e4m3"]], (ops, v) => ops.elu(v))).values, [-0.625, 2]);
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

test("matmul of a matrix applied to the last axis, and of batches of matrices", async () => {
    const a = [[1, 2, 3, 4, 5, 6, -1, 0, 1, 2, -2, 0], [2, 2, 3]];
    // Each of the four rows of a times one matrix.
    const applied = await compute([a, [[7, 8, 9, 10, 11, 12], [3, 2]]], (ops, x, y) => ops.matmul(x, y));
    assert.deepEqual(applied.shape, [2, 2, 2]);
    assert.deepEqual(applied.values, [58, 64, 139, 154, 4, 4, -4, -4]);
    // Each matrix of a times its own.
    const batched = await compute([a, [[7, 8, 9, 10, 11, 12, 1, 0, 0, 1, 1, 1], [2, 3, 2]]], (ops, x, y) => ops.matmul(x, y));
    assert.deepEqual(batched.shape, [2, 2, 2]);
    assert.deepEqual(batched.values, [58, 64, 139, 154, 0, 1, 2, -2]);
    // int32 products wrap in every product of the batch: 3 * 2^30 is -2^30 in 32 bits.
    const wrapped = await compute([[[3, 2 ** 30], [2, 1, 1], "int32"], [[2 ** 30, 3], [2, 1, 1], "int32"]], (ops, x, y) => ops.matmul(x, y));
    assert.deepEqual(wrapped.values, [-(2 ** 30), -(2 ** 30)]);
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

// Direct loops over a row: the first index of the largest element (NaN the largest) and of the
// smallest, and the smallest as Math.min finds it.
function firstIndex(row, better) {
    let index = 0;
    for (let j = 1; j < row.length && !Number.isNaN(row[index]); j++) {
        if (Number.isNaN(row[j]) || better(row[j], row[index])) {
            index = j;
        }
    }
    return index;
}
const rowsOf = (values, length) => Array.from({ "length": values.length / length }, (_, r) => values.slice(r * length, (r + 1) * length));

test("argMax and argMin: the first index of the largest and of the smallest, NaN first, -0 and +0 tied", async () => {
    const x = [[3, 1, NaN, 5, NaN, -0, 0, -0, 0, -Infinity, Infinity, -Infinity, -0, 0, 2, 2, -1, -1], [3, 6]];
    assert.deepEqual((await compute([x], (ops, v) => ops.argMax(v))).values, [2, 4, 2]);
    assert.deepEqual((await compute([x], (ops, v) => ops.argMin(v))).values, [2, 3, 4]);
    const columns = await compute([x], (ops, v) => ops.argMin(v, 0, true));
    assert.equal(columns.dtype, "int32");
    assert.deepEqual(columns.shape, [1, 6]);
    assert.deepEqual(columns.values, [1, 1, 0, 1, 0, 1]);
    // An axis of size 0 gives 0.
    assert.deepEqual((await compute([[[], [2, 0]]], (ops, v) => ops.argMax(v, 1))).values, [0, 0]);
    assert.deepEqual((await compute([[[], [0, 2]]], (ops, v) => ops.argMin(v, 1))).values, []);
});

test("argMax, argMin and reduceMin of every dtype: the direct loops' results, the extremes of integers included", async () => {
    const random = new Random(5, "arg");
    for (const dtype of ["float32", "float16", "bfloat16", "fp8_e4m3", "int32", "uint32", "int16", "uint8", "int8", "int4", "uint4", "bool"]) {
        const { kind, signed } = getDType(dtype);
        const extremes = kind === "int" ? (signed ? [-(2 ** 31), 2 ** 31 - 1] : [0, 2 ** 32 - 1]) : [-0, 0];
        const values = [...extremes, ...Array.from({ "length": 18 }, () => (kind === "bool" ? random.below(2) : Math.round(random.normal() * 6)))];
        if (kind === "float") {
            values[7] = NaN;
            values[11] = -Infinity;
        }
        const { graph, ops } = newGraph();
        const v = ops.input("v", [4, 5], dtype);
        const [stored, largest, smallest, least, leastColumns] = await evaluate(graph, [ops.cast(v, "float64"), ops.argMax(v), ops.argMin(v), ops.reduceMin(v, [1]), ops.reduceMin(v, [0])], { "feeds": { "v": [values, [4, 5], dtype] } });
        const rows = rowsOf(stored.values, 5);
        assert.deepEqual(largest.values, rows.map((row) => firstIndex(row, (a, b) => a > b)), dtype);
        assert.deepEqual(smallest.values, rows.map((row) => firstIndex(row, (a, b) => a < b)), dtype);
        assert.equal(least.dtype, dtype);
        assertSameValues(least.values, rows.map((row) => Math.min(...row)), dtype);
        assertSameValues(leastColumns.values, [0, 1, 2, 3, 4].map((c) => Math.min(...rows.map((row) => row[c]))), dtype);
    }
});

test("reduceMin: Math.min, -0 below +0, NaN first; of nothing, the largest value", async () => {
    const special = await compute([[[1, NaN, 2, -0, 0, 1, 0, 0, 5, -0, -0, 3], [4, 3]]], (ops, v) => ops.reduceMin(v, [1]));
    assertSameValues(special.values, [NaN, -0, 0, -0], "special values");
    assert.deepEqual((await compute([[[], [0, 2]]], (ops, v) => ops.reduceMin(v, [0]))).values, [Infinity, Infinity]);
    assert.deepEqual((await compute([[[], [0], "int8"]], (ops, v) => ops.reduceMin(v))).values, [127]);
    assert.deepEqual((await compute([[[], [0], "uint32"]], (ops, v) => ops.reduceMin(v))).values, [4294967295]);
    assert.deepEqual((await compute([[[], [0], "bool"]], (ops, v) => ops.reduceMin(v))).values, [1]);
    // A codebook need not hold its levels negated: its smallest level all the same.
    const levels = new dtypes.Codebook({ "levels": [-1, 0.5, 2] });
    assertSameValues((await compute([[[2, 0.5, 2, -1, 0.5, 0.5], [2, 3], levels.name]], (ops, v) => ops.reduceMin(v, [1]))).values, [0.5, -1], "codebook");
    assert.deepEqual((await compute([[[], [0], levels.name]], (ops, v) => ops.reduceMin(v))).values, [2]);
});

test("logSumExp: log(sum(exp(x))) without overflow, with infinities, NaN and nothing", async () => {
    const x = [[1, 2, 3, 1000, 1000, 999, -Infinity, -Infinity, -Infinity, Infinity, 1, 0, -Infinity, 0, Math.log(3), 1, NaN, 2], [6, 3]];
    const result = await compute([x], (ops, v) => ops.logSumExp(v, [1]));
    assertClose([0, 1, 4].map((row) => result.values[row]), [Math.log(Math.exp(1) + Math.exp(2) + Math.exp(3)), 1000 + Math.log(2 + Math.exp(-1)), Math.log(1 + 3)], 1e-6);
    assertSameValues(result.values.slice(2, 4), [-Infinity, Infinity], "infinities");
    assert.ok(Number.isNaN(result.values[5]));
    const kept = await compute([x], (ops, v) => ops.logSumExp(v, [0, 1], true));
    assert.deepEqual(kept.shape, [1, 1]);
    assert.ok(Number.isNaN(kept.values[0]));
    assert.deepEqual((await compute([[[], [2, 0]]], (ops, v) => ops.logSumExp(v, [1]))).values, [-Infinity, -Infinity]);
    // Integers as float32.
    const ints = await compute([[[0, 0, 0, 0], [4], "int16"]], (ops, v) => ops.logSumExp(v));
    assert.equal(ints.dtype, "float32");
    assertClose(ints.values, [Math.log(4)], 1e-6);
});

test("reduceAny and reduceAll: of bools and of numbers, NaN true; of nothing, false and true", async () => {
    const flags = [[1, 0, 0, 0, 1, 1], [3, 2], "bool"];
    assert.deepEqual((await compute([flags], (ops, v) => ops.reduceAny(v, [1]))).values, [1, 0, 1]);
    assert.deepEqual((await compute([flags], (ops, v) => ops.reduceAll(v, [1]))).values, [0, 0, 1]);
    assert.deepEqual((await compute([flags], (ops, v) => ops.reduceAll(v, [0], true))).values, [0, 0]);
    const numbers = [[0, NaN, -0, 0, 2, -3, 0.5, 0], [4, 2]];
    assert.deepEqual((await compute([numbers], (ops, v) => ops.reduceAny(v, [1]))).values, [1, 0, 1, 1]);
    assert.deepEqual((await compute([numbers], (ops, v) => ops.reduceAll(v, [1]))).values, [0, 0, 1, 0]);
    assert.deepEqual((await compute([[[3, -1, 7], [3], "int8"]], (ops, v) => ops.reduceAll(v))).values, [1]);
    assert.deepEqual((await compute([[[], [2, 0]]], (ops, v) => ops.reduceAny(v, [1]))).values, [0, 0]);
    assert.deepEqual((await compute([[[], [2, 0]]], (ops, v) => ops.reduceAll(v, [1]))).values, [1, 1]);
});

test("cumulativeSum: running sums along an axis, exclusive and reversed, in doubles rounded once, ints wrapping", async () => {
    const x = [[1, 2, 3, 4, 5, 6], [2, 3]];
    assert.deepEqual((await compute([x], (ops, v) => ops.cumulativeSum(v, 1))).values, [1, 3, 6, 4, 9, 15]);
    assert.deepEqual((await compute([x], (ops, v) => ops.cumulativeSum(v, 1, true))).values, [0, 1, 3, 0, 4, 9]);
    assert.deepEqual((await compute([x], (ops, v) => ops.cumulativeSum(v, -1, false, true))).values, [6, 5, 3, 15, 11, 6]);
    assert.deepEqual((await compute([x], (ops, v) => ops.cumulativeSum(v, 1, true, true))).values, [5, 3, 0, 11, 6, 0]);
    assert.deepEqual((await compute([x], (ops, v) => ops.cumulativeSum(v, 0))).values, [1, 2, 3, 5, 7, 9]);
    assert.deepEqual((await compute([x], (ops, v) => ops.cumulativeSum(v, 0, true, true))).values, [4, 5, 6, 0, 0, 0]);
    // In doubles: 2^24 + 1 + 1 in float32 steps would stay 2^24.
    assert.deepEqual((await compute([[[2 ** 24, 1, 1], [3]]], (ops, v) => ops.cumulativeSum(v, 0))).values, [2 ** 24, 2 ** 24, 2 ** 24 + 2]);
    // NaN and infinities spread from where they are; 32-bit integers wrap; bools count as int32.
    assertSameValues((await compute([[[1, NaN, 2, Infinity, -Infinity], [5]]], (ops, v) => ops.cumulativeSum(v, 0))).values, [1, NaN, NaN, NaN, NaN], "NaN");
    assertSameValues((await compute([[[1, Infinity, -Infinity], [3]]], (ops, v) => ops.cumulativeSum(v, 0, false, true))).values, [NaN, NaN, -Infinity], "infinities");
    assert.deepEqual((await compute([[[2 ** 31 - 1, 1, 1], [3], "int32"]], (ops, v) => ops.cumulativeSum(v, 0))).values, [2 ** 31 - 1, -(2 ** 31), -(2 ** 31) + 1]);
    assert.deepEqual((await compute([[[2 ** 32 - 1, 2, 3], [3], "uint32"]], (ops, v) => ops.cumulativeSum(v, 0))).values, [2 ** 32 - 1, 1, 4]);
    const counted = await compute([[[1, 0, 1, 1], [4], "bool"]], (ops, v) => ops.cumulativeSum(v, 0, true));
    assert.equal(counted.dtype, "int32");
    assert.deepEqual(counted.values, [0, 1, 1, 2]);
    // A narrow dtype is rounded once, from the exact sum: int8 wraps, int4 saturates.
    assert.deepEqual((await compute([[[100, 100, -100], [3], "int8"]], (ops, v) => ops.cumulativeSum(v, 0))).values, [100, -56, 100]);
    assert.deepEqual((await compute([[[7, 7, -7], [3], "int4"]], (ops, v) => ops.cumulativeSum(v, 0))).values, [7, 7, 7]);
    assert.deepEqual((await compute([[[], [2, 0]]], (ops, v) => ops.cumulativeSum(v, 1))).values, []);
});

test("resample: half-pixel centres, the filters' weights, the taps outside left out, and the transpose", async () => {
    // Doubled, linear: centres at -0.25, 0.25, 0.75 and 1.25; outside, the edge alone.
    assert.deepEqual((await compute([[[0, 4], [2]]], (ops, v) => ops.resample(v, 0, 4))).values, [0, 1, 3, 4]);
    // Along the first axis of [2, 2]: each column on its own.
    assert.deepEqual((await compute([[[0, 10, 4, 30], [2, 2]]], (ops, v) => ops.resample(v, 0, 4))).values, [0, 10, 1, 15, 3, 25, 4, 30]);
    // Keys's cubic at distances 1.75, 0.75, 0.25 and 1.25: -0.0234375, 0.2265625, 0.8671875, -0.0703125.
    // Result 2's centre is at 0.75: its tap at -1 is left out, and the others scaled by 1 / 1.0234375.
    const cubic = await compute([[[0, 0, 8, 0, 0], [5]]], (ops, v) => ops.resample(v, 0, 10, "cubic"));
    const edge = 8 * Math.fround(-0.0703125 / 1.0234375);
    assert.deepEqual(cubic.values.slice(2, 8), [edge, 1.8125, 6.9375, 6.9375, 1.8125, edge]);
    // Area halves: the mean of each pair; nearest takes the position under each centre.
    assert.deepEqual((await compute([[[1, 2, 3, 4], [4]]], (ops, v) => ops.resample(v, 0, 2, "area"))).values, [1.5, 3.5]);
    assert.deepEqual((await compute([[[5, 6, 7], [3]]], (ops, v) => ops.resample(v, 0, 2, "nearest"))).values, [5, 7]);
    // Shrinking by 2 with linear: without antialiasing the pairs' means, with it [1, 3, 3, 1] / 8
    // around each centre (the first three scaled to 1, at the edge).
    const x = [[8, 0, 0, 0, 0, 8], [6]];
    assert.deepEqual((await compute([x], (ops, v) => ops.resample(v, 0, 3, "linear", false))).values, [4, 0, 4]);
    assert.deepEqual((await compute([x], (ops, v) => ops.resample(v, 0, 3))).values, [Math.fround(24 / 7), 0, Math.fround(24 / 7)]);
    // The transpose: each input position gets the gradients of the results it fed, weighted.
    assert.deepEqual((await compute([[[1, 2, 3, 4], [4]]], (ops, v) => ops.resample(v, 0, 2, "linear", true, true))).values, [1 + 1.5 + 0.75, 0.5 + 2.25 + 4]);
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

// conv2d computed plainly: the image padded with zeros by `pads` [top, bottom, left, right], then
// for each result element, the taps (dilated) and its group's channels summed in float64.
function plainConv2d(x, [batch, height, width, channels], kernel, [kernelHeight, kernelWidth, groupChannels, outChannels], { strides, dilations, groups, pads }) {
    const paddedHeight = height + pads[0] + pads[1];
    const paddedWidth = width + pads[2] + pads[3];
    const padded = new Float64Array(batch * paddedHeight * paddedWidth * channels);
    x.forEach((value, index) => {
        const c = index % channels;
        const w = Math.floor(index / channels) % width;
        const h = Math.floor(index / (channels * width)) % height;
        const b = Math.floor(index / (channels * width * height));
        padded[((b * paddedHeight + h + pads[0]) * paddedWidth + w + pads[2]) * channels + c] = value;
    });
    const outHeight = Math.floor((paddedHeight - (kernelHeight - 1) * dilations[0] - 1) / strides[0]) + 1;
    const outWidth = Math.floor((paddedWidth - (kernelWidth - 1) * dilations[1] - 1) / strides[1]) + 1;
    const values = [];
    for (let b = 0; b < batch; b++) {
        for (let oh = 0; oh < outHeight; oh++) {
            for (let ow = 0; ow < outWidth; ow++) {
                for (let o = 0; o < outChannels; o++) {
                    const group = Math.floor(o / (outChannels / groups));
                    let sum = 0;
                    for (let i = 0; i < kernelHeight; i++) {
                        for (let j = 0; j < kernelWidth; j++) {
                            for (let c = 0; c < groupChannels; c++) {
                                const h = oh * strides[0] + i * dilations[0];
                                const w = ow * strides[1] + j * dilations[1];
                                sum += padded[((b * paddedHeight + h) * paddedWidth + w) * channels + group * groupChannels + c] * kernel[((i * kernelWidth + j) * groupChannels + c) * outChannels + o];
                            }
                        }
                    }
                    values.push(sum);
                }
            }
        }
    }
    return { "shape": [batch, outHeight, outWidth, outChannels], values };
}

test("conv2d with dilations, groups and pads: a plain loop over the padded image", async () => {
    // One row of two channels in two groups, taps 2 apart: channel 0 adds x[w] and x[w + 2],
    // channel 1 subtracts them.
    const row = [[1, 10, 2, 20, 3, 30, 4, 40, 5, 50], [1, 1, 5, 2]];
    const taps = [[1, 1, 1, -1], [1, 2, 1, 2]];
    assert.deepEqual((await compute([row, taps], (ops, x, k) => ops.conv2d(x, k, [1, 1], "valid", [1, 2], 2))).values, [4, -20, 6, -20, 8, -20]);
    // Pads before the row only (causal): the first results see zeros where x[w - 2] would be.
    assert.deepEqual((await compute([row, taps], (ops, x, k) => ops.conv2d(x, k, [1, 1], "valid", [1, 2], 2, [0, 0, 2, 0]))).values, [1, -10, 2, -20, 4, -20, 6, -20, 8, -20]);

    const random = new Random(14, "dilated");
    const values = (count) => Array.from({ "length": count }, () => random.normal());
    for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, dilations, groups, pads] of [
        [7, 8, 3, 3, 4, 6, [1, 1], [2, 2], 2, [2, 2, 2, 2]],
        [9, 6, 3, 2, 6, 3, [2, 1], [1, 2], 3, [0, 1, 3, 0]],
        [6, 7, 2, 3, 3, 3, [2, 2], [2, 3], 3, [1, 0, 0, 0]],
        [5, 9, 1, 3, 4, 8, [1, 1], [1, 3], 4, [0, 0, 6, 0]],
        [8, 8, 3, 3, 2, 4, [1, 1], [3, 3], 1, [0, 0, 0, 0]]
    ]) {
        const xShape = [2, height, width, inChannels];
        const kernelShape = [kernelHeight, kernelWidth, inChannels / groups, outChannels];
        const x = values(xShape.reduce((a, b) => a * b));
        const kernel = values(kernelShape.reduce((a, b) => a * b));
        const actual = await compute([[x, xShape, "float64"], [kernel, kernelShape, "float64"]], (ops, image, k) => ops.conv2d(image, k, strides, "valid", dilations, groups, pads));
        const expected = plainConv2d(x, xShape, kernel, kernelShape, { strides, dilations, groups, pads });
        assert.deepEqual(actual.shape, expected.shape);
        assertClose(actual.values, expected.values, 1e-12);
    }
    // "same" pads a dilated kernel by the span it covers: 3 taps 2 apart span 5 rows, 3 taps 3
    // apart 7 columns, and with strides of 2 the result keeps half the rows, rounded up.
    for (const strides of [[1, 1], [2, 2]]) {
        const xShape = [1, 7, 8, 2];
        const kernelShape = [3, 3, 2, 2];
        const x = values(112);
        const kernel = values(36);
        const pads = strides[0] === 1 ? [2, 2, 3, 3] : [2, 2, 2, 3];
        const actual = await compute([[x, xShape, "float64"], [kernel, kernelShape, "float64"]], (ops, image, k) => ops.conv2d(image, k, strides, "same", [2, 3]));
        const expected = plainConv2d(x, xShape, kernel, kernelShape, { strides, "dilations": [2, 3], "groups": 1, pads });
        assert.deepEqual(actual.shape, expected.shape);
        assertClose(actual.values, expected.values, 1e-12);
    }
    // int32 wraps in a grouped convolution too.
    const wrapped = await compute([[[2 ** 30, 7, 3, 7], [1, 1, 2, 2], "int32"], [[3, 5], [1, 1, 1, 2], "int32"]], (ops, x, k) => ops.conv2d(x, k, [1, 1], "valid", [1, 1], 2));
    assert.deepEqual(wrapped.values, [-(2 ** 30), 35, 9, 35]);
});

test("conv2dTranspose and conv2dKernelGradient stay the adjoints with dilations, groups and pads", async () => {
    const random = new Random(15, "adjoint settings");
    const values = (count) => Array.from({ "length": count }, () => random.normal());
    const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
    for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding, dilations, groups, pads] of [
        [7, 8, 3, 3, 4, 6, [1, 1], "same", [2, 2], 2, null],
        [9, 6, 3, 2, 6, 3, [2, 1], "valid", [1, 2], 3, [0, 1, 3, 0]],
        [6, 7, 2, 3, 3, 6, [2, 2], "same", [2, 3], 3, null],
        [5, 9, 1, 3, 4, 8, [1, 1], "valid", [1, 3], 4, [0, 0, 6, 0]],
        [8, 9, 3, 3, 2, 2, [3, 2], "valid", [1, 1], 2, [2, 1, 0, 2]]
    ]) {
        const settings = [strides, padding, dilations, groups, pads];
        const kernelSize = [kernelHeight, kernelWidth];
        const x = [values(2 * height * width * inChannels), [2, height, width, inChannels], "float64"];
        const kernel = [values(kernelHeight * kernelWidth * inChannels / groups * outChannels), [kernelHeight, kernelWidth, inChannels / groups, outChannels], "float64"];
        const y = await compute([x, kernel], (ops, image, k) => ops.conv2d(image, k, ...settings));
        const g = [values(y.values.length), y.shape, "float64"];
        const back = await compute([g, kernel], (ops, gradient, k) => ops.conv2dTranspose(gradient, k, [height, width], ...settings));
        const kernelGradient = await compute([x, g], (ops, image, gradient) => ops.conv2dKernelGradient(image, gradient, kernelSize, ...settings));
        const expected = dot(y.values, g[0]);
        assertClose([dot(x[0], back.values), dot(kernel[0], kernelGradient.values)], [expected, expected], 1e-12);
    }
});

test("gather: rows by index, zeros for an index that names no row, any dtype", async () => {
    const table = [[1, 2, 3, 4, 5, 6], [3, 2]];
    const picked = await compute([table, [[2, 0, 2, -1, 3, 1], [2, 3], "int32"]], (ops, x, indices) => ops.gather(x, indices));
    assert.deepEqual(picked.shape, [2, 3, 2]);
    assert.deepEqual(picked.values, [5, 6, 1, 2, 5, 6, 0, 0, 0, 0, 3, 4]);
    const bytes = await compute([[[10, 20, 30], [3], "uint8"], [[2, 2, 0], [3], "uint16"]], (ops, x, indices) => ops.gather(x, indices));
    assert.equal(bytes.dtype, "uint8");
    assert.deepEqual(bytes.values, [30, 30, 10]);
    // Rows of a 3-D table, and a scalar index.
    const blocks = await compute([[[1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2]], [[1], [], "int8"]], (ops, x, indices) => ops.gather(x, indices));
    assert.deepEqual(blocks, { "shape": [2, 2], "dtype": "float32", "values": [5, 6, 7, 8] });
    const narrow = await compute([[[0.3, 2.7], [2], "fp8_e4m3"], [[1, 0, 1], [3], "int32"]], (ops, x, indices) => ops.gather(x, indices));
    assert.deepEqual(narrow.values, [2.75, 0.3125, 2.75]);
});

test("scatterAdd: rows added up in the order of the indices, ints wrapping at 32 bits", async () => {
    const values = [[1, 2, 3, 4, 5, 6, 7, 8], [4, 2]];
    const sums = await compute([[[2, 0, 2, 5], [4], "int32"], values], (ops, indices, x) => ops.scatterAdd(indices, x, 3));
    assert.deepEqual(sums, { "shape": [3, 2], "dtype": "float32", "values": [3, 4, 0, 0, 6, 8] });
    const counted = await compute([[[1, 1, -1, 0], [2, 2], "int8"], [[1, 0, 1, 1], [2, 2], "bool"]], (ops, indices, flags) => ops.scatterAdd(indices, flags, 2));
    assert.deepEqual(counted, { "shape": [2], "dtype": "int32", "values": [1, 1] });
    const wrapped = await compute([[[0, 0], [2], "uint8"], [[2 ** 31 - 1, 5], [2], "int32"]], (ops, indices, x) => ops.scatterAdd(indices, x, 1));
    assert.deepEqual(wrapped.values, [-(2 ** 31) + 4]);
    // NaN spreads only to its own row.
    const special = await compute([[[0, 1, 1], [3], "int32"], [[NaN, 1, -0], [3]]], (ops, indices, x) => ops.scatterAdd(indices, x, 2));
    assert.ok(Number.isNaN(special.values[0]));
    assert.equal(special.values[1], 1);
});

test("gather and scatterAdd are adjoint: <gather(x, i), y> = <x, scatterAdd(i, y)>", async () => {
    const random = new Random(3, "adjoint");
    const x = Array.from({ "length": 12 }, () => random.normal());
    const indices = Array.from({ "length": 10 }, () => random.below(6) - 1);
    const y = Array.from({ "length": 30 }, () => random.normal());
    const picked = await compute([[x, [4, 3]], [indices, [10], "int32"]], (ops, table, at) => ops.gather(table, at));
    const summed = await compute([[indices, [10], "int32"], [y, [10, 3]]], (ops, at, rows) => ops.scatterAdd(at, rows, 4));
    const left = picked.values.reduce((sum, value, index) => sum + value * y[index], 0);
    const right = summed.values.reduce((sum, value, index) => sum + value * x[index], 0);
    assert.ok(Math.abs(left - right) < 1e-5 * Math.max(1, Math.abs(left)), `${left} != ${right}`);
});

// --- Picking along an axis, and rearranging ---------------------------------------------------

/**
 * A direct loop: element `index` of a result of `shape` is element `source(index)` of x, a
 * [values, shape] (an index of x there), or 0 where `source` gives null.
 */
function rearranged([values, shape], resultShape, source) {
    const offsetOf = (index) => index.reduce((offset, position, axis) => offset * shape[axis] + position, 0);
    const count = resultShape.reduce((product, size) => product * size, 1);
    return Array.from({ "length": count }, (_, flat) => {
        const index = [];
        for (let axis = resultShape.length - 1, rest = flat; axis >= 0; axis--) {
            index[axis] = rest % resultShape[axis];
            rest = Math.floor(rest / resultShape[axis]);
        }
        const from = source(index);
        return from === null ? 0 : values[offsetOf(from)];
    });
}

test("indexSelect: slices along an axis by index, zeros for an index that names none, any dtype", async () => {
    const x = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [2, 3, 2]];
    const middle = await compute([x, [[2, 0, 2, -1, 3], [5], "int32"]], (ops, value, indices) => ops.indexSelect(value, indices, 1));
    assert.deepEqual(middle, { "shape": [2, 5, 2], "dtype": "float32", "values": [5, 6, 1, 2, 5, 6, 0, 0, 0, 0, 11, 12, 7, 8, 11, 12, 0, 0, 0, 0] });
    const last = await compute([x, [[1, 1, 0], [3], "uint8"]], (ops, value, indices) => ops.indexSelect(value, indices, -1));
    assert.deepEqual(last.values, [2, 2, 1, 4, 4, 3, 6, 6, 5, 8, 8, 7, 10, 10, 9, 12, 12, 11]);
    const first = await compute([x, [[1], [1], "int8"]], (ops, value, indices) => ops.indexSelect(value, indices, 0));
    assert.deepEqual(first, { "shape": [1, 3, 2], "dtype": "float32", "values": [7, 8, 9, 10, 11, 12] });
    // Special values are copied as they are, of any dtype.
    const special = await compute([[[NaN, -0, Infinity, -Infinity], [4], "float64"], [[3, 1, 0, 2, 9], [5], "int16"]], (ops, value, indices) => ops.indexSelect(value, indices, 0));
    assertSameValues(special.values, [-Infinity, -0, NaN, Infinity, 0], "special values");
    const narrow = await compute([[[0.3, 2.7, -1.1], [3], "fp8_e4m3"], [[2, 7, 0], [3], "uint32"]], (ops, value, indices) => ops.indexSelect(value, indices, 0));
    assert.deepEqual(narrow, { "shape": [3], "dtype": "fp8_e4m3", "values": [-1.125, 0, 0.3125] });
    const flags = await compute([[[1, 0, 1], [3], "bool"], [[2, 2, 1, -5], [4], "int32"]], (ops, value, indices) => ops.indexSelect(value, indices, 0));
    assert.deepEqual(flags, { "shape": [4], "dtype": "bool", "values": [1, 1, 0, 0] });
    const none = await compute([x, [[], [0], "int32"]], (ops, value, indices) => ops.indexSelect(value, indices, 1));
    assert.deepEqual(none, { "shape": [2, 0, 2], "dtype": "float32", "values": [] });
});

test("indexAdd: slices added up in the order of the indices, ints wrapping at 32 bits", async () => {
    const values = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [2, 3, 2]];
    const sums = await compute([values, [[2, 0, 2], [3], "int32"]], (ops, x, indices) => ops.indexAdd(x, indices, 1, 4));
    assert.deepEqual(sums, { "shape": [2, 4, 2], "dtype": "float32", "values": [3, 4, 0, 0, 6, 8, 0, 0, 9, 10, 0, 0, 18, 20, 0, 0] });
    const counted = await compute([[[1, 0, 1, 1], [2, 2], "bool"], [[1, -1], [2], "int8"]], (ops, flags, indices) => ops.indexAdd(flags, indices, 1, 2));
    assert.deepEqual(counted, { "shape": [2, 2], "dtype": "int32", "values": [0, 1, 0, 1] });
    const wrapped = await compute([[[2 ** 31 - 1, 5], [1, 2], "int32"], [[0, 0], [2], "uint8"]], (ops, x, indices) => ops.indexAdd(x, indices, 1, 1));
    assert.deepEqual(wrapped.values, [-(2 ** 31) + 4]);
    // NaN spreads only to its own slice, and infinities of both signs make one.
    const special = await compute([[[NaN, 1, -0, Infinity, -Infinity], [5]], [[0, 1, 1, 2, 2], [5], "int32"]], (ops, x, indices) => ops.indexAdd(x, indices, 0, 3));
    assertSameValues(special.values, [NaN, 1, NaN], "special values");
});

test("indexSelect and indexAdd are adjoint: <indexSelect(x, i), y> = <x, indexAdd(y, i)>", async () => {
    const random = new Random(4, "adjoint along an axis");
    const x = Array.from({ "length": 24 }, () => random.normal());
    const indices = Array.from({ "length": 7 }, () => random.below(6) - 1);
    const y = Array.from({ "length": 42 }, () => random.normal());
    const picked = await compute([[x, [2, 4, 3]], [indices, [7], "int32"]], (ops, value, at) => ops.indexSelect(value, at, 1));
    const summed = await compute([[y, [2, 7, 3]], [indices, [7], "int32"]], (ops, value, at) => ops.indexAdd(value, at, 1, 4));
    const left = picked.values.reduce((sum, value, index) => sum + value * y[index], 0);
    const right = summed.values.reduce((sum, value, index) => sum + value * x[index], 0);
    assert.ok(Math.abs(left - right) < 1e-5 * Math.max(1, Math.abs(left)), `${left} != ${right}`);
});

test("indexMax: the largest of the slices an index names, the dtype's smallest where none does", async () => {
    const values = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [2, 3, 2]];
    const largest = await compute([values, [[2, 0, 2], [3], "int32"]], (ops, x, indices) => ops.indexMax(x, indices, 1, 4));
    assert.deepEqual(largest, { "shape": [2, 4, 2], "dtype": "float32", "values": [3, 4, -Infinity, -Infinity, 5, 6, -Infinity, -Infinity, 9, 10, -Infinity, -Infinity, 11, 12, -Infinity, -Infinity] });
    // The smallest is reduceMax's of nothing: fp8_e4m3 has no infinity, and saturates.
    for (const [dtype, smallest] of [["int32", -(2 ** 31)], ["int8", -128], ["int4", -8], ["uint8", 0], ["uint32", 0], ["bool", 0], ["float16", -Infinity], ["fp8_e4m3", -448]]) {
        const found = await compute([[[1, 0, 1, 1], [4], dtype], [[0, 0, 1, -1], [4], "int8"]], (ops, x, indices) => ops.indexMax(x, indices, 0, 3));
        assert.deepEqual(found, { "shape": [3], "dtype": dtype, "values": [1, 1, smallest] }, dtype);
    }
    // NaN wins wherever it comes, +0 is larger than -0, and -0 alone stays.
    const special = await compute([[[1, NaN, -0, 0, 0, -0, -0, -Infinity], [8]], [[0, 0, 1, 1, 2, 2, 3, 4], [8], "uint32"]], (ops, x, indices) => ops.indexMax(x, indices, 0, 6));
    assertSameValues(special.values, [NaN, 0, 0, -0, -Infinity, -Infinity], "special values");
    const none = await compute([[[], [2, 0], "int16"], [[], [0], "int32"]], (ops, x, indices) => ops.indexMax(x, indices, 1, 2));
    assert.deepEqual(none, { "shape": [2, 2], "dtype": "int16", "values": [-32768, -32768, -32768, -32768] });
    const nowhere = await compute([values, [[0, 1, 2], [3], "int32"]], (ops, x, indices) => ops.indexMax(x, indices, 1, 0));
    assert.deepEqual(nowhere, { "shape": [2, 0, 2], "dtype": "float32", "values": [] });
});

test("indexMaxGrad: the values that are their slice's largest share its gradient, whatever its dtype", async () => {
    // Index 9 names no slice of 2: its value gets nothing.
    const [x, indices] = [[[3, 7, 7, 1, 5, 2], [6]], [[0, 0, 0, 1, 1, 9], [6], "int32"]];
    const shares = (dtype, g = [6, 3]) => compute([x, indices, [g, [2], dtype]], (ops, values, positions, gradient) => ops.indexMaxGrad(values, positions, ops.indexMax(values, positions, 0, 2), gradient, 0));
    for (const [dtype, result] of [["float32", "float32"], ["float64", "float64"], ["int32", "float32"], ["uint8", "float32"], ["fp8_e4m3", "fp8_e4m3"]]) {
        const { values, dtype: found } = await shares(dtype);
        assert.equal(found, result, dtype);
        assert.deepEqual(values, [0, 3, 3, 0, 3, 0], dtype);
    }
    assert.deepEqual((await shares("bool", [1, 0])).values, [0, 0.5, 0.5, 0, 0, 0]);
    // A slice whose largest is NaN shares its gradient among all its values; -0 ties with +0.
    const nan = await compute([[[NaN, 2, 1, -0, 0], [5]], [[0, 0, 1, 2, 2], [5], "int32"], [[6, 3, 4], [3]]], (ops, values, positions, gradient) => ops.indexMaxGrad(values, positions, ops.indexMax(values, positions, 0, 3), gradient, 0));
    assert.deepEqual(nan.values, [3, 3, 3, 2, 2]);
    const flags = await compute([[[0, 1, 1], [3], "bool"], [[0, 0, 0], [3], "int8"], [[4], [1], "float16"]], (ops, values, positions, gradient) => ops.indexMaxGrad(values, positions, ops.indexMax(values, positions, 0, 1), gradient, 0));
    assert.deepEqual(flags, { "shape": [3], "dtype": "float16", "values": [0, 2, 2] });
});

test("takeAlong: an element along an axis for every index, zeros for an index that names none, any dtype", async () => {
    const x = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [2, 3, 2]];
    const middle = await compute([x, [[2, 0, 1, 1, 0, -1, 3, 2], [2, 2, 2], "int32"]], (ops, value, indices) => ops.takeAlong(value, indices, 1));
    assert.deepEqual(middle, { "shape": [2, 2, 2], "dtype": "float32", "values": [5, 2, 3, 4, 7, 0, 0, 12] });
    const last = await compute([x, [Array.from({ "length": 18 }, (_, index) => [1, 1, 0][index % 3]), [2, 3, 3], "uint8"]], (ops, value, indices) => ops.takeAlong(value, indices, -1));
    assert.deepEqual(last.values, [2, 2, 1, 4, 4, 3, 6, 6, 5, 8, 8, 7, 10, 10, 9, 12, 12, 11]);
    const first = await compute([x, [[1, 0, 0, 1, 1, 1], [1, 3, 2], "int8"]], (ops, value, indices) => ops.takeAlong(value, indices, 0));
    assert.deepEqual(first, { "shape": [1, 3, 2], "dtype": "float32", "values": [7, 2, 3, 10, 11, 12] });
    // Special values are copied as they are, of any dtype.
    const special = await compute([[[NaN, -0, Infinity, -Infinity], [4], "float64"], [[3, 1, 0, 2, 9], [5], "int16"]], (ops, value, indices) => ops.takeAlong(value, indices, 0));
    assertSameValues(special.values, [-Infinity, -0, NaN, Infinity, 0], "special values");
    const narrow = await compute([[[0.3, 2.7, -1.1], [3], "fp8_e4m3"], [[2, 7, 0], [3], "uint32"]], (ops, value, indices) => ops.takeAlong(value, indices, 0));
    assert.deepEqual(narrow, { "shape": [3], "dtype": "fp8_e4m3", "values": [-1.125, 0, 0.3125] });
    const flags = await compute([[[1, 0, 1], [3], "bool"], [[2, 2, 1, -5], [4], "int32"]], (ops, value, indices) => ops.takeAlong(value, indices, 0));
    assert.deepEqual(flags, { "shape": [4], "dtype": "bool", "values": [1, 1, 0, 0] });
    const none = await compute([x, [[], [2, 0, 2], "int32"]], (ops, value, indices) => ops.takeAlong(value, indices, 1));
    assert.deepEqual(none, { "shape": [2, 0, 2], "dtype": "float32", "values": [] });
});

test("addAlong: values added up in the order of their indices along an axis, from +0, ints wrapping at 32 bits", async () => {
    const values = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [2, 3, 2]];
    const sums = await compute([values, [[2, 0, 0, 0, 2, -1, 1, 1, 3, 1, 1, 0], [2, 3, 2], "int32"]], (ops, x, indices) => ops.addAlong(x, indices, 1, 3));
    assert.deepEqual(sums, { "shape": [2, 3, 2], "dtype": "float32", "values": [3, 6, 0, 0, 6, 0, 0, 12, 18, 18, 0, 0] });
    const counted = await compute([[[1, 0, 1, 1], [2, 2], "bool"], [[1, -1, 0, 1], [2, 2], "int8"]], (ops, flags, indices) => ops.addAlong(flags, indices, 1, 2));
    assert.deepEqual(counted, { "shape": [2, 2], "dtype": "int32", "values": [0, 1, 1, 1] });
    const wrapped = await compute([[[2 ** 31 - 1, 5], [1, 2], "int32"], [[0, 0], [1, 2], "uint8"]], (ops, x, indices) => ops.addAlong(x, indices, 1, 1));
    assert.deepEqual(wrapped.values, [-(2 ** 31) + 4]);
    // NaN spreads only to its own position, infinities of both signs make one, and a sum of -0
    // alone is +0, as PyTorch's scatter_add_ into zeros gives it.
    const special = await compute([[[NaN, 1, -0, Infinity, -Infinity, -0], [6]], [[0, 1, 1, 2, 2, 3], [6], "int32"]], (ops, x, indices) => ops.addAlong(x, indices, 0, 4));
    assertSameValues(special.values, [NaN, 1, NaN, 0], "special values");
});

test("takeAlong and addAlong are adjoint: <takeAlong(x, i), y> = <x, addAlong(y, i)>", async () => {
    const random = new Random(6, "adjoint with an index each");
    const x = Array.from({ "length": 24 }, () => random.normal());
    const indices = Array.from({ "length": 42 }, () => random.below(6) - 1);
    const y = Array.from({ "length": 42 }, () => random.normal());
    const picked = await compute([[x, [2, 4, 3]], [indices, [2, 7, 3], "int32"]], (ops, value, at) => ops.takeAlong(value, at, 1));
    const summed = await compute([[y, [2, 7, 3]], [indices, [2, 7, 3], "int32"]], (ops, value, at) => ops.addAlong(value, at, 1, 4));
    const left = picked.values.reduce((sum, value, index) => sum + value * y[index], 0);
    const right = summed.values.reduce((sum, value, index) => sum + value * x[index], 0);
    assert.ok(Math.abs(left - right) < 1e-5 * Math.max(1, Math.abs(left)), `${left} != ${right}`);
});

test("argSort: positions in argMax's order, NaN above every number, -0 and +0 equal, ties by position both ways", async () => {
    const x = [[3, NaN, -0, 1, 0, -2, NaN, 1, -Infinity, Infinity], [10], "float64"];
    assert.deepEqual((await compute([x], (ops, v) => ops.argSort(v))).values, [8, 5, 2, 4, 3, 7, 0, 9, 1, 6]);
    assert.deepEqual((await compute([x], (ops, v) => ops.argSort(v, 0, true))).values, [1, 6, 9, 0, 3, 7, 2, 4, 5, 8]);
    // Along the first of three axes: each column of [3, 2, 2] on its own.
    const columns = [[2, 0, 1, 1, 0, 0, 2, 1, 1, 0, 2, 1], [3, 2, 2], "int8"];
    assert.deepEqual((await compute([columns], (ops, v) => ops.argSort(v, 0))).values, [1, 0, 0, 0, 2, 1, 1, 1, 0, 2, 2, 2]);
    // Every dtype: unsigned integers, bools, packed and narrow floats, a row of one and of none.
    assert.deepEqual((await compute([[[300, 7, 65535, 7], [4], "uint16"]], (ops, v) => ops.argSort(v, -1, true))).values, [2, 0, 1, 3]);
    assert.deepEqual((await compute([[[1, 0, 1, 0], [2, 2], "bool"]], (ops, v) => ops.argSort(v))).values, [1, 0, 1, 0]);
    assert.deepEqual((await compute([[[-3, 5, -8, 5], [4], "int4"]], (ops, v) => ops.argSort(v))).values, [2, 0, 1, 3]);
    assert.deepEqual((await compute([[[0.3, -1e9, 448, 0.31], [4], "fp8_e4m3"]], (ops, v) => ops.argSort(v))).values, [1, 0, 3, 2]);
    assert.deepEqual((await compute([[[4], [1, 1], "uint32"]], (ops, v) => ops.argSort(v))).values, [0]);
    assert.deepEqual((await compute([[[], [2, 0]]], (ops, v) => ops.argSort(v))).values, []);
});

test("argSort: a stable sort of long rows with many ties, as Array's sort gives it", async () => {
    const random = new Random(8, "argSort");
    const values = Array.from({ "length": 3 * 2000 }, () => random.below(30) - 15);
    const sorted = await compute([[values, [3, 2000], "int32"]], (ops, v) => ops.argSort(v, 1, true));
    for (let row = 0; row < 3; row++) {
        const own = values.slice(2000 * row, 2000 * (row + 1));
        const expected = own.map((_, position) => position).sort((a, b) => own[b] - own[a] || a - b);
        assert.deepEqual(sorted.values.slice(2000 * row, 2000 * (row + 1)), expected);
    }
});

test("sort, argTopK and topK: argSort's values, and its first k, the largest or the smallest", async () => {
    const x = [[0.5, -0, 2, NaN, 0, 2, -1, 0.5], [2, 4]];
    assertSameValues((await compute([x], (ops, v) => ops.sort(v))).values, [-0, 0.5, 2, NaN, -1, 0, 0.5, 2]);
    assertSameValues((await compute([x], (ops, v) => ops.sort(v, 1, true))).values, [NaN, 2, 0.5, -0, 2, 0.5, 0, -1]);
    assert.deepEqual((await compute([x], (ops, v) => ops.argTopK(v, 2))).values, [3, 2, 1, 3]);
    assertSameValues((await compute([x], (ops, v) => ops.topK(v, 2))).values, [NaN, 2, 2, 0.5]);
    assert.deepEqual((await compute([x], (ops, v) => ops.argTopK(v, 3, -1, false))).values, [1, 0, 2, 2, 0, 3]);
    assertSameValues((await compute([x], (ops, v) => ops.topK(v, 1, 0, false))).values, [0, -0, -1, 0.5]);
    assert.deepEqual((await compute([x], (ops, v) => ops.topK(v, 0))).values, []);
    // Ties keep the earlier position first, whichever the direction.
    const ties = [[1, 1, 0, 1], [4], "uint8"];
    assert.deepEqual((await compute([ties], (ops, v) => ops.argTopK(v, 2))).values, [0, 1]);
    assert.deepEqual((await compute([ties], (ops, v) => ops.argTopK(v, 2, 0, false))).values, [2, 0]);
});

// einsum by loops over the values of every letter of an equation with "->" and without "...": each
// element of the result the sum of the operands' products. Returns { shape, values }.
function einsumByLoops(equation, operands) {
    const [left, right] = equation.split("->");
    const terms = left.split(",");
    const sizes = new Map(terms.flatMap((term, index) => [...term].map((letter, axis) => [letter, operands[index][1][axis]])));
    const offset = (term, shape, at) => [...term].reduce((sum, letter, axis) => sum * shape[axis] + at[letter], 0);
    const shape = [...right].map((letter) => sizes.get(letter));
    const result = new Array(shape.reduce((product, size) => product * size, 1)).fill(0);
    const letters = [...sizes.keys()];
    const count = letters.reduce((product, letter) => product * sizes.get(letter), 1);
    for (let flat = 0; flat < count; flat++) {
        const at = {};
        letters.reduceRight((rest, letter) => {
            at[letter] = rest % sizes.get(letter);
            return Math.floor(rest / sizes.get(letter));
        }, flat);
        result[offset(right, shape, at)] += terms.reduce((product, term, index) => product * operands[index][0][offset(term, operands[index][1], at)], 1);
    }
    return { shape, "values": result };
}

test("einsum: the products and sums an equation names, as loops over its letters give them", async () => {
    const random = new Random(12, "einsum");
    const whole = (shape, dtype) => [Array.from({ "length": shape.reduce((product, size) => product * size, 1) }, () => random.below(9) - 4), shape, dtype];
    const EQUATIONS = [
        ["bhqd,bhkd->bhqk", [2, 3, 4, 5], [2, 3, 6, 5]],
        ["bhqd,bhkd->bkhq", [2, 3, 4, 5], [2, 3, 6, 5]],
        ["bhqk,bhkd->bhqd", [2, 3, 4, 6], [2, 3, 6, 5]],
        ["ij,kj->ik", [3, 4], [5, 4]],
        ["bij,jk->kbi", [2, 3, 4], [4, 5]],
        ["ij,i->j", [3, 4], [3]],
        ["i,j->ij", [3], [4]],
        ["i,i->", [5], [5]],
        ["ijk,ikj->i", [2, 3, 4], [2, 4, 3]],
        ["bhqd->bq", [2, 3, 4, 5]],
        ["ijk->kij", [2, 3, 4]],
        ["ijk->", [2, 3, 4]]
    ];
    for (const [equation, ...shapes] of EQUATIONS) {
        for (const dtype of ["float64", "int32", "float32"]) {
            const operands = shapes.map((shape) => whole(shape, dtype));
            const result = await compute(operands, (ops, ...values) => ops.einsum(equation, ...values));
            assert.deepEqual(result, { ...einsumByLoops(equation, operands), dtype }, `${equation} in ${dtype}`);
        }
    }
    // "..." and an equation without "->", as the equation they stand for.
    const same = async (given, written, shapes) => {
        const operands = shapes.map((shape) => whole(shape, "float64"));
        const value = async (equation) => (await compute(operands, (ops, ...values) => ops.einsum(equation, ...values))).values;
        assert.deepEqual(await value(given), await value(written), `${given} as ${written}`);
    };
    await same("...qd,...kd->...qk", "bhqd,bhkd->bhqk", [[2, 3, 4, 5], [2, 3, 6, 5]]);
    await same("...ij,jk->...ik", "abij,jk->abik", [[2, 3, 4, 5], [5, 6]]);
    await same("...ij,...jk->...ik", "abij,bjk->abik", [[2, 3, 4, 5], [3, 5, 2]]);
    await same("i...,i...->...", "iab,iab->ab", [[3, 2, 4], [3, 2, 4]]);
    await same("...ij->ij", "abij->ij", [[2, 3, 4, 5]]);
    await same("ij,jk", "ij,jk->ik", [[2, 3], [3, 4]]);
    await same("aj,jB", "aj,jB->Ba", [[2, 3], [3, 4]]);
    await same("ba", "ba->ab", [[2, 3]]);
    // Bools count in int32, a transpose of bools too.
    const flags = [[1, 0, 1, 1, 1, 0], [2, 3], "bool"];
    assert.deepEqual(await compute([flags, flags], (ops, a, b) => ops.einsum("ij,kj->ik", a, b)), { "shape": [2, 2], "dtype": "int32", "values": [2, 1, 1, 2] });
    assert.deepEqual(await compute([flags], (ops, a) => ops.einsum("ij->ji", a)), { "shape": [3, 2], "dtype": "int32", "values": [1, 1, 0, 1, 1, 0] });
});

test("einsum: the batch dimension in each place, the operands swapping places where it is the columns", async () => {
    const random = new Random(13, "einsum-batch");
    const whole = (shape) => Array.from({ "length": shape.reduce((product, size) => product * size, 1) }, () => random.below(9) - 4);
    for (const [equation, [shapeA, symbolicA], [shapeB, symbolicB]] of [
        ["ij,bj->ib", [[4, 3], [4, 3]], [[5, 3], [BATCH, 3]]],
        ["bi,bj->ij", [[5, 3], [BATCH, 3]], [[5, 2], [BATCH, 2]]],
        ["bhqd,bhkd->hbqk", [[2, 3, 4, 5], [BATCH, 3, 4, 5]], [[2, 3, 6, 5], [BATCH, 3, 6, 5]]],
        ["bqd,kd->qkb", [[2, 4, 5], [BATCH, 4, 5]], [[6, 5], [6, 5]]]
    ]) {
        const { graph, ops } = newGraph();
        const [a, b] = [whole(shapeA), whole(shapeB)];
        const result = ops.einsum(equation, ops.input("a", symbolicA, "float64"), ops.input("b", symbolicB, "float64"));
        const [{ values }] = await evaluate(graph, [result], { "feeds": { "a": [a, shapeA, "float64"], "b": [b, shapeB, "float64"] } });
        assert.deepEqual(values, einsumByLoops(equation, [[a, shapeA], [b, shapeB]]).values, equation);
    }
});

test("flip and roll: the elements reversed, and moved around, as a direct loop gives them", async () => {
    const random = new Random(5, "rearranged");
    const x = [Array.from({ "length": 24 }, () => random.normal()), [2, 3, 4], "float64"];
    const flipped = await compute([x], (ops, value) => ops.flip(value, [1, -1]));
    assert.deepEqual(flipped.values, rearranged(x, [2, 3, 4], ([a, b, c]) => [a, 2 - b, 3 - c]));
    for (const shift of [1, -1, 6, -9, 0, 4]) {
        const rolled = await compute([x], (ops, value) => ops.roll(value, shift, 2));
        assert.deepEqual(rolled.values, rearranged(x, [2, 3, 4], ([a, b, c]) => [a, b, (((c - shift) % 4) + 4) % 4]), `shift ${shift}`);
    }
    // Rows swapped, then each row reversed: special values as they are, in their dtype.
    const special = await compute([[[NaN, -0, Infinity, 1], [2, 2], "float16"]], (ops, value) => ops.flip(ops.roll(value, 1, 0), [1]));
    assert.equal(special.dtype, "float16");
    assertSameValues(special.values, [1, Infinity, -0, NaN], "special values");
    const flags = await compute([[[1, 0, 0], [3], "bool"]], (ops, value) => ops.roll(ops.flip(value, [0]), -1, 0));
    assert.deepEqual(flags, { "shape": [3], "dtype": "bool", "values": [0, 1, 0] });
});

test("pad: a border in each mode, also wider than the axis, of special values and any dtype", async () => {
    const x = [[1, NaN, -0], [1, 3], "float64"];
    const pad = async (pads, mode, value) => (await compute([x], (ops, v) => ops.pad(v, [0, 0, ...pads], mode, value))).values;
    // As NumPy's np.pad gives them, in its modes "reflect", "edge" and "wrap".
    assertSameValues(await pad([4, 5], "reflect"), [1, NaN, -0, NaN, 1, NaN, -0, NaN, 1, NaN, -0, NaN], "reflect");
    assertSameValues(await pad([2, 3], "replicate"), [1, 1, 1, NaN, -0, -0, -0, -0], "replicate");
    assertSameValues(await pad([4, 2], "circular"), [-0, 1, NaN, -0, 1, NaN, -0, 1, NaN], "circular");
    assertSameValues(await pad([1, 1], "constant", 2.5), [2.5, 1, NaN, -0, 2.5], "constant");
    assertSameValues(await pad([0, 2]), [1, NaN, -0, 0, 0], "zeros by default");
    assertSameValues(await pad([0, 0], "reflect"), [1, NaN, -0], "no border");
    const one = await compute([[[7], [1], "int8"]], (ops, v) => ops.pad(v, [2, 1], "reflect"));
    assert.deepEqual(one, { "shape": [4], "dtype": "int8", "values": [7, 7, 7, 7] });
    // Two axes: the rows, then the columns of the rows padded.
    const corners = await compute([[[1, 2, 3, 4], [2, 2], "float64"]], (ops, v) => ops.pad(v, [1, 1, 1, 0], "replicate"));
    assert.deepEqual(corners, { "shape": [4, 3], "dtype": "float64", "values": [1, 1, 2, 1, 1, 2, 3, 3, 4, 3, 3, 4] });
    const framed = await compute([[[1, 2, 3, 4], [2, 2], "uint8"]], (ops, v) => ops.pad(v, [1, 0, 0, 1], "constant", 9));
    assert.deepEqual(framed, { "shape": [3, 3], "dtype": "uint8", "values": [9, 9, 9, 1, 2, 9, 3, 4, 9] });
    // The value as the dtype holds it.
    const narrow = await compute([[[2.7], [1], "fp8_e4m3"]], (ops, v) => ops.pad(v, [1, 0], "constant", 0.3));
    assert.deepEqual(narrow.values, [0.3125, 2.75]);
});

test("tile, repeat, stack and split: copies as a whole, of each element, joined and cut, as a direct loop gives them", async () => {
    const x = [[1, NaN, -0, 4, 5, 6], [2, 3], "float64"];
    const tiled = await compute([x], (ops, v) => ops.tile(v, [2, 3]));
    assert.deepEqual(tiled.shape, [4, 9]);
    assertSameValues(tiled.values, rearranged(x, [4, 9], ([a, b]) => [a % 2, b % 3]), "tile");
    const rows = await compute([x], (ops, v) => ops.repeat(v, 3, 0));
    assertSameValues(rows.values, rearranged(x, [6, 3], ([a, b]) => [Math.floor(a / 3), b]), "repeat rows");
    const columns = await compute([x], (ops, v) => ops.repeat(v, 2, -1));
    assertSameValues(columns.values, rearranged(x, [2, 6], ([a, b]) => [a, Math.floor(b / 2)]), "repeat columns");
    const small = await compute([[[1, -2], [2], "int8"]], (ops, v) => ops.tile(ops.repeat(v, 2, 0), [2]));
    assert.deepEqual(small, { "shape": [8], "dtype": "int8", "values": [1, 1, -2, -2, 1, 1, -2, -2] });

    const y = [[7, 8, 9, 10, 11, 12], [2, 3], "float64"];
    // x, y and x one after the other are a [3, 2, 3] value; the new axis picks one of them.
    const joined = [[...x[0], ...y[0], ...x[0]], [3, 2, 3]];
    for (const axis of [0, 1, 2, -1]) {
        const at = axis < 0 ? axis + 3 : axis;
        const stacked = await compute([x, y], (ops, a, b) => ops.stack([a, b, a], axis));
        const shape = [2, 3];
        shape.splice(at, 0, 3);
        assert.deepEqual(stacked.shape, shape);
        assertSameValues(stacked.values, rearranged(joined, shape, (index) => [index[at], ...index.filter((_, position) => position !== at)]), `stack along ${axis}`);
    }
    const { graph, ops } = newGraph();
    const parts = ops.split(ops.input("x", [2, 3], "float64"), [2, 1], 1);
    const [left, right] = await evaluate(graph, parts, { "feeds": { "x": x } });
    assertSameValues(left.values, [1, NaN, 4, 5], "the first part");
    assertSameValues(right.values, [-0, 6], "the second part");
});

test("oneHot: 1 at each index's class, zeros for an index that names none", async () => {
    const classes = await compute([[[0, 2, -1, 3, 1, 2], [2, 3], "int32"]], (ops, indices) => ops.oneHot(indices, 3));
    assert.deepEqual(classes, { "shape": [2, 3, 3], "dtype": "float32", "values": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1] });
    const bytes = await compute([[[255, 1], [2], "uint8"]], (ops, indices) => ops.oneHot(indices, 2, "int8"));
    assert.deepEqual(bytes, { "shape": [2, 2], "dtype": "int8", "values": [0, 0, 0, 1] });
    const flags = await compute([[[1], [], "int16"]], (ops, index) => ops.oneHot(index, 4, "bool"));
    assert.deepEqual(flags, { "shape": [4], "dtype": "bool", "values": [0, 1, 0, 0] });
    // More classes than the indices' dtype has numbers.
    const wide = await compute([[[255], [1], "uint8"]], (ops, indices) => ops.oneHot(indices, 300));
    assert.deepEqual([wide.values.indexOf(1), wide.values.lastIndexOf(1)], [255, 255]);
});

test("classValue: the value of each target's class, 0 for a target that names none, -0 as 0", async () => {
    // Rows of 3 classes; NaN and infinity elsewhere in a row do not count.
    const values = [[1, -0, NaN, Infinity, 2, -3, 4, 5, 6, 7, 8, 9], [4, 3], "float32"];
    const picked = await compute([values, [[1, 1, 3, -1], [4], "int32"]], (ops, v, t) => ops.classValue(v, t));
    assert.deepEqual(picked, { "shape": [4], "dtype": "float32", "values": [0, 2, 0, 0] });
    assert.ok(Object.is(picked.values[0], 0), "-0 at the named class gives 0, as the sum of the row does");
    // Targets of an unsigned dtype, and a bfloat16 value, which the sum gives back exactly.
    const unsigned = await compute([[[0.5, 1.5, 2.5, 3.5], [2, 2], "bfloat16"], [[1, 255], [2], "uint8"]], (ops, v, t) => ops.classValue(v, t));
    assert.deepEqual(unsigned, { "shape": [2], "dtype": "bfloat16", "values": [1.5, 0] });
});

test("concat and slice: along any axis but the batch, and back", async () => {
    const a = [[1, 2, 3, 4, 5, 6], [2, 3]];
    const b = [[7, 8, 9, 10], [2, 2]];
    const joined = await compute([a, b], (ops, x, y) => ops.concat([x, y], 1));
    assert.deepEqual(joined, { "shape": [2, 5], "dtype": "float32", "values": [1, 2, 3, 7, 8, 4, 5, 6, 9, 10] });
    const stacked = await compute([a, [[0, 0, 0], [1, 3]], a], (ops, x, zeros, y) => ops.concat([x, zeros, y], 0));
    assert.deepEqual(stacked.values, [1, 2, 3, 4, 5, 6, 0, 0, 0, 1, 2, 3, 4, 5, 6]);
    const cut = await compute([a], (ops, x) => ops.slice(x, -1, 1, 2));
    assert.deepEqual(cut, { "shape": [2, 2], "dtype": "float32", "values": [2, 3, 5, 6] });
    const rows = await compute([[[1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2], "int16"]], (ops, x) => ops.slice(x, 1, 1, 1));
    assert.deepEqual(rows, { "shape": [2, 1, 2], "dtype": "int16", "values": [3, 4, 7, 8] });
    // Joining the parts of a slice gives the tensor back, bit for bit (signed zeros and NaN too).
    const special = [[-0, NaN, Infinity, 1, -1, 0], [3, 2]];
    const parts = await compute([special], (ops, x) => ops.concat([ops.slice(x, 0, 0, 1), ops.slice(x, 0, 1, 2)], 0));
    assert.deepEqual(parts.values, [-0, NaN, Infinity, 1, -1, 0]);
});

test("randomUniform: the stream of a Random with the step in the counter, in [0, 1)", async () => {
    const draw = async (step, shape, seed, stream) => (await compute([[[step], [], "uint32"]], (ops, s) => ops.randomUniform(s, shape, seed, stream))).values;
    // At step 0, the top 24 bits of what new Random(seed, stream) hands out, in order.
    const random = new Random(7, "a/stream");
    const expected = Array.from({ "length": 11 }, () => (random.uint32() >>> 8) * 2 ** -24);
    assert.deepEqual(await draw(0, [11], 7, "a/stream"), expected);
    // The shape only arranges them.
    assert.deepEqual(await draw(0, [1, 11], 7, "a/stream"), expected);
    // Another step, seed or stream draws other numbers; the same ones draw the same.
    const first = await draw(5, [1000], 7, "a/stream");
    assert.deepEqual(await draw(5, [1000], 7, "a/stream"), first);
    for (const other of [await draw(6, [1000], 7, "a/stream"), await draw(5, [1000], 8, "a/stream"), await draw(5, [1000], 7, "b/stream")]) {
        assert.ok(other.filter((value, index) => value === first[index]).length < 5);
    }
    // Uniform in [0, 1), and multiples of 2^-24.
    const many = await draw(1, [20000], 0, "");
    assert.ok(many.every((value) => value >= 0 && value < 1 && Number.isInteger(value * 2 ** 24)));
    const mean = many.reduce((sum, value) => sum + value, 0) / many.length;
    assert.ok(Math.abs(mean - 0.5) < 0.01, `mean ${mean}`);
    assert.ok(Math.abs(many.filter((value) => value < 0.25).length / many.length - 0.25) < 0.01);
    // A batch dimension takes its size from the step that runs.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const draws = ops.randomUniform(ops.input("step", [], "uint32"), [...x.shape]);
    const [result] = await evaluate(graph, [draws], { "feeds": { "x": [[1, 2, 3, 4, 5, 6], [3, 2]], "step": [[0], [], "uint32"] } });
    assert.deepEqual(result.shape, [3, 2]);
});

test("randomNormal: Box–Muller of two uniform draws, of mean 0 and deviation 1, from a seed", async () => {
    const draw = async (step, shape, seed, stream) => (await compute([[[step], [], "uint32"]], (ops, s) => ops.randomNormal(s, shape, seed, stream))).values;
    const uniform = async (stream) => (await compute([[[3], [], "uint32"]], (ops, s) => ops.randomUniform(s, [50], 9, stream))).values;
    const [radius, angle] = [await uniform("noise/radius"), await uniform("noise/angle")];
    const expected = radius.map((u, i) => Math.fround(Math.fround(Math.sqrt(Math.fround(Math.fround(Math.log1p(-u)) * -2))) * Math.fround(Math.cos(Math.fround(angle[i] * Math.fround(2 * Math.PI))))));
    assert.deepEqual(await draw(3, [50], 9, "noise"), expected);
    assert.deepEqual(await draw(3, [5, 10], 9, "noise"), expected);
    const first = await draw(4, [1000], 9, "noise");
    for (const other of [await draw(5, [1000], 9, "noise"), await draw(4, [1000], 10, "noise"), await draw(4, [1000], 9, "other")]) {
        assert.ok(other.filter((value, index) => value === first[index]).length < 5);
    }
    const many = await draw(1, [20000], 0, "");
    const mean = many.reduce((sum, value) => sum + value, 0) / many.length;
    const deviation = Math.sqrt(many.reduce((sum, value) => sum + (value - mean) ** 2, 0) / many.length);
    assert.ok(Math.abs(mean) < 0.03 && Math.abs(deviation - 1) < 0.03, `mean ${mean}, deviation ${deviation}`);
    assert.ok(many.every(Number.isFinite));
    assert.ok(Math.abs(many.filter((value) => Math.abs(value) < 1).length / many.length - 0.6827) < 0.01);
});

test("variance, normalize and normalizeGrad: the values of their decompositions", async () => {
    const square = [[1, 2, 3, 4], [2, 2]];
    // Per column: [1, 3] and [2, 4], both of variance 1; over everything: 1.25.
    assert.deepEqual((await compute([square], (ops, x) => ops.variance(x, [0]))).values, [1, 1]);
    assert.deepEqual((await compute([square], (ops, x) => ops.variance(x))).values, [1.25]);
    // Each column to mean 0 and variance 1, then times [2, 1] plus [0, 10].
    const normalized = await compute([square, [[2, 1], [2]], [[0, 10], [2]]], (ops, x, scale, offset) => ops.normalize(x, scale, offset, [0], 0));
    assert.deepEqual(normalized.values, [-2, 9, 2, 11]);
    // The gradient of normalize for x = [0, 1, 5] (mean 2, variance 14 / 3) and a gradient of
    // [1, 0, 0]: sqrt(3 / 14) * [8, -10, 2] / 21, which adds up to 0, as the normalized values
    // do not change when x moves as a whole.
    const gradient = await compute([[[0, 1, 5], [3]], [[1, 0, 0], [3]]], (ops, x, g) => {
        const one = ops.constant(1, [], "float32");
        return ops.normalizeGrad(x, one, g, ops.reduceMean(x, [0], true), ops.variance(x, [0], true), [0], 0);
    });
    const r = Math.sqrt(3 / 14);
    assertClose(gradient.values, [8 * r / 21, -10 * r / 21, 2 * r / 21]);
    // normalizeWith with the columns' own statistics, and epsilon 0: normalize's values.
    const given = await compute([square, [[2, 1], [2]], [[0, 10], [2]]], (ops, x, scale, offset) => ops.normalizeWith(x, scale, offset, ops.reduceMean(x, [0]), ops.variance(x, [0]), [0]));
    assert.deepEqual(given.values, [-2, 9, 2, 11]);
    // A group whose elements are all equal: epsilon keeps the division finite.
    const flat = await compute([[[3, 3, 3, 3], [4]]], (ops, x) => ops.normalize(x, ops.constant(1, [], "float32"), ops.constant(0, [], "float32"), [0]));
    assert.deepEqual(flat.values, [0, 0, 0, 0]);
});

test("quantize: halfway cases to the even code, saturation, NaN, and a scale per channel", async () => {
    const codes = async (values, scale, dtype, valueDType = "float32", scaleDType = valueDType) => {
        const result = await compute([[values, [values.length], valueDType], [scale, [scale.length], scaleDType]], (ops, x, s) => ops.quantize(x, s, dtype));
        assert.equal(result.dtype, dtype);
        return result.values;
    };
    assert.deepEqual(await codes([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49999997, -0, 1000, -1000, NaN, Infinity, -Infinity], [1], "int8"),
        [0, 2, 2, 0, -2, -2, 0, 0, 127, -128, 0, 127, -128]);
    // int4 saturates at -8 and 7 (7.5 rounds to 8 first); unsigned codes at 0.
    assert.deepEqual(await codes([10, -10, 7.5, -8.5, 6.5, 3.25], [1], "int4"), [7, -8, 7, -8, 6, 3]);
    assert.deepEqual(await codes([-3, 254.5, 255.5, 1e9], [1], "uint8"), [0, 254, 255, 255]);
    assert.deepEqual(await codes([2 ** 40, -(2 ** 40), 3], [1], "int32"), [2147483647, -2147483648, 3]);
    // A scale per channel: [1, 1] over 0.5 is 2, over 2 a tie at 0.5; [3, -3], 6 and a tie at -1.5.
    const perChannel = await compute([[[1, 1, 3, -3], [2, 2]], [[0.5, 2], [2]]], (ops, x, s) => ops.quantize(x, s, "int8"));
    assert.deepEqual(perChannel.values, [2, 0, 6, -2]);
    // The quotient is calculated as float32 calculates it, which lands on a halfway point here:
    // 3.680339813232422 / 1.4721359014511108 is 2.50000004 exactly, 2.5 in float32, so the code
    // is 2, not 3.
    assert.deepEqual(await codes([3.680339813232422], [1.4721359014511108], "int8"), [2]);
    assert.deepEqual(await codes([3.680339813232422], [1.4721359014511108], "int8", "float64"), [3]);
    // And float16 operands as float16 does: 4.046875 / 1.6181640625 is 2.5009 exactly, 2.5 in
    // float16, but not in float32.
    assert.deepEqual(await codes([4.046875], [1.6181640625], "int8", "float16"), [2]);
    assert.deepEqual(await codes([4.046875], [1.6181640625], "int8", "float16", "float32"), [3]);
});

test("dequantize and quantizedMatmul: the values the codes stand for, and their products", async () => {
    const values = await compute([[[-128, 0, 5, 127], [2, 2], "int8"], [[0.5, -2], [2]]], (ops, c, s) => ops.dequantize(c, s));
    assert.equal(values.dtype, "float32");
    assert.deepEqual(values.values, [-64, -0, 2.5, -254]);
    // [[1, 2], [3, 4]] times [[5, 6], [7, -8]] is [[19, -10], [43, -14]]; times the rows' scales
    // [0.5, 2], then the columns' [1, 0.25].
    const a = [[1, 2, 3, 4], [2, 2], "int8"];
    const b = [[5, 6, 7, -8], [2, 2], "int4"];
    const product = await compute([a, [[0.5, 2], [2, 1]], b, [[1, 0.25], [2]]], (ops, x, rows, y, columns) => ops.quantizedMatmul(x, rows, y, columns));
    assert.equal(product.dtype, "float32");
    assert.deepEqual(product.values, [9.5, -1.25, 86, -7]);
    // The sums are int32 and wrap as int32 does: 2^30 * 2 + 2^30 * 2 is 2^32, which is 0.
    const wrapped = await compute([[[2 ** 30, 2 ** 30], [1, 2], "int32"], [[2, 2], [2, 1], "int32"]], (ops, x, y) => ops.quantizedMatmul(x, ops.constant(1, []), y, ops.constant(1, [])));
    assert.deepEqual(wrapped.values, [0]);
});

test("dequantizedMatmul and dequantizedDense: products of the values the codes stand for", async () => {
    // Codes [[1, -2], [3, 4]] times the columns' scales [0.5, 2] stand for [[0.5, -4], [1.5, 8]].
    const codes = [[1, -2, 3, 4], [2, 2], "int8"];
    const x = [[1, 2, -1, 0.5], [2, 2]];
    const product = await compute([x, codes, [[0.5, 2], [2]]], (ops, a, c, s) => ops.dequantizedMatmul(a, c, s));
    assert.deepEqual(product.values, [3.5, 12, 0.25, 8]);
    const layer = await compute([x, codes, [[0.5, 2], [2]], [[-1, -20], [2]]], (ops, a, c, s, b) => ops.dequantizedDense(a, c, s, b, "relu"));
    assert.deepEqual(layer.values, [2.5, 0, 0, 0]);
});

test("fakeQuantize: the values of a quantized export, channel by channel", async () => {
    // int4, a scale per column. Column 0: the largest magnitude is 7, so the scale is 1, and
    // -3.5 and 0.5 are ties, to the even codes. Column 1: 3.5 over 7, a scale of 0.5; -1.25,
    // 0.75 and 0.25 are the codes -2.5, 1.5 and 0.5, ties to -2, 2 and 0. Column 2 holds an
    // infinity: its scale is 1, NaN gives 0, and the others saturate at -8 and 7. Column 3 is
    // zeros: its scale is 1.
    const x = [
        7, 3.5, NaN, 0,
        -3.5, -1.25, -14, -0,
        1.75, 0.75, 3, 0,
        0.5, 0.25, Infinity, 0
    ];
    const hand = await compute([[x, [4, 4]]], (ops, value) => ops.fakeQuantize(value, "int4"));
    assert.equal(hand.dtype, "float32");
    assert.deepEqual(hand.values, [7, 3.5, 0, 0, -4, -1, -8, 0, 2, 1, 3, 0, 0, 0, 7, 0]);

    // What quantizeValues() and a dequantize give, bit for bit, in each float and code width;
    // the scale divides as the values' dtype does.
    const random = new Random(5);
    const values = Array.from({ "length": 24 }, (_, index) => (index === 5 ? NaN : (random.uniform() - 0.5) * 2 ** (index % 7)));
    for (const [dtype, valueDType] of [["int8", "float32"], ["int4", "float32"], ["int8", "float64"], ["int4", "float16"]]) {
        const { array } = getDType(valueDType);
        const result = await compute([[values, [2, 3, 4], valueDType]], (ops, value) => ops.fakeQuantize(value, dtype));
        assert.equal(result.dtype, valueDType);
        const { codes, scale } = quantizeValues(array.from(values), [2, 3, 4], valueDType, dtype);
        assert.deepEqual(result.values, Array.from(array.from(codes, (code, index) => code * scale[index % 4])), `${dtype} of ${valueDType}`);
    }
});

test("dense and conv2dBias: the product, plus the bias, then the activation", async () => {
    const x = [[1, -2, 3, 0.5], [2, 2]];
    const kernel = [[1, 2, 3, -4], [2, 2]];
    const bias = [[-10, 1], [2]];
    // x * kernel = [[-5, 10], [4.5, 4]]; plus the bias: [[-15, 11], [-5.5, 5]].
    assert.deepEqual((await compute([x, kernel, bias], (ops, a, k, b) => ops.dense(a, k, b))).values, [-15, 11, -5.5, 5]);
    assert.deepEqual((await compute([x, kernel, bias], (ops, a, k, b) => ops.dense(a, k, b, "relu"))).values, [0, 11, 0, 5]);
    // A 1 x 1 convolution is a matrix product per pixel.
    const image = [[1, -2, 3, 0.5], [1, 1, 2, 2]];
    const filters = [[1, 2, 3, -4], [1, 1, 2, 2]];
    assert.deepEqual((await compute([image, filters, bias], (ops, a, k, b) => ops.conv2dBias(a, k, b, [1, 1], "valid", "relu"))).values, [0, 11, 0, 5]);
});

test("sigmoid, softmax and logSoftmax calculate integers and bools as float32", async () => {
    // In uint8, -|x| would wrap to 256 - x, and x - max to 256 + x - max.
    const sigmoid = await compute([[[0, 1, 2, 255], [4], "uint8"]], (ops, x) => ops.sigmoid(x));
    assert.equal(sigmoid.dtype, "float32");
    assertClose(sigmoid.values, [0.5, 1 / (1 + Math.exp(-1)), 1 / (1 + Math.exp(-2)), 1]);
    assertClose((await compute([[[0, 3, 4294967295], [3], "uint32"]], (ops, x) => ops.sigmoid(x))).values, [0.5, 1 / (1 + Math.exp(-3)), 1]);
    assertClose((await compute([[[0, 1], [2], "bool"]], (ops, x) => ops.sigmoid(x))).values, [0.5, 1 / (1 + Math.exp(-1))]);
    const softmax = await compute([[[0, 100, 120, 3, 2, 1], [2, 3], "uint8"]], (ops, x) => ops.softmax(x));
    assert.equal(softmax.dtype, "float32");
    const sum = Math.exp(2) + Math.E + 1;
    assertClose(softmax.values, [0, Math.exp(-20), 1, Math.exp(2) / sum, Math.E / sum, 1 / sum]);
    assert.deepEqual((await compute([[[0, 100, 120], [3], "uint8"]], (ops, x) => ops.logSoftmax(x))).values, [-120, -20, 0]);
    // Scores further apart than int8 holds: 100 - (-100).
    assert.deepEqual((await compute([[[-100, 100], [2], "int8"]], (ops, x) => ops.softmax(x))).values, [0, 1]);
    assert.deepEqual((await compute([[[-100, 100], [2], "int8"]], (ops, x) => ops.logSoftmax(x))).values, [-200, 0]);
    assertClose((await compute([[[0, 1], [2], "bool"]], (ops, x) => ops.softmax(x))).values, [1 / (1 + Math.E), Math.E / (1 + Math.E)]);
});

test("reduceMaxGrad: the largest elements share the gradient, whatever its dtype", async () => {
    const x = [[3, 7, 7, 1, 5, 2], [2, 3]];
    const shares = (dtype, g = [6, 3]) => compute([x, [g, [2], dtype]], (ops, values, gradient) => ops.reduceMaxGrad(values, ops.reduceMax(values, [1]), gradient, [1]));
    for (const [dtype, result] of [["float32", "float32"], ["float64", "float64"], ["int32", "float32"], ["uint8", "float32"], ["fp8_e4m3", "fp8_e4m3"]]) {
        const { values, dtype: found } = await shares(dtype);
        assert.equal(found, result, dtype);
        assert.deepEqual(values, [0, 3, 3, 0, 3, 0], dtype);
    }
    assert.deepEqual((await shares("bool", [1, 0])).values, [0, 0.5, 0.5, 0, 0, 0]);
    // Rounded to the packed dtype once: 1 / 3 is 0.3125 or 0.34375 in fp8_e4m3.
    const thirds = await compute([[[2, 2, 2], [3]], [[1], [], "fp8_e4m3"]], (ops, values, gradient) => ops.reduceMaxGrad(values, ops.reduceMax(values), gradient));
    assert.deepEqual(thirds.values, new Array(3).fill(0.34375));
});

test("attentionDropout: the weights dropout keeps, scaled by 1 / (1 - rate), times the values; and its gradients", async () => {
    // One step, four positions, one head, keys and values of one number, in float64.
    const [q, k, v, g] = [0.5, [1, -1, 2, 0], [3, 5, -2, 4], 0.5];
    const sequences = [[[q], [1, 1, 1, 1], "float64"], [k, [1, 4, 1, 1], "float64"], [v, [1, 4, 1, 1], "float64"], [[3], [], "uint32"]];
    const [rate, seed, stream] = [0.5, 9, "dropout"];
    // The draws: one for each weight, [batch, heads, steps, positions], as randomUniform's.
    const draws = (await compute([[[3], [], "uint32"]], (ops, step) => ops.randomUniform(step, [1, 1, 1, 4], seed, stream))).values;
    assert.ok(draws.some((u) => u < rate) && draws.some((u) => u >= rate), `${draws}`);
    const exps = k.map((key) => Math.exp(q * key - q * 2));
    const w = exps.map((each) => each / exps.reduce((a, b) => a + b));
    const kept = w.map((weight, j) => (draws[j] < rate ? 0 : weight / (1 - rate)));
    const output = kept.reduce((sum, weight, j) => sum + weight * v[j], 0);
    const result = await compute(sequences, (ops, query, key, value, step) => ops.attentionDropout(query, key, value, null, step, false, rate, seed, stream));
    assertClose(result.values, [output]);
    // A score's gradient is w (d - g o), d being g v where the pair is kept, scaled, and 0 where
    // it is dropped; the value's gradient is the kept weight times g.
    const all = await compute([...sequences, [[g], [1, 1, 1, 1], "float64"]], (ops, query, key, value, step, gradient) => {
        const made = ops.attentionDropout(query, key, value, null, step, false, rate, seed, stream);
        return ops.attentionDropoutGrad(query, key, value, ops.constant(1, [], "bool"), step, made, gradient, false, rate, seed, stream);
    });
    const scores = w.map((weight, j) => weight * ((draws[j] < rate ? 0 : (g * v[j]) / (1 - rate)) - g * output));
    assertClose(all.values, [scores.reduce((sum, score, j) => sum + score * k[j], 0), ...scores.map((score) => score * q), ...kept.map((weight) => weight * g)]);
    // A rate of 0 keeps every weight: attention's result.
    const none = await compute(sequences, (ops, query, key, value, step) => ops.attentionDropout(query, key, value, null, step, false, 0, seed, stream));
    assertClose(none.values, [w.reduce((sum, weight, j) => sum + weight * v[j], 0)]);
});

test("attentionGrad: the three gradients of a sample, flattened one after the other; nothing for an empty batch", async () => {
    // One step, two positions, one head, keys and values of one number: weights w = softmax(q k).
    const [q, k, v, g] = [2, [1, -1], [3, 5], 0.5];
    const all = await compute([[[q], [1, 1, 1, 1]], [k, [1, 2, 1, 1]], [v, [1, 2, 1, 1]], [[g], [1, 1, 1, 1]]], (ops, query, key, value, gradient) => {
        const mask = ops.constant(1, [], "bool");
        return ops.attentionGrad(query, key, value, mask, ops.attention(query, key, value, mask), gradient);
    });
    assert.deepEqual(all.shape, [1, 5]);
    const w = [1 / (1 + Math.exp(-4)), 1 / (1 + Math.exp(4))];
    const output = w[0] * v[0] + w[1] * v[1];
    // A score's gradient is w (g v - g o); the query's is their sum times the keys.
    const scores = w.map((weight, index) => weight * (g * v[index] - g * output));
    assertClose(all.values, [scores[0] * k[0] + scores[1] * k[1], scores[0] * q, scores[1] * q, w[0] * g, w[1] * g]);
    const none = await compute([[[], [0, 1, 1, 1]], [[], [0, 2, 1, 1]], [[], [0, 2, 1, 1]], [[], [0, 1, 1, 1]]], (ops, query, key, value, gradient) => {
        const mask = ops.constant(1, [], "bool");
        return ops.attentionGrad(query, key, value, mask, ops.attention(query, key, value, mask), gradient);
    });
    assert.deepEqual(none.shape, [0, 5]);
    assert.deepEqual(none.values, []);
});

// An op of a whole sequence (lstm, gru) on the input's part of every gate `x` [batch, steps,
// width] in float64, and what the float64 reference makes of it (an identity kernel and no bias
// of the input, so that x is that part): the outputs by step and the states after the last read.
async function sequenceAndReference(cell, { batch, steps, units, reverse = false, mask = null }) {
    const width = (cell === "lstm" ? 4 : 3) * units;
    const x = numbers(batch * steps * width, 3, 1);
    const recurrent = numbers(units * width, 4);
    const recurrentBias = numbers(width, 5);
    const inputs = [[x, [batch, steps, width], "float64"], [recurrent, [units, width], "float64"], ...(cell === "gru" ? [[recurrentBias, [width], "float64"]] : [])];
    const result = await compute([...inputs, ...(mask === null ? [] : [[mask, [batch, steps], "bool"]])], (ops, projected, kernel, ...rest) => (cell === "lstm"
        ? ops.lstm(projected, kernel, rest[0] ?? null, reverse)
        : ops.gru(projected, kernel, rest[0], rest[1] ?? null, reverse)));
    const identity = Array.from({ "length": width * width }, (_, index) => (Math.floor(index / width) === index % width ? 1 : 0));
    const bias = cell === "gru" ? [...new Array(width).fill(0), ...recurrentBias] : null;
    const expected = referenceRecurrent(cell, x, [batch, steps, width], units, { "kernel": identity, recurrent, bias, "goBackwards": reverse, mask });
    return { result, expected };
}

test("lstm and gru: the states after every step, by step whichever way they read, a masked step keeping those before", async () => {
    const [batch, steps, units] = [2, 4, 3];
    // The second sample's first and last steps masked, the first's second.
    const mask = [1, 0, 1, 1, 0, 1, 1, 0];
    for (const cell of ["lstm", "gru"]) {
        const count = cell === "lstm" ? 2 : 1;
        for (const reverse of [false, true]) {
            for (const masked of [null, mask]) {
                const { result, expected } = await sequenceAndReference(cell, { batch, steps, units, reverse, "mask": masked });
                assert.deepEqual([result.shape, result.dtype], [[batch, steps, count * units], "float64"]);
                const at = (sample, step, state) => result.values.slice(((sample * steps + step) * count + state) * units, ((sample * steps + step) * count + state + 1) * units);
                expected.forEach(({ outputs, states }, sample) => {
                    // The reference's outputs are in the order read; the op's by step.
                    const byStep = reverse ? [...outputs].reverse() : outputs;
                    byStep.forEach((values, step) => assertClose(at(sample, step, 0), values, 1e-12));
                    states.forEach((values, state) => assertClose(at(sample, reverse ? 0 : steps - 1, state), values, 1e-12));
                });
            }
        }
    }
});

test("lstm and gru: of one step, of one sample, and zeros wherever a mask of one bool is false", async () => {
    for (const cell of ["lstm", "gru"]) {
        for (const [batch, steps] of [[1, 1], [3, 1], [1, 6]]) {
            const { result, expected } = await sequenceAndReference(cell, { batch, steps, "units": 2 });
            assertClose(result.values.filter((_, index) => cell === "gru" || Math.floor(index / 2) % 2 === 0), expected.flatMap(({ outputs }) => outputs.flat()), 1e-12);
        }
        const width = cell === "lstm" ? 8 : 6;
        const none = await compute([[numbers(2 * 3 * width, 6, 1), [2, 3, width]], [numbers(2 * width, 7), [2, width]], ...(cell === "gru" ? [[numbers(width, 8), [width]]] : [])], (ops, projected, kernel, bias) => {
            const off = ops.constant(0, [], "bool");
            return cell === "lstm" ? ops.lstm(projected, kernel, off) : ops.gru(projected, kernel, bias, off);
        });
        assert.deepEqual(none.values, new Array(2 * 3 * (cell === "lstm" ? 4 : 2)).fill(0), cell);
    }
});

test("lstmGrad and gruGrad: the gradients of every gate's sum, by hand for a step; a GRU's of the state's part after them", async () => {
    const sigmoid = (value) => 1 / (1 + Math.exp(-value));
    // An LSTM of one unit, one step: no state before, so no forget gate.
    const p = [0.3, -0.7, 0.9, 0.2];
    const [dh, dc] = [0.5, -1.5];
    const lstm = await compute([[p, [1, 1, 4], "float64"], [[0.1, 0.2, 0.3, 0.4], [1, 4], "float64"], [[dh, dc], [1, 1, 2], "float64"]], (ops, projected, kernel, gradient) => {
        const all = ops.constant(1, [], "bool");
        return ops.lstmGrad(projected, kernel, all, ops.lstm(projected, kernel, all), gradient);
    });
    const [i, g, o] = [sigmoid(p[0]), Math.tanh(p[2]), sigmoid(p[3])];
    const c = i * g;
    const total = dc + dh * o * (1 - Math.tanh(c) ** 2);
    assert.deepEqual([lstm.shape, lstm.dtype], [[1, 1, 4], "float64"]);
    assertClose(lstm.values, [total * g * i * (1 - i), 0, total * i * (1 - g * g), dh * Math.tanh(c) * o * (1 - o)], 1e-12);
    // A GRU of one unit, one step: the state's part of every gate is the recurrent bias.
    const q = [0.4, -0.2, 0.6];
    const b = [0.1, -0.3, 0.8];
    const gru = await compute([[q, [1, 1, 3], "float64"], [[0.5, -0.5, 0.25], [1, 3], "float64"], [b, [3], "float64"], [[dh], [1, 1, 1], "float64"]], (ops, projected, kernel, bias, gradient) => {
        const all = ops.constant(1, [], "bool");
        return ops.gruGrad(projected, kernel, bias, all, ops.gru(projected, kernel, bias, all), gradient);
    });
    const [z, r] = [sigmoid(q[0] + b[0]), sigmoid(q[1] + b[1])];
    const n = Math.tanh(q[2] + r * b[2]);
    const [dz, dn] = [-dh * n, dh * (1 - z)];
    const candidate = dn * (1 - n * n);
    const reset = candidate * b[2] * r * (1 - r);
    assert.deepEqual(gru.shape, [1, 1, 6]);
    assertClose(gru.values, [dz * z * (1 - z), reset, candidate, dz * z * (1 - z), reset, candidate * r], 1e-12);
});
