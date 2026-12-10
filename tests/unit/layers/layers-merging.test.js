// The reshaping and merging layers: Reshape, Permute and RepeatVector; Subtract, Multiply,
// Average, Maximum, Minimum and Dot. Their shapes and values, and what they refuse.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { chain, joined, predict } from "../../helpers/layer-models.js";

const { Reshape, Permute, RepeatVector, Subtract, Multiply, Average, Maximum, Minimum, Dot } = gw.layers;
const count = (length, from = 0) => Array.from({ length }, (_, index) => index + from);

test("Reshape gives each sample a new shape with the same values, working out a -1", async () => {
    const values = count(24);
    const model = await chain([12], new Reshape({ "targetShape": [3, -1] }));
    assert.deepEqual(await predict(model, [values, [2, 12]]), { "shape": [2, 3, 4], "dtype": "float32", values });
    await model.dispose();
    const grid = await chain([2, 6], new Reshape({ "targetShape": [3, 2, 2] }));
    assert.deepEqual((await predict(grid, [values, [2, 2, 6]])).shape, [2, 3, 2, 2]);
    await grid.dispose();
    for (const targetShape of [[3, -1, -1], [0, 4], [2.5], [-2, 6], "12", undefined]) {
        assert.throws(() => new Reshape({ targetShape }), /"targetShape" must be an array of positive integers, one of which may be -1/);
    }
    await assert.rejects(chain([12], new Reshape({ "targetShape": [5, -1] })), /cannot give a sample of shape \[12\] \(12 values\) the shape \[5, -1\]/);
    await assert.rejects(chain([12], new Reshape({ "targetShape": [5, 2] })), /\(12 values\) the shape \[5, 2\]/);
});

test("Permute puts the axes of each sample in another order, counting the batch as axis 0", async () => {
    const swap = await chain([2, 3], new Permute({ "dims": [2, 1] }));
    assert.deepEqual(await predict(swap, [count(6), [1, 2, 3]]), { "shape": [1, 3, 2], "dtype": "float32", "values": [0, 3, 1, 4, 2, 5] });
    await swap.dispose();
    // [2, 3, 4] to [4, 2, 3]: out[k][i][j] = in[i][j][k], for each of two samples.
    const turn = await chain([2, 3, 4], new Permute({ "dims": [3, 1, 2] }));
    const values = count(48);
    const expected = [0, 1].flatMap((sample) => count(4).flatMap((k) => count(2).flatMap((i) => count(3).map((j) => values[sample * 24 + i * 12 + j * 4 + k]))));
    assert.deepEqual(await predict(turn, [values, [2, 2, 3, 4]]), { "shape": [2, 4, 2, 3], "dtype": "float32", "values": expected });
    await turn.dispose();
    for (const dims of [[0, 1], [1, 1], [1, 3], [], [2, 1.5], 1]) {
        assert.throws(() => new Permute({ dims }), /"dims" must hold each of the axes 1 to n once/);
    }
    await assert.rejects(chain([2, 3], new Permute({ "dims": [1, 3, 2] })), /orders 3 axes, but its input \[batch, 2, 3\] has 2 besides the batch/);
});

test("RepeatVector repeats each sample's vector into a sequence", async () => {
    const model = await chain([3], new RepeatVector({ "n": 2 }));
    assert.deepEqual(await predict(model, [[1, 2, 3, 4, 5, 6], [2, 3]]), { "shape": [2, 2, 3], "dtype": "float32", "values": [1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6] });
    await model.dispose();
    for (const n of [0, 1.5, "2", undefined]) {
        assert.throws(() => new RepeatVector({ n }), /"n" must be a positive integer/);
    }
    await assert.rejects(chain([3, 4], new RepeatVector({ "n": 2 })), /repeats vectors, \[batch, features\], but got \[batch, 3, 4\]/);
});

test("Subtract, Multiply, Maximum and Minimum, element by element, broadcasting, NaN kept", async () => {
    const a = [[5, 7, NaN, -2], [1, 4]];
    const b = [[1, 9, 3, -2], [1, 4]];
    const c = [[2, 0.5, 1, 3], [1, 4]];
    const two = async (Type, expected) => {
        const model = await joined([[4], [4]], (x, y) => new Type().connect(x, y));
        assert.deepEqual((await predict(model, a, b)).values, expected, Type.name);
        await model.dispose();
    };
    await two(Subtract, [4, -2, NaN, 0]);
    await two(Maximum, [5, 9, NaN, -2]);
    await two(Minimum, [1, 7, NaN, -2]);
    const three = async (Type, expected) => {
        const model = await joined([[4], [4], [4]], (x, y, z) => new Type().connect(x, y, z));
        assert.deepEqual((await predict(model, a, b, c)).values, expected, Type.name);
        await model.dispose();
    };
    await three(Multiply, [10, 31.5, NaN, 12]);
    await three(Maximum, [5, 9, NaN, 3]);
    await three(Minimum, [1, 0.5, NaN, -2]);
    // A gate of one value per row, [3, 1], multiplies rows of [3, 2].
    const gate = await joined([[3, 2], [3, 1]], (x, y) => new Multiply().connect(x, y));
    assert.deepEqual(await predict(gate, [count(6, 1), [1, 3, 2]], [[1, 0, -1], [1, 3, 1]]), { "shape": [1, 3, 2], "dtype": "float32", "values": [1, 2, 0, 0, -5, -6] });
    await gate.dispose();
});

test("Average: the mean of two or more inputs, a float32 for integers", async () => {
    const floats = await joined([[3], [3], [3]], (x, y, z) => new Average().connect(x, y, z));
    assertClose((await predict(floats, [[1, 2, 3], [1, 3]], [[4, 5, 6], [1, 3]], [[1, -1, 0], [1, 3]])).values, [2, 2, 3]);
    await floats.dispose();
    const ints = await joined([[2], [2]], (x, y) => new Average().connect(x, y), ["int32", "int32"]);
    assert.deepEqual(await predict(ints, [[1, 2], [1, 2], "int32"], [[2, 2], [1, 2], "int32"]), { "shape": [1, 2], "dtype": "float32", "values": [1.5, 2] });
    await ints.dispose();
    // Each integer is cast before the sum: in uint8, 200 + 100 would wrap to 44 (Keras gives 22).
    for (const [dtype, a, b, mean] of [["uint8", 200, 100, 150], ["int8", 100, 100, 100], ["bool", 1, 1, 1]]) {
        const narrow = await joined([[1], [1]], (x, y) => new Average().connect(x, y), [dtype, dtype]);
        assert.deepEqual(await predict(narrow, [[a], [1, 1], dtype], [[b], [1, 1], dtype]), { "shape": [1, 1], "dtype": "float32", "values": [mean] });
        await narrow.dispose();
    }
});

test("the merging layers refuse a number of inputs they cannot take", async () => {
    const make = (shapes, layer) => joined(shapes, (...inputs) => layer.connect(...inputs));
    await assert.rejects(make([[2], [2], [2]], new Subtract()), /takes 2 input\(s\), but 3 are connected to it/);
    await assert.rejects(make([[2]], new Dot({ "axes": 1 })), /takes 2 input\(s\), but 1 are connected to it/);
    await assert.rejects(make([[2]], new Multiply()), /multiplies two or more inputs, but 1 is connected to it/);
    await assert.rejects(make([[2]], new Average()), /averages two or more inputs, but 1 is connected to it/);
    await assert.rejects(make([[2]], new Maximum()), /compares two or more inputs, but 1 is connected to it/);
    await assert.rejects(make([[2]], new Minimum()), /compares two or more inputs, but 1 is connected to it/);
});

test("Dot: the dot product of two inputs along an axis of each, per sample", async () => {
    const vectors = await joined([[3], [3]], (x, y) => new Dot({ "axes": 1 }).connect(x, y));
    assert.deepEqual(await predict(vectors, [[1, 2, 3, 1, 0, 0], [2, 3]], [[4, 5, 6, 0, 1, 0], [2, 3]]), { "shape": [2, 1], "dtype": "float32", "values": [32, 0] });
    await vectors.dispose();

    // [2, 3] by [3, 2] along axes [2, 1]: a product of matrices per sample. Then [3, 2] by [3, 4]
    // along their first axes, A transposed times B, and the same with axes counted from the end.
    const a = count(6, 1);
    const b = [1, 0, -1, 2, 0.5, 1];
    const matrices = await joined([[2, 3], [3, 2]], (x, y) => new Dot({ "axes": [2, 1] }).connect(x, y));
    const product = count(2).flatMap((i) => count(2).map((k) => count(3).reduce((sum, j) => sum + a[i * 3 + j] * b[j * 2 + k], 0)));
    assert.deepEqual(await predict(matrices, [a, [1, 2, 3]], [b, [1, 3, 2]]), { "shape": [1, 2, 2], "dtype": "float32", "values": product });
    await matrices.dispose();
    const c = count(12, -5);
    const transposed = count(2).flatMap((i) => count(4).map((k) => count(3).reduce((sum, j) => sum + b[j * 2 + i] * c[j * 4 + k], 0)));
    for (const axes of [1, [-2, -2]]) {
        const firsts = await joined([[3, 2], [3, 4]], (x, y) => new Dot({ axes }).connect(x, y));
        assert.deepEqual(await predict(firsts, [b, [1, 3, 2]], [c, [1, 3, 4]]), { "shape": [1, 2, 4], "dtype": "float32", "values": transposed });
        await firsts.dispose();
    }
});

test("Dot with normalize gives cosines, and zeros stay zeros", async () => {
    const model = await joined([[2], [2]], (x, y) => new Dot({ "axes": -1, "normalize": true }).connect(x, y));
    const { values } = await predict(model, [[3, 4, 0, 0, 1, 0], [3, 2]], [[4, 3, 1, 0, -2, 0], [3, 2]]);
    assertClose(values, [24 / 25, 0, -1]);
    // A length below 1e-7 is divided by 1e-7, as Keras's Dot does: [3e-9, 4e-9] with itself gives
    // (5e-9 · 1e7)², which Keras 3.16 gives too, not a cosine of 1.
    assertClose((await predict(model, [[3e-9, 4e-9], [1, 2]], [[3e-9, 4e-9], [1, 2]])).values, [0.0025], 1e-6);
    await model.dispose();
});

test("Dot refuses axes it cannot use and axes of different sizes", async () => {
    for (const axes of ["1", [1], [1, 2, 3], 1.5, undefined]) {
        assert.throws(() => new Dot({ axes }), /"axes" must be an integer, or an array of two/);
    }
    const make = (shapes, options) => joined(shapes, (x, y) => new Dot(options).connect(x, y));
    await assert.rejects(make([[3], [3]], { "axes": 0 }), /"axes" cannot be the batch dimension/);
    await assert.rejects(make([[3], [4]], { "axes": 1 }), /multiplies axis 1 of \[batch, 3\] by axis 1 of \[batch, 4\], which differ in size/);
});

test("the reshaping and merging layers name themselves after their type", () => {
    const layers = [
        [new Reshape({ "targetShape": [2] }), "reshape"], [new Permute({ "dims": [1] }), "permute"], [new RepeatVector({ "n": 2 }), "repeatVector"],
        [new Subtract(), "subtract"], [new Multiply(), "multiply"], [new Average(), "average"], [new Maximum(), "maximum"], [new Minimum(), "minimum"],
        [new Dot({ "axes": 1 }), "dot"]
    ];
    for (const [layer, type] of layers) {
        assert.match(layer.name, new RegExp(`^${type}_\\d+$`));
    }
});
