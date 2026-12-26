// Checks every gradient rule against numerical differences.

import assert from "node:assert/strict";
import { test } from "node:test";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import {
    BinaryCrossEntropy, BinaryFocalCrossEntropy, CategoricalHinge, CosineSimilarity, Dice, Hinge, Huber, KLDivergence, LogCosh, MeanAbsoluteError,
    MeanAbsolutePercentageError, MeanSquaredLogarithmicError, Poisson, SoftmaxCrossEntropy, SoftmaxFocalCrossEntropy, SparseSoftmaxCrossEntropy,
    SparseSoftmaxFocalCrossEntropy, SquaredHinge, Tversky
} from "../../../src/losses/index.js";
import { defineOp, getOp, listOps } from "../../../src/ops/registry.js";
import { assertClose, evaluate, newGraph } from "../../helpers/helpers.js";

/**
 * Builds `loss = build(ops, ...inputs)` on float64 inputs, and compares the gradient from
 * autodiff with central differences for every element of every input.
 * `inputs` is a list of [values, shape, symbolicShape?]. float64 keeps the differences accurate.
 */
async function checkGradients(inputs, build, { tolerance = 1e-6 } = {}) {
    const { graph, ops } = newGraph();
    const symbols = inputs.map(([, shape, symbolic], index) => ops.input(`input${index}`, symbolic ?? shape, "float64"));
    const loss = build(ops, ...symbols);
    const grads = gradients(graph, ops, loss, symbols);

    const feedsFor = (values) => Object.fromEntries(inputs.map(([, shape], index) => [`input${index}`, [values[index], shape, "float64"]]));
    const original = inputs.map(([values]) => [...values]);
    const lossAt = async (values) => (await evaluate(graph, [loss], { "feeds": feedsFor(values) }))[0].values[0];

    for (let index = 0; index < inputs.length; index++) {
        assert.ok(grads[index], `input ${index} has no gradient`);
        assert.deepEqual(grads[index].shape, symbols[index].shape, `gradient ${index} has the input's shape`);
        assert.equal(grads[index].dtype, "float64");
        const [analytic] = await evaluate(graph, [grads[index]], { "feeds": feedsFor(original) });

        const numeric = [];
        const step = 1e-6;
        for (let element = 0; element < original[index].length; element++) {
            const up = original.map((values) => [...values]);
            const down = original.map((values) => [...values]);
            up[index][element] += step;
            down[index][element] -= step;
            numeric.push((await lossAt(up) - await lossAt(down)) / (2 * step));
        }
        assertClose(analytic.values, numeric, tolerance);
    }
}

const A = [[0.5, -1.2, 2.0, 0.7, -0.3, 1.5], [2, 3]];
const B = [[1.1, 0.4, -0.8, 2.2, 0.9, -1.6], [2, 3]];
const ROW = [[0.6, -1.4, 2.5], [3]];
const COLUMN = [[1.3, -0.7], [2, 1]];
const POSITIVE = [[0.5, 1.2, 2.0, 0.7, 3.3, 1.5], [2, 3]];

test("every op that takes inputs has a gradient rule, or a decomposition to differentiate", () => {
    for (const op of listOps()) {
        if (op.inputs.length > 0 && op.name !== "assign") {
            assert.ok(typeof getOp(op.name).grad === "function" || typeof getOp(op.name).decompose === "function", `op "${op.name}"`);
        }
    }
});

test("add, sub, mul, div", async () => {
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.add(a, b)));
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.sub(a, b), a)));
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(a, b)));
    await checkGradients([A, POSITIVE], (ops, a, b) => ops.reduceSum(ops.div(a, b)));
});

test("broadcasting: gradients are summed back to each input's shape", async () => {
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.mul(ops.add(a, row), a)));
    await checkGradients([A, COLUMN], (ops, a, column) => ops.reduceSum(ops.mul(a, column)));
    await checkGradients([ROW, COLUMN], (ops, row, column) => ops.reduceSum(ops.div(row, ops.add(ops.mul(column, column), 1))));
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(a, 3)));
    await checkGradients([[[2.5], []], A], (ops, scalar, a) => ops.reduceSum(ops.mul(scalar, a)));
});

test("neg, abs, relu, sqrt, exp, log", async () => {
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.neg(a), a)));
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.abs(a), a)));
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.relu(a), a)));
    await checkGradients([POSITIVE], (ops, a) => ops.reduceSum(ops.sqrt(a)));
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.exp(a)));
    await checkGradients([POSITIVE], (ops, a) => ops.reduceSum(ops.log(a)));
});

test("tanh, maximum and minimum", async () => {
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.tanh(a), b)));
    // Away from ties, the larger (or smaller) input takes the whole gradient; also broadcast.
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.maximum(a, b), ops.add(a, 2))));
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.minimum(a, b), ops.add(b, 2))));
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.mul(ops.maximum(a, row), a)));
    await checkGradients([COLUMN, A], (ops, column, a) => ops.reduceSum(ops.mul(ops.minimum(column, a), a)));
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.minimum(ops.maximum(a, -1), 1), a)));
});

test("pow, sin, cos, mod, erf, log1p and expm1", async () => {
    await checkGradients([POSITIVE, A], (ops, x, y) => ops.reduceSum(ops.pow(x, y)));
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.mul(ops.pow(a, 3), row)));
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.mul(ops.sin(a), ops.cos(row))));
    // Away from the multiples of the divisor, where the remainder jumps.
    await checkGradients([A, [[2.5, -1.5, 0.8], [3]]], (ops, a, row) => ops.reduceSum(ops.mul(ops.mod(a, row), a)));
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.erf(a), a)));
    await checkGradients([POSITIVE], (ops, a) => ops.reduceSum(ops.log1p(a)));
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.expm1(a), a)));
});

test("pow's gradient is 0 where x^(y-1) or log(x) is infinite: for x where y is 0, for y where x is 0", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3], "float64");
    const y = ops.input("y", [3], "float64");
    const [toX, toY] = gradients(graph, ops, ops.reduceSum(ops.pow(x, y)), [x, y]);
    const [atX, atY] = await evaluate(graph, [toX, toY], { "feeds": { "x": [[0, 0, 2], [3], "float64"], "y": [[0, 2, 0], [3], "float64"] } });
    assert.deepEqual(atX.values, [0, 0, 0]);
    assert.deepEqual(atY.values, [0, 0, Math.log(2)]);
});

test("rounding, comparisons, the logical ops and the tests pass no gradient", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const flags = ops.greater(x, 0);
    for (const made of [ops.floor(x), ops.ceil(x), ops.round(x), ops.trunc(x), ops.sign(x),
        ...[ops.equal(x, 1), ops.lessEqual(x, 1), ops.isNaN(x), ops.logicalXor(flags, ops.logicalNot(flags))].map((value) => ops.cast(value, "float32"))]) {
        assert.deepEqual(gradients(graph, ops, ops.reduceSum(made), [x]), [null], made.node.op);
    }
});

test("the composite ops are differentiated through their decompositions", async () => {
    // Away from the kinks: clip's bounds, 0 for elu and selu, -3 and 3 for hardSigmoid and hardSilu.
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.clip(a, -1, 1.8), a)));
    // reduceWidened, widened exactly (to float64): the gradients of the reductions it widens.
    for (const reduction of ["sum", "mean", "variance"]) {
        await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.reduceWidened(a, reduction, [1], true, "float64"), b)));
    }
    // classValue: the incoming gradient at each target's class (the second names none).
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.classValue(a, ops.constant([2, 5], [2], "int32")), ops.constant([1.5, -2], [2]))));
    for (const name of ["softplus", "softsign", "elu", "selu", "hardSigmoid", "hardSilu", "mish", "logSigmoid", "gelu", "geluExact", "silu", "square"]) {
        await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops[name](a), b)));
    }
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.elu(a, 0.3)));
    await checkGradients([POSITIVE], (ops, a) => ops.reduceSum(ops.add(ops.reciprocal(a), ops.rsqrt(a))));
});

test("where maximum and minimum tie, or meet NaN, each input gets half the gradient", async () => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [5], "float64");
    const b = ops.input("b", [5], "float64");
    const weights = ops.constant([1, 2, 3, 4, 5], [5], "float64");
    const loss = (op) => ops.reduceSum(ops.mul(ops[op](a, b), weights));
    const feeds = { "a": [[1, 3, 2, NaN, -0], [5], "float64"], "b": [[2, 3, 1, 1, 0], [5], "float64"] };
    for (const [op, toA, toB] of [["maximum", [0, 1, 3, 2, 2.5], [1, 1, 0, 2, 2.5]], ["minimum", [1, 1, 0, 2, 2.5], [0, 1, 3, 2, 2.5]]]) {
        const [gradientA, gradientB] = gradients(graph, ops, loss(op), [a, b]);
        const [resultA, resultB] = await evaluate(graph, [gradientA, gradientB], { feeds });
        assert.deepEqual(resultA.values, toA, op);
        assert.deepEqual(resultB.values, toB, op);
    }
});

test("select and greater", async () => {
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.select(ops.greater(a, b), ops.mul(a, a), ops.mul(b, 3))));
    // A leaky relu, with a scalar branch.
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.select(ops.greater(a, 0), a, ops.mul(a, 0.1))));
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.select(ops.greater(a, 0), row, a)));
});

test("reshape, transpose, broadcastTo", async () => {
    await checkGradients([A, [[1, 2, 3, 4, 5, 6], [3, 2]]], (ops, a, weights) => ops.reduceSum(ops.mul(ops.reshape(a, [3, 2]), weights)));
    await checkGradients([A, [[1, 2, 3, 4, 5, 6], [3, 2]]], (ops, a, weights) => ops.reduceSum(ops.mul(ops.transpose(a), weights)));
    const cube = [[1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12], [2, 3, 2]];
    const weights = [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], [2, 2, 3]];
    await checkGradients([cube, weights], (ops, x, w) => ops.reduceSum(ops.mul(ops.transpose(x, [2, 0, 1]), w)));
    await checkGradients([ROW, A], (ops, row, a) => ops.reduceSum(ops.mul(ops.broadcastTo(row, [2, 3]), a)));
});

test("matmul", async () => {
    const left = [[1, -2, 3, 0.5, 1.5, -1], [2, 3]];
    const right = [[0.2, 1, -0.4, 2, 1.2, -3], [3, 2]];
    await checkGradients([left, right], (ops, a, b) => {
        const product = ops.matmul(a, b);
        return ops.reduceSum(ops.mul(product, product));
    });
});

test("matmul of a matrix applied to the last axis, and of batches of matrices", async () => {
    const numbers = (count, seed) => Array.from({ "length": count }, (_, index) => Math.round(Math.sin(seed + index * 1.7) * 200) / 100);
    const squared = (ops, value) => ops.reduceSum(ops.mul(value, value));
    const product = (ops, a, b) => squared(ops, ops.matmul(a, b));
    const sequence = numbers(12, 1);
    const matrix = numbers(6, 2);
    // A matrix applied to the last axis: constant leading dimensions, the batch dimension first,
    // and the batch dimension in the middle (moved to the front for the gradient of the matrix).
    await checkGradients([[sequence, [2, 2, 3]], [matrix, [3, 2]]], product);
    await checkGradients([[sequence, [2, 2, 3], [BATCH, 2, 3]], [matrix, [3, 2]]], product);
    await checkGradients([[sequence, [2, 2, 3], [2, BATCH, 3]], [matrix, [3, 2]]], product);
    // The batch dimension as the inner one: [2, 3, batch] times [batch, 2].
    await checkGradients([[sequence, [2, 3, 2], [2, 3, BATCH]], [numbers(4, 3), [2, 2], [BATCH, 2]]], product);
    // Batches of products: with the batch dimension first, as rows, and as the inner one.
    await checkGradients([[sequence, [2, 2, 3], [BATCH, 2, 3]], [numbers(12, 4), [2, 3, 2], [BATCH, 3, 2]]], product);
    await checkGradients([[sequence, [2, 2, 3], [2, BATCH, 3]], [numbers(12, 5), [2, 3, 2]]], product);
    await checkGradients([[sequence, [2, 2, 3], [2, 2, BATCH]], [numbers(18, 6), [2, 3, 3], [2, BATCH, 3]]], product);
});

test("sparse softmax cross-entropy: class numbers, an ignored class, and one that names no class", async () => {
    // Two samples of three positions of four classes; class 2 is ignored, 7 names no class.
    const targets = Int32Array.from([1, 2, 0, 3, 7, 1]);
    const scores = Array.from({ "length": 24 }, (_, index) => Math.sin(index * 1.3) * 2);
    await checkGradients([[scores, [2, 3, 4]]], (ops, x) => {
        const loss = new SparseSoftmaxCrossEntropy({ "ignoreClass": 2 });
        return ops.reduceSum(loss.call(ops.constant(targets, [2, 3], "int32"), x, ops));
    });
});

test("reduceSum and reduceMean over chosen axes", async () => {
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.mul(ops.reduceSum(ops.mul(a, a), [0]), row)));
    await checkGradients([A, COLUMN], (ops, a, column) => ops.reduceSum(ops.mul(ops.reduceSum(a, [1], true), column)));
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.mul(ops.reduceMean(ops.mul(a, a), [0]), row)));
    await checkGradients([A], (ops, a) => ops.reduceMean(ops.mul(a, a)));
    await checkGradients([A], (ops, a) => ops.reduceMean(ops.reduceMean(ops.mul(a, a), [1])));
});

test("reduceMax, softmax, logSoftmax and sigmoid", async () => {
    // Away from ties, the largest element takes the whole gradient.
    await checkGradients([A, ROW], (ops, a, row) => ops.reduceSum(ops.mul(ops.reduceMax(ops.mul(a, a), [0]), row)));
    await checkGradients([A, COLUMN], (ops, a, column) => ops.reduceSum(ops.mul(ops.reduceMax(a, [1], true), column)));
    await checkGradients([A], (ops, a) => ops.reduceMax(ops.mul(a, a)));
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.softmax(a), b)));
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.softmax(a, 0), b)));
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.logSoftmax(a), b)));
    await checkGradients([A, B], (ops, a, b) => ops.reduceSum(ops.mul(ops.sigmoid(a), b)));
});

test("elements that tie for the largest share its gradient", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2, 3], "float64");
    const [gradient] = gradients(graph, ops, ops.reduceSum(ops.reduceMax(x, [1])), [x]);
    const [result] = await evaluate(graph, [gradient], { "feeds": { "x": [[1, 3, 3, 5, 2, 4], [2, 3], "float64"] } });
    assert.deepEqual(result.values, [0, 0.5, 0.5, 1, 0, 0]);
});

test("softmax and binary cross-entropy", async () => {
    const softmax = new SoftmaxCrossEntropy();
    const binary = new BinaryCrossEntropy();
    const targets = (ops, values) => ops.constant(values, [2, 3], "float64");
    // One-hot targets, and probabilities.
    await checkGradients([A], (ops, a) => ops.reduceSum(softmax.call(targets(ops, [0, 1, 0, 0.2, 0.3, 0.5]), a, ops)));
    await checkGradients([A], (ops, a) => ops.reduceSum(binary.call(targets(ops, [1, 0, 1, 0, 0.5, 1]), a, ops)));
});

test("the regression losses", async () => {
    // A - B differs from 0 everywhere, and from Huber's delta (both near and far values); POSITIVE
    // stays above MSLE's 1e-7; B holds no 0, where MAPE divides.
    const targets = (ops, values) => ops.constant(values, [2, 3], "float64");
    const of = (loss, values) => (ops, a) => ops.reduceSum(loss.call(targets(ops, values), a, ops));
    for (const loss of [new MeanAbsoluteError(), new Huber(), new Huber({ "delta": 0.5 }), new LogCosh(), new MeanAbsolutePercentageError(), new CosineSimilarity()]) {
        await checkGradients([A], of(loss, B[0]));
    }
    await checkGradients([POSITIVE], of(new MeanSquaredLogarithmicError(), B[0]));
    await checkGradients([A], of(new Poisson(), [0, 1, 4, 2, 0, 7]));
});

test("the classification and segmentation losses", async () => {
    // A's rows hold no tie (CategoricalHinge's largest), and no hinge reaches its margin exactly.
    const targets = (ops, values) => ops.constant(values, [2, 3], "float64");
    const of = (loss, values) => (ops, a) => ops.reduceSum(loss.call(targets(ops, values), a, ops));
    const oneHot = [0, 1, 0, 0, 0, 1];
    const probabilities = [0.2, 0.3, 0.5, 0, 0.6, 0.4];
    const yesNo = [1, 0, 1, 0, 0.5, 1];
    for (const [loss, values] of [
        [new SoftmaxCrossEntropy({ "labelSmoothing": 0.1 }), probabilities],
        [new BinaryCrossEntropy({ "labelSmoothing": 0.2 }), yesNo],
        [new KLDivergence(), probabilities],
        [new BinaryFocalCrossEntropy(), yesNo],
        [new BinaryFocalCrossEntropy({ "gamma": 0.5, "applyClassBalancing": true, "labelSmoothing": 0.1 }), yesNo],
        [new SoftmaxFocalCrossEntropy(), probabilities],
        [new SoftmaxFocalCrossEntropy({ "gamma": 0.5, "labelSmoothing": 0.1 }), oneHot],
        [new Hinge(), [1, 0, 1, -1, 1, 0]],
        [new SquaredHinge(), [1, 0, 1, -1, 1, 0]],
        [new CategoricalHinge(), oneHot],
        [new Dice(), yesNo],
        [new Tversky({ "alpha": 0.3, "beta": 0.7 }), yesNo]
    ]) {
        await checkGradients([A], of(loss, values));
    }
    // Class numbers: one ignored (2), and one that names no class (9).
    const scores = Array.from({ "length": 24 }, (_, index) => Math.sin(index * 1.3) * 2);
    for (const loss of [
        new SparseSoftmaxCrossEntropy({ "labelSmoothing": 0.1, "ignoreClass": 2 }),
        new SparseSoftmaxFocalCrossEntropy({ "ignoreClass": 2 }),
        new SparseSoftmaxFocalCrossEntropy({ "gamma": 0.5 })
    ]) {
        await checkGradients([[scores, [2, 3, 4]]], (ops, x) => ops.reduceSum(loss.call(ops.constant([1, 3, 0, 2, 9, 1], [2, 3], "int32"), x, ops)));
    }
});

test("the batch dimension: a dense layer with mean squared error", async () => {
    // The gradients a training step needs: with respect to weights and bias, for a batch
    // whose size is only known when the graph runs.
    const x = [[0.5, -1.2, 2.0, 0.7, -0.3, 1.5], [3, 2], [BATCH, 2]];
    const y = [[1, 0, -1], [3, 1], [BATCH, 1]];
    const kernel = [[0.3, -0.6], [2, 1]];
    const bias = [[0.1], [1]];
    await checkGradients([x, y, kernel, bias], (ops, input, target, weights, offset) => {
        const prediction = ops.relu(ops.add(ops.matmul(input, weights), offset));
        const difference = ops.sub(prediction, target);
        // Mean over the features, then over the batch.
        return ops.reduceMean(ops.reduceMean(ops.mul(difference, difference), [1]));
    });
});

test("a value used twice gets both gradients", async () => {
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.add(ops.mul(a, a), ops.exp(a))));
});

test("stopGradient blocks the gradient but passes the value", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    const through = ops.reduceSum(ops.mul(x, ops.stopGradient(x)));
    const [gradient] = gradients(graph, ops, through, [x]);
    const [value, grad] = await evaluate(graph, [through, gradient], { "feeds": { "x": [[3, 4], [2]] } });
    assert.deepEqual(value.values, [25]);
    // Only the first factor counts: d(x * c)/dx = c.
    assert.deepEqual(grad.values, [3, 4]);

    const blocked = ops.reduceSum(ops.stopGradient(x));
    assert.deepEqual(gradients(graph, ops, blocked, [x]), [null]);
});

test("no gradient flows to integers or through comparisons", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const indices = ops.input("indices", [3], "int32");
    const loss = ops.reduceSum(ops.mul(x, ops.cast(indices, "float32")));
    const [toFloats, toInts] = gradients(graph, ops, loss, [x, indices]);
    assert.ok(toFloats);
    assert.equal(toInts, null);

    const counted = ops.reduceSum(ops.cast(ops.greater(x, 0), "float32"));
    assert.deepEqual(gradients(graph, ops, counted, [x]), [null]);

    const unrelated = ops.input("unrelated", [3]);
    assert.deepEqual(gradients(graph, ops, loss, [unrelated]), [null]);
});

test("a cast to a narrow float passes the gradient straight through", async () => {
    // The straight-through estimator: quantization is ignored by the gradient.
    const { graph, ops } = newGraph();
    const weights = ops.input("weights", [3]);
    const quantized = ops.cast(ops.cast(weights, "fp4_e2m1"), "float32");
    const loss = ops.reduceSum(ops.mul(quantized, quantized));
    const [gradient] = gradients(graph, ops, loss, [weights]);
    assert.equal(gradient.dtype, "float32");
    const [value, grad] = await evaluate(graph, [quantized, gradient], { "feeds": { "weights": [[0.3, 1.2, 5], [3]] } });
    assert.deepEqual(value.values, [0.5, 1, 4]);
    // d(q^2)/dq = 2q, passed through the rounding unchanged.
    assert.deepEqual(grad.values, [1, 2, 8]);
});

test("mixed dtypes: each gradient has its input's dtype", () => {
    const { graph, ops } = newGraph();
    const single = ops.input("single", [2]);
    const double = ops.input("double", [2], "float64");
    const loss = ops.reduceSum(ops.mul(single, double));
    assert.equal(loss.dtype, "float64");
    const [toSingle, toDouble] = gradients(graph, ops, loss, [single, double]);
    assert.equal(toSingle.dtype, "float32");
    assert.equal(toDouble.dtype, "float64");
});

test("only a scalar float can be differentiated", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    assert.throws(() => gradients(graph, ops, x, [x]), /scalar float value/);
    assert.throws(() => gradients(graph, ops, ops.dim(x, 0), [x]), /scalar float value/);
});

// Numbers for a [2, 4, 4, channels] image and other small tensors, all different from each other.
const spread = (count, start) => Array.from({ "length": count }, (_, index) => Math.sin(start + index * 1.7) * 2);

test("conv2d, its transpose and its kernel gradient", async () => {
    const image = [spread(64, 1), [2, 4, 4, 2], [BATCH, 4, 4, 2]];
    const kernel = [spread(54, 2), [3, 3, 2, 3]];
    const squares = (ops, value) => ops.reduceSum(ops.mul(value, value));
    await checkGradients([image, kernel], (ops, x, k) => squares(ops, ops.conv2d(x, k)));
    await checkGradients([image, kernel], (ops, x, k) => squares(ops, ops.conv2d(x, k, [2, 2], "same")));
    await checkGradients([image, kernel], (ops, x, k) => squares(ops, ops.conv2d(x, k, [1, 2], "same")));
    // The other two are linear in each input, and their gradients are made of the three.
    const gradient = [spread(24, 3), [2, 2, 2, 3], [BATCH, 2, 2, 3]];
    await checkGradients([gradient, kernel], (ops, g, k) => squares(ops, ops.conv2dTranspose(g, k, [4, 4], [2, 2], "same")));
    await checkGradients([image, gradient], (ops, x, g) => squares(ops, ops.conv2dKernelGradient(x, g, [3, 3], [2, 2], "same")));
});

test("convolutions with dilations, groups and pads", async () => {
    const image = [spread(160, 1), [2, 5, 4, 4], [BATCH, 5, 4, 4]];
    const squares = (ops, value) => ops.reduceSum(ops.mul(value, value));
    // Two groups of 2 channels, dilated: each output channel sees its group's channels only.
    const grouped = [spread(108, 2), [3, 3, 2, 6]];
    await checkGradients([image, grouped], (ops, x, k) => squares(ops, ops.conv2d(x, k, [1, 1], "same", [2, 1], 2)));
    // Depthwise, strided and dilated, with pads of its own.
    const depthwise = [spread(16, 4), [2, 2, 1, 4]];
    await checkGradients([image, depthwise], (ops, x, k) => squares(ops, ops.conv2d(x, k, [2, 1], "valid", [2, 3], 4, [1, 2, 3, 0])));
    // The transpose and the kernel gradient of a grouped, dilated convolution with pads.
    const settings = [[2, 2], "valid", [2, 1], 2, [2, 0, 1, 1]];
    const gradient = [spread(48, 3), [2, 3, 2, 4], [BATCH, 3, 2, 4]];
    const kernel = [spread(48, 5), [2, 3, 2, 4]];
    await checkGradients([gradient, kernel], (ops, g, k) => squares(ops, ops.conv2dTranspose(g, k, [5, 4], ...settings)));
    await checkGradients([image, gradient], (ops, x, g) => squares(ops, ops.conv2dKernelGradient(x, g, [2, 3], ...settings)));
});

test("convolutions of volumes: conv3d, its transpose and its kernel gradient", async () => {
    const squares = (ops, value) => ops.reduceSum(ops.mul(value, value));
    const volume = [spread(144, 1), [2, 4, 3, 3, 2], [BATCH, 4, 3, 3, 2]];
    const kernel = [spread(48, 2), [2, 2, 2, 2, 3]];
    await checkGradients([volume, kernel], (ops, x, k) => squares(ops, ops.conv3d(x, k)));
    // Strided, padded and dilated along the depth: some depths are skipped by every tap.
    await checkGradients([volume, kernel], (ops, x, k) => squares(ops, ops.conv3d(x, k, [2, 1, 2], "same", [2, 1, 1])));
    await checkGradients([volume, kernel], (ops, x, k) => squares(ops, ops.conv3d(x, k, [3, 1, 1], "valid", [1, 1, 1], 1, [1, 2, 0, 1, 1, 0])));
    // Two groups of one channel with three outputs each, dilated across.
    const grouped = [spread(24, 4), [2, 2, 1, 1, 6]];
    await checkGradients([volume, grouped], (ops, x, k) => squares(ops, ops.conv3d(x, k, [1, 2, 1], "same", [1, 1, 2], 2)));
    // The other two are linear in each input, and their gradients are made of the three.
    const settings = [[2, 1, 2], "valid", [1, 1, 1], 1, [1, 0, 0, 1, 1, 1]];
    const gradient = [spread(72, 3), [2, 2, 3, 2, 3], [BATCH, 2, 3, 2, 3]];
    await checkGradients([gradient, kernel], (ops, g, k) => squares(ops, ops.conv3dTranspose(g, k, [4, 3, 3], ...settings)));
    await checkGradients([volume, gradient], (ops, x, g) => squares(ops, ops.conv3dKernelGradient(x, g, [2, 2, 2], ...settings)));
});

test("pooling as the layers build it: windows of their own axes, then reduced", async () => {
    const image = [spread(64, 4), [2, 4, 4, 2], [BATCH, 4, 4, 2]];
    const weights = [spread(8, 5), [2, 2, 2]];
    const windows = (ops, x) => ops.reshape(x, [BATCH, 2, 2, 2, 2, 2]);
    await checkGradients([image, weights], (ops, x, w) => ops.reduceSum(ops.mul(ops.reduceMax(windows(ops, x), [2, 4]), w)));
    await checkGradients([image, weights], (ops, x, w) => ops.reduceSum(ops.mul(ops.reduceMean(windows(ops, x), [2, 4]), w)));
    // The largest over the batch too, whose size is only known when the graph runs.
    await checkGradients([image], (ops, x) => ops.reduceSum(ops.mul(ops.reduceMax(x, [0, 2]), ops.reduceMax(x, [0, 2]))));
});

test("gather, scatterAdd, concat and slice", async () => {
    // Index 2 is picked twice, -1 names no row, and row 1 of three is never picked.
    const indices = (ops) => ops.constant([2, 0, 2, -1], [4], "int32");
    const table = [spread(6, 6), [3, 2]];
    const rows = [spread(8, 7), [4, 2]];
    const squares = (ops, value) => ops.reduceSum(ops.mul(value, value));
    await checkGradients([table, rows], (ops, x, w) => ops.reduceSum(ops.mul(ops.gather(x, indices(ops)), w)));
    await checkGradients([table], (ops, x) => squares(ops, ops.gather(x, indices(ops))));
    await checkGradients([rows], (ops, values) => squares(ops, ops.scatterAdd(indices(ops), values, 3)));
    await checkGradients([A, B], (ops, a, b) => squares(ops, ops.concat([a, ops.mul(b, b), a], 1)));
    await checkGradients([[...A, [BATCH, 3]]], (ops, a) => {
        const middle = ops.slice(a, 1, 1, 1);
        return ops.reduceSum(ops.mul(ops.concat([middle, ops.slice(a, -1, 0, 2)], -1), ops.exp(ops.slice(a, 1, 0, 3))));
    });
});

// A loss with a weight for each element of a result, so that each element's gradient differs: a
// sum of squares alone is the same for the elements in any order. (One weight for every sample.)
const weighed = (ops, value) => {
    const shape = value.shape.filter((size) => typeof size === "number");
    const weights = ops.constant(spread(shape.reduce((a, b) => a * b, 1), 11), shape, "float64");
    return ops.reduceSum(ops.mul(ops.mul(value, value), weights));
};

test("maxPool and avgPool: windows that overlap, leave gaps or a rest, with padding, in one to three dimensions", async () => {
    const sequence = [spread(28, 21), [2, 7, 2], [BATCH, 7, 2]];
    await checkGradients([sequence], (ops, x) => weighed(ops, ops.maxPool(x, [3], [2])));
    await checkGradients([sequence], (ops, x) => weighed(ops, ops.avgPool(x, [3], [1], "same")));
    const image = [spread(80, 22), [2, 5, 4, 2], [BATCH, 5, 4, 2]];
    await checkGradients([image], (ops, x) => weighed(ops, ops.maxPool(x, [3, 2], [2, 1], "same")));
    await checkGradients([image], (ops, x) => weighed(ops, ops.avgPool(x, [2, 2], [3, 3])));
    await checkGradients([image], (ops, x) => weighed(ops, ops.avgPool(x, [3, 3], [2, 2], "same")));
    const volume = [spread(72, 23), [2, 3, 4, 3, 1], [BATCH, 3, 4, 3, 1]];
    await checkGradients([volume], (ops, x) => weighed(ops, ops.maxPool(x, [2, 2, 2], [1, 2, 1], "same")));
    await checkGradients([volume], (ops, x) => weighed(ops, ops.avgPool(x, [2, 3, 2], null, "same")));
});

test("maxPool and avgPool with PyTorch's padding: pads, a last window of ceilMode, averages that count the padding", async () => {
    const sequence = [spread(28, 25), [2, 7, 2], [BATCH, 7, 2]];
    await checkGradients([sequence], (ops, x) => weighed(ops, ops.maxPool(x, [3], [2], "valid", [1, 1], true)));
    await checkGradients([sequence], (ops, x) => weighed(ops, ops.avgPool(x, [3], [2], "valid", [1, 0], true, true)));
    const image = [spread(84, 26), [2, 6, 7, 1], [BATCH, 6, 7, 1]];
    await checkGradients([image], (ops, x) => weighed(ops, ops.maxPool(x, [3, 3], [2, 2], "valid", [1, 1, 1, 1], true)));
    await checkGradients([image], (ops, x) => weighed(ops, ops.avgPool(x, [3, 3], [2, 2], "valid", [1, 1, 1, 1], true, true)));
    await checkGradients([image], (ops, x) => weighed(ops, ops.avgPool(x, [3, 2], [2, 2], "valid", [1, 2, 0, 1], false, false)));
    const volume = [spread(80, 27), [2, 4, 5, 2, 1], [BATCH, 4, 5, 2, 1]];
    await checkGradients([volume], (ops, x) => weighed(ops, ops.avgPool(x, [2, 3, 2], [2, 2, 1], "valid", [1, 0, 1, 1, 0, 1], true, true)));
});

test("resample with each filter, larger and smaller, and its transpose; resize, spaceToDepth and depthToSpace", async () => {
    const rows = [spread(42, 24), [2, 7, 3], [BATCH, 7, 3]];
    for (const method of ["linear", "cubic", "lanczos3", "lanczos5", "area", "nearest"]) {
        for (const size of [4, 11]) {
            await checkGradients([rows], (ops, x) => weighed(ops, ops.resample(x, 1, size, method)));
            await checkGradients([rows], (ops, x) => weighed(ops, ops.resample(x, 1, size, method, false, true)));
        }
    }
    // Along two axes, one of them transposed.
    await checkGradients([rows], (ops, x) => weighed(ops, ops.resample(ops.resample(x, 1, 5, "cubic"), 2, 2, "lanczos3", true, true)));
    const image = [spread(192, 25), [2, 4, 6, 4], [BATCH, 4, 6, 4]];
    await checkGradients([image], (ops, x) => weighed(ops, ops.resize(x, [7, 3], "cubic")));
    await checkGradients([image], (ops, x) => weighed(ops, ops.resize(x, [8, 12], "nearest")));
    await checkGradients([image], (ops, x) => weighed(ops, ops.spaceToDepth(x, 2)));
    await checkGradients([image], (ops, x) => weighed(ops, ops.depthToSpace(x, 2)));
});

test("indexSelect, indexAdd, flip, roll, pad, tile, repeat and stack", async () => {
    // Index 2 is picked twice, -1 names no slice, and 1 of three is picked once, as is 0.
    const indices = (ops) => ops.constant([2, 0, 2, -1, 1], [5], "int32");
    const x = [spread(12, 3), [2, 3, 2]];
    await checkGradients([x], (ops, v) => weighed(ops, ops.indexSelect(v, indices(ops), 1)));
    await checkGradients([[spread(20, 5), [2, 5, 2]]], (ops, v) => weighed(ops, ops.indexAdd(v, indices(ops), 1, 3)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.flip(v, [1, 2])));
    await checkGradients([x], (ops, v) => weighed(ops, ops.roll(v, -4, 1)));
    for (const mode of ["constant", "reflect", "replicate", "circular"]) {
        await checkGradients([x], (ops, v) => weighed(ops, ops.pad(v, [0, 0, 2, 4, 1, 0], mode, 0.5)));
    }
    await checkGradients([x], (ops, v) => weighed(ops, ops.tile(v, [1, 2, 3])));
    await checkGradients([x], (ops, v) => weighed(ops, ops.repeat(v, 3, 1)));
    await checkGradients([x, [spread(12, 7), [2, 3, 2]]], (ops, a, b) => weighed(ops, ops.stack([a, b, a], 2)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.concat(ops.split(v, [2, 1], 1).reverse(), 1)));
    // Along an axis behind the batch dimension, whose size the graph learns when it runs.
    await checkGradients([[...x, [BATCH, 3, 2]]], (ops, v) => weighed(ops, ops.flip(ops.pad(v, [0, 0, 1, 1, 0, 0], "reflect"), [1])));
});

test("takeAlong and addAlong", async () => {
    // Along axis 1 of [2, 3, 2], an index for every position: some picked twice, -1 and 3 naming none.
    const indices = (ops) => ops.constant([2, 0, 0, 0, 2, -1, 1, 1, 3, 1, 1, 0], [2, 3, 2], "int32");
    const x = [spread(12, 3), [2, 3, 2]];
    await checkGradients([x], (ops, v) => weighed(ops, ops.takeAlong(v, indices(ops), 1)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.addAlong(v, indices(ops), 1, 3)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.takeAlong(ops.addAlong(v, indices(ops), 1, 4), indices(ops), 1)));
});

test("indexMax: each slice's gradient goes to its largest value", async () => {
    // Distinct values, so that a small change keeps each largest; index 2 names two slices of the
    // five, -1 none, and every one of the three places is named.
    const indices = (ops) => ops.constant([2, 0, 2, -1, 1], [5], "int32");
    const x = [[0.3, -1.2, 2.5, 0.7, -0.4, 1.9, -2.2, 1.1, 0.05, -0.9, 2.1, -1.6, 0.6, 1.3, -0.15, 0.95, -1.4, 2.3, 0.45, -0.7], [2, 5, 2]];
    await checkGradients([x], (ops, v) => weighed(ops, ops.indexMax(v, indices(ops), 1, 3)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.indexMax(ops.reshape(v, [4, 5]), ops.constant([1, 1, 0, 1, 0], [5], "uint8"), -1, 2)));
    // A graph attention's softmax: each target's largest score subtracted before the exponentials.
    await checkGradients([x], (ops, v) => {
        const largest = ops.indexSelect(ops.indexMax(v, indices(ops), 1, 3), indices(ops), 1);
        return weighed(ops, ops.exp(ops.sub(v, largest)));
    });
});

test("sort and topK: each value's gradient goes back to the place it came from", async () => {
    // Distinct values in shuffled order, so that a small change keeps the order.
    const x = [[0.3, -1.2, 2.5, 0.7, -0.4, 1.9, -2.2, 1.1, 0.05, -0.9, 2.1, -1.6], [2, 3, 2]];
    await checkGradients([x], (ops, v) => weighed(ops, ops.sort(v, 1)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.sort(v, -1, true)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.topK(v, 2, 1)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.topK(v, 1, 0, false)));
    // Through two of them: a sort of a top k.
    await checkGradients([x], (ops, v) => weighed(ops, ops.sort(ops.topK(v, 2, 1), 1, true)));
});

test("einsum: through its decomposition, of two operands and of one, the batch dimension in each place", async () => {
    const a = [spread(24, 5), [2, 3, 4]];
    const b = [spread(40, 7), [2, 4, 5]];
    const squares = (ops, value) => ops.reduceSum(ops.mul(value, value));
    await checkGradients([a, b], (ops, x, y) => weighed(ops, ops.einsum("bij,bjk->bki", x, y)));
    await checkGradients([a, [spread(12, 3), [3, 4]]], (ops, x, y) => weighed(ops, ops.einsum("bij,ij->jb", x, y)));
    await checkGradients([a, [spread(3, 9), [3]]], (ops, x, y) => weighed(ops, ops.einsum("bij,i->bj", x, y)));
    await checkGradients([a], (ops, x) => weighed(ops, ops.einsum("bij->jb", x)));
    await checkGradients([a], (ops, x) => weighed(ops, ops.einsum("...j->j", x)));
    // The batch dimension as the columns (the operands swap places), in the sums, and in the rows.
    const samples = [spread(15, 13), [5, 3], [BATCH, 3]];
    await checkGradients([[spread(12, 11), [4, 3]], samples], (ops, w, x) => squares(ops, ops.einsum("ij,bj->ib", w, x)));
    await checkGradients([samples, [spread(10, 17), [5, 2], [BATCH, 2]]], (ops, x, y) => weighed(ops, ops.einsum("bi,bj->ij", x, y)));
    await checkGradients([[...a, [BATCH, 3, 4]], [spread(20, 19), [5, 4]]], (ops, x, y) => squares(ops, ops.einsum("bij,kj->ikb", x, y)));
});

test("cumulativeSum, logSumExp and reduceMin", async () => {
    const x = [spread(12, 3), [2, 3, 2]];
    for (const [exclusive, reverse] of [[false, false], [true, false], [false, true], [true, true]]) {
        await checkGradients([x], (ops, v) => weighed(ops, ops.cumulativeSum(v, 1, exclusive, reverse)));
    }
    await checkGradients([x], (ops, v) => weighed(ops, ops.cumulativeSum(v, 0, false, true)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.logSumExp(v, [1])));
    await checkGradients([x], (ops, v) => weighed(ops, ops.logSumExp(v, [0, 2], true)));
    await checkGradients([x], (ops, v) => weighed(ops, ops.reduceMin(v, [2])));
    // Along an axis behind the batch dimension, whose size the graph learns when it runs.
    await checkGradients([[...x, [BATCH, 3, 2]]], (ops, v) => weighed(ops, ops.cumulativeSum(ops.logSumExp(v, [2], true), 1, true)));
});

test("slices of one value along one axis that do not overlap: their gradients join into one concat", async () => {
    // [2, 7] sliced at [0, 2), [3, 5), [5, 6) and [6, 7) of axis 1: column 2 is never taken, and
    // the last slice is not used by the loss. The value is used whole as well.
    const wide = [spread(14, 21), [2, 7], [BATCH, 7]];
    const loss = (ops, a) => {
        ops.slice(a, 1, 6, 1);
        return ops.add(ops.reduceSum(ops.mul(ops.exp(ops.slice(a, 1, 0, 2)), ops.slice(a, -1, 3, 2))), ops.reduceSum(ops.mul(a, ops.slice(a, 1, 5, 1))));
    };
    await checkGradients([wide], loss);
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 7], "float64");
    const [gradient] = gradients(graph, ops, loss(ops, a), [a]);
    // The whole value's gradient, plus one concat of the slices': theirs and zeros between.
    assert.equal(gradient.node.op, "add");
    const joined = gradient.node.inputs.find((input) => input.node.op === "concat");
    assert.deepEqual(joined.node.inputs.map((input) => input.shape[1]), [2, 1, 2, 1, 1]);
    assert.equal(graph.nodes.filter((node) => node.op === "concat").length, 1);
    // Slices that overlap keep the sum of their gradients.
    await checkGradients([wide], (ops, value) => ops.reduceSum(ops.mul(ops.slice(value, 1, 0, 4), ops.slice(value, 1, 2, 4))));
    // An empty slice gives no gradient, also where it starts with the slice after it: [1, 1),
    // [1, 3) and [4, 6).
    await checkGradients([wide], (ops, value) => [ops.slice(value, 1, 1, 0), ops.slice(value, 1, 1, 2), ops.slice(value, 1, 4, 2)]
        .map((part, k) => ops.reduceSum(ops.mul(part, k + 2))).reduce((a, b) => ops.add(a, b)));
    // Slices along two axes too.
    await checkGradients([[spread(12, 22), [3, 4]]], (ops, value) => ops.add(ops.reduceSum(ops.mul(ops.slice(value, 0, 0, 2), ops.slice(value, 0, 1, 2))), ops.reduceSum(ops.exp(ops.slice(value, 1, 1, 2)))));
});

test("attention, through the ops of its gradient, with and without masks", async () => {
    // Two samples of 2 steps, 3 positions and 2 heads: keys of 2 numbers, values of 3.
    const query = [spread(16, 14), [2, 2, 2, 2], [BATCH, 2, 2, 2]];
    const key = [spread(24, 15), [2, 3, 2, 2], [BATCH, 3, 2, 2]];
    const value = [spread(36, 16), [2, 3, 2, 3], [BATCH, 3, 2, 3]];
    const weighed = (ops, result) => ops.reduceSum(ops.mul(result, ops.constant(spread(12, 17), [2, 2, 3], "float64")));
    for (const causal of [false, true]) {
        await checkGradients([query, key, value], (ops, q, k, v) => weighed(ops, ops.attention(q, k, v, null, causal)));
    }
    // A mask per step and position, which leaves the second step of every head nothing to look
    // at: that step weighs all positions alike, and its query gets no gradient.
    const mask = (ops) => ops.constant([1, 0, 1, 0, 0, 0], [1, 1, 2, 3], "bool");
    await checkGradients([query, key, value], (ops, q, k, v) => weighed(ops, ops.attention(q, k, v, mask(ops), true)));
    // Keys of 65 numbers, which attention cannot be one op of (oneOp()): through the decomposition.
    const wide = [spread(130, 18), [1, 2, 1, 65], [BATCH, 2, 1, 65]];
    const narrow = [spread(2, 19), [1, 2, 1, 1], [BATCH, 2, 1, 1]];
    await checkGradients([wide, wide, narrow], (ops, q, k, v) => ops.reduceSum(ops.mul(ops.attention(q, k, v, null, true), ops.constant([1.5, -2], [2, 1, 1], "float64"))));
});

test("attentionDropout, through the ops of its gradient, with and without masks", async () => {
    // As attention's (above), with half of the weights dropped: the draws depend on the step only,
    // so the result is smooth in the query, the key and the value.
    const query = [spread(16, 34), [2, 2, 2, 2], [BATCH, 2, 2, 2]];
    const key = [spread(24, 35), [2, 3, 2, 2], [BATCH, 3, 2, 2]];
    const value = [spread(36, 36), [2, 3, 2, 3], [BATCH, 3, 2, 3]];
    const weighed = (ops, result) => ops.reduceSum(ops.mul(result, ops.constant(spread(12, 37), [2, 2, 3], "float64")));
    const dropped = (ops, q, k, v, mask, causal) => ops.attentionDropout(q, k, v, mask, ops.constant(5, [], "uint32"), causal, 0.5, 3, "drop");
    for (const causal of [false, true]) {
        await checkGradients([query, key, value], (ops, q, k, v) => weighed(ops, dropped(ops, q, k, v, null, causal)));
    }
    const mask = (ops) => ops.constant([1, 0, 1, 0, 0, 0], [1, 1, 2, 3], "bool");
    await checkGradients([query, key, value], (ops, q, k, v) => weighed(ops, dropped(ops, q, k, v, mask(ops), true)));
    // Keys of 33 numbers: through the decomposition.
    const wide = [spread(66, 38), [1, 2, 1, 33], [BATCH, 2, 1, 33]];
    const narrow = [spread(2, 39), [1, 2, 1, 1], [BATCH, 2, 1, 1]];
    await checkGradients([wide, wide, narrow], (ops, q, k, v) => ops.reduceSum(ops.mul(dropped(ops, q, k, v, null, true), ops.constant([1.5, -2], [2, 1, 1], "float64"))));
});

test("lstm and gru, through the ops of their gradients: forwards and backwards, masked, of a batch of any size; and lstmGrad's and gruGrad's own", async () => {
    const [steps, units] = [3, 2];
    // The first sample's second step and the second's last masked.
    const mask = (ops) => ops.constant([1, 0, 1, 1, 1, 0], [2, steps], "bool");
    const all = (ops) => ops.constant(1, [], "bool");
    for (const cell of ["lstm", "gru"]) {
        const width = (cell === "lstm" ? 4 : 3) * units;
        const count = cell === "lstm" ? 2 : 1;
        const projected = (symbolic) => [spread(2 * steps * width, 30), [2, steps, width], symbolic ? [BATCH, steps, width] : undefined];
        const recurrent = [spread(units * width, 31).map((value) => value / 4), [units, width]];
        const bias = [spread(width, 32), [width]];
        const weights = spread(steps * count * units, 33);
        const weighed = (ops, result) => ops.reduceSum(ops.mul(result, ops.constant(weights, [steps, count * units], "float64")));
        const sequence = (ops, x, kernel, b, allowed, reverse) => (cell === "lstm" ? ops.lstm(x, kernel, allowed, reverse) : ops.gru(x, kernel, b, allowed, reverse));
        const inputs = (symbolic) => (cell === "lstm" ? [projected(symbolic), recurrent] : [projected(symbolic), recurrent, bias]);
        for (const reverse of [false, true]) {
            // A batch of any size, unmasked; a mask is of a batch of two.
            await checkGradients(inputs(true), (ops, x, kernel, b) => weighed(ops, sequence(ops, x, kernel, b, null, reverse)));
            await checkGradients(inputs(false), (ops, x, kernel, b) => weighed(ops, sequence(ops, x, kernel, b, mask(ops), reverse)));
        }
        // The gradients of the gradients, through lstmGrad's and gruGrad's decompositions.
        const gradient = (ops) => ops.constant(spread(2 * steps * count * units, 34), [2, steps, count * units], "float64");
        const parts = cell === "lstm" ? 1 : 2;
        await checkGradients(inputs(false), (ops, x, kernel, b) => {
            const result = sequence(ops, x, kernel, b, mask(ops), true);
            const gates = cell === "lstm" ? ops.lstmGrad(x, kernel, mask(ops), result, gradient(ops), true) : ops.gruGrad(x, kernel, b, mask(ops), result, gradient(ops), true);
            return ops.reduceSum(ops.mul(gates, ops.constant(spread(steps * parts * width, 35), [steps, parts * width], "float64")));
        });
        await checkGradients(inputs(false), (ops, x, kernel, b) => {
            const result = sequence(ops, x, kernel, b, all(ops), false);
            return ops.reduceSum(cell === "lstm" ? ops.lstmGrad(x, kernel, all(ops), result, gradient(ops)) : ops.gruGrad(x, kernel, b, all(ops), result, gradient(ops)));
        });
    }
});

test("random numbers pass no gradient: dropout's gradient is its mask", async () => {
    await checkGradients([A], (ops, a) => {
        const draws = ops.randomUniform(ops.constant(3, [], "uint32"), [2, 3], 1, "drop");
        const kept = ops.select(ops.greater(0.5, draws), 0, ops.mul(a, 2));
        return ops.reduceSum(ops.mul(kept, a));
    });
});

test("variance, normalize and normalizeGrad", async () => {
    const image = [spread(24, 8), [2, 2, 3, 2], [BATCH, 2, 3, 2]];
    const perChannel = [spread(2, 9), [2]];
    const squares = (ops, value) => ops.reduceSum(ops.mul(value, value));
    const weights = (ops) => ops.constant(spread(12, 10), [2, 3, 2], "float64");
    await checkGradients([image], (ops, x) => squares(ops, ops.variance(x, [0, 1, 2])));
    await checkGradients([image], (ops, x) => squares(ops, ops.variance(x, [3], true)));
    // As batch normalization uses it: over every axis but the channels.
    await checkGradients([image, perChannel, perChannel], (ops, x, scale, offset) => ops.reduceSum(ops.mul(ops.normalize(x, scale, offset, [0, 1, 2], 1e-3), weights(ops))));
    // As layer normalization uses it: over the features of each sample, with a scale per element.
    const perElement = [spread(6, 11), [3, 2]];
    await checkGradients([image, perElement, perElement], (ops, x, scale, offset) => ops.reduceSum(ops.mul(ops.normalize(x, scale, offset, [2, 3], 1e-3), weights(ops))));
    // normalizeWith as batch normalization gives it x's statistics, which its gradient goes
    // through as normalize's does.
    await checkGradients([image, perChannel, perChannel], (ops, x, scale, offset) => {
        const given = ops.normalizeWith(x, scale, offset, ops.reduceMean(x, [0, 1, 2]), ops.add(ops.variance(x, [0, 1, 2]), 1e-3), [0, 1, 2]);
        return ops.reduceSum(ops.mul(given, weights(ops)));
    });
    // normalizeGrad has no gradient rule: it is differentiated through its decomposition.
    await checkGradients([image, perChannel, [spread(24, 12), [2, 2, 3, 2], [BATCH, 2, 3, 2]]], (ops, x, scale, g) => {
        const mean = ops.reduceMean(x, [0, 1, 2], true);
        return squares(ops, ops.normalizeGrad(x, scale, g, mean, ops.variance(x, [0, 1, 2], true), [0, 1, 2], 1e-3));
    });
});

test("quantization: gradients reach the scales, never the codes", async () => {
    const codes = (ops) => ops.constant([3, -7, 0, 127, -128, 5], [2, 3], "int8");
    // dequantize and quantizedMatmul are differentiated through their decompositions.
    await checkGradients([[[0.5, -1.25, 2], [3]]], (ops, scale) => ops.reduceSum(ops.mul(ops.dequantize(codes(ops), scale), ops.constant(spread(6, 13), [2, 3], "float64"))));
    await checkGradients([[[0.25, 1.5], [2, 1]], [[2, -0.75], [2]]], (ops, rows, columns) => {
        const product = ops.quantizedMatmul(codes(ops), rows, ops.constant([1, -2, 3, 4, -5, 6], [3, 2], "int4"), columns);
        return ops.reduceSum(ops.mul(product, ops.constant([1, 2, -1, 0.5], [2, 2], "float64")));
    });
    // The products of a quantized weight: to x, to the scale and to the bias.
    await checkGradients([[[0.5, -1, 2, 0.25, 1.5, -0.75], [2, 3]], [[2, -0.75], [2]], [[0.1, -0.2], [2]]], (ops, x, columns, bias) => {
        const weight = ops.constant([1, -2, 3, 4, -5, 6], [3, 2], "int4");
        const layer = ops.dequantizedDense(x, weight, columns, bias, "linear");
        return ops.reduceSum(ops.mul(ops.add(layer, ops.dequantizedMatmul(x, weight, columns)), ops.constant([1, 2, -1, 0.5], [2, 2], "float64")));
    });
    // Codes are integers: nothing flows back through quantize, to x or to its scale.
    const { "graph": graph2, "ops": ops2 } = newGraph();
    const x = ops2.input("x", [3], "float64");
    const scale = ops2.input("scale", [], "float64");
    const loss = ops2.reduceSum(ops2.dequantize(ops2.quantize(x, scale, "int8"), ops2.constant(1, [], "float64")));
    assert.deepEqual(gradients(graph2, ops2, loss, [x, scale]), [null, null]);
});

test("fakeQuantize: the gradient passes straight through its rounding", async () => {
    // Its derivative is zero almost everywhere, so there is nothing to check numerically: the
    // gradient of x is the incoming one, element by element, as through a cast.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2, 3], "float64");
    const incoming = spread(6, 7);
    const loss = ops.reduceSum(ops.mul(ops.fakeQuantize(x, "int4"), ops.constant(incoming, [2, 3], "float64")));
    const [gradient] = gradients(graph, ops, loss, [x]);
    assert.equal(gradient.dtype, "float64");
    const [values] = await evaluate(graph, [gradient], { "feeds": { "x": [[0.3, -1.7, 2, 0.01, 5, -0.4], [2, 3], "float64"] } });
    assert.deepEqual(values.values, Array.from(Float64Array.from(incoming)));
});

defineOp({
    "name": "testCube",
    "inputs": ["x"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "decompose": (ops, [x]) => ops.mul(x, ops.mul(x, x))
});

test("a composite op without a gradient rule is differentiated through its decomposition", async () => {
    await checkGradients([A], (ops, a) => ops.reduceSum(ops.mul(ops.testCube(a), a)));
    // Its second derivative too: the gradient of the gradient.
    await checkGradients([A], (ops, a) => {
        const [first] = gradients(ops.testCube(a).graph, ops, ops.reduceSum(ops.testCube(a)), [a]);
        return ops.reduceSum(ops.mul(first, first));
    });
});

test("dense and conv2dBias, through their decompositions", async () => {
    const rows = [spread(12, 13), [2, 6], [BATCH, 6]];
    const kernel = [spread(24, 14), [6, 4]];
    const bias = [spread(4, 15), [4]];
    const squares = (ops, value) => ops.reduceSum(ops.mul(value, value));
    await checkGradients([rows, kernel, bias], (ops, x, k, b) => squares(ops, ops.dense(x, k, b, "relu")));
    await checkGradients([rows, kernel, bias], (ops, x, k, b) => squares(ops, ops.dense(x, k, b)));
    const image = [spread(64, 16), [2, 4, 4, 2], [BATCH, 4, 4, 2]];
    const filters = [spread(36, 17), [3, 3, 2, 2]];
    await checkGradients([image, filters, [spread(2, 18), [2]]], (ops, x, k, b) => squares(ops, ops.conv2dBias(x, k, b, [2, 2], "same", "relu")));
});

// A fixed bug: what arrived for an input through a decomposition was counted once for every
// position the input was given at, so a self-attention's gradient was three times too large.
test("a composite op differentiated through its decomposition counts a repeated input once", async () => {
    const square = [[0.5, -1.2, 2.0, 0.7], [2, 2]];
    await checkGradients([square], (ops, x) => ops.reduceSum(ops.matmulTransposed(x, x, [1, 0], null)));
    await checkGradients([square], (ops, x) => ops.reduceSum(ops.mul(ops.dense(x, x, ops.constant([0.3, -0.4], [2], "float64")), x)));
    await checkGradients([square, square], (ops, x, y) => ops.reduceSum(ops.mul(ops.testCube(x), ops.matmulTransposed(y, x, null, [1, 0]))));
    // Heads of more than 32 numbers: attention's own rule declines, and its decomposition is
    // differentiated.
    const sequence = [spread(80, 19), [1, 2, 1, 40]];
    const weights = spread(80, 20);
    const weighed = (ops, value) => ops.reduceSum(ops.mul(value, ops.constant(weights, [1, 2, 1, 40], "float64")));
    await checkGradients([sequence], (ops, x) => weighed(ops, ops.attention(x, x, x)));
    await checkGradients([sequence, sequence], (ops, x, y) => weighed(ops, ops.attention(x, y, x, null, true)));
});

// The ops that gradient rules emit, differentiated again (through their decompositions).
test("reduceMaxGrad, indexMaxGrad, maxPoolGrad, attentionGrad and attentionDropoutGrad, the gradients of gradients", async () => {
    // reduceMaxGrad is linear in g; x only chooses, so nothing flows to it.
    const x = [0.5, 2, 2, 0.7, -0.3, 1.5];
    await checkGradients([[[1.5, -0.5], [2]]], (ops, g) => {
        const values = ops.constant(x, [2, 3], "float64");
        const shares = ops.reduceMaxGrad(values, ops.reduceMax(values, [1]), g, [1]);
        return ops.reduceSum(ops.mul(ops.mul(shares, shares), ops.constant(spread(6, 21), [2, 3], "float64")));
    });
    // So is indexMaxGrad: a tie, and an index (9) that names no place.
    await checkGradients([[[1.5, -0.5, 0.75], [3]]], (ops, g) => {
        const values = ops.constant(x, [6], "float64");
        const at = ops.constant([0, 0, 0, 1, 2, 9], [6], "int32");
        const shares = ops.indexMaxGrad(values, at, ops.indexMax(values, at, 0, 3), g, 0);
        return ops.reduceSum(ops.mul(ops.mul(shares, shares), ops.constant(spread(6, 21), [6], "float64")));
    });
    // So is maxPoolGrad, through maxPool's decomposition: windows that overlap, ties, padding.
    const image = [0.5, 2, 2, 0.7, -0.3, 1.5, 2, -1, 0.25, 0.5, 2, 1.25];
    await checkGradients([[[1.5, -0.5, 0.75, 2], [1, 2, 2, 1]]], (ops, g) => {
        const values = ops.constant(image, [1, 3, 4, 1], "float64");
        const shares = ops.maxPoolGrad(values, ops.maxPool(values, [2, 3], [2, 2], "same"), g, [2, 3], [2, 2], "same");
        return ops.reduceSum(ops.mul(ops.mul(shares, shares), ops.constant(spread(12, 28), [1, 3, 4, 1], "float64")));
    });
    const query = [spread(8, 22), [2, 2, 1, 2], [BATCH, 2, 1, 2]];
    const key = [spread(12, 23), [2, 3, 1, 2], [BATCH, 3, 1, 2]];
    const value = [spread(12, 24), [2, 3, 1, 2], [BATCH, 3, 1, 2]];
    const gradient = [spread(8, 25), [2, 2, 1, 2], [BATCH, 2, 1, 2]];
    for (const causal of [false, true]) {
        await checkGradients([query, key, value, gradient], (ops, q, k, v, g) => {
            const mask = ops.constant([1, 1, 0, 1, 1, 1], [1, 1, 2, 3], "bool");
            const all = ops.attentionGrad(q, k, v, mask, ops.attention(q, k, v, mask, causal), g, causal);
            return ops.reduceSum(ops.mul(all, ops.constant(spread(16, 26), [16], "float64")));
        }, { "tolerance": 1e-5 });
        // And attentionDropoutGrad, with half of the weights dropped.
        await checkGradients([query, key, value, gradient], (ops, q, k, v, g) => {
            const [mask, step] = [ops.constant([1, 1, 0, 1, 1, 1], [1, 1, 2, 3], "bool"), ops.constant(2, [], "uint32")];
            const made = ops.attentionDropout(q, k, v, mask, step, causal, 0.5, 1, "drop");
            const all = ops.attentionDropoutGrad(q, k, v, mask, step, made, g, causal, 0.5, 1, "drop");
            return ops.reduceSum(ops.mul(all, ops.constant(spread(16, 27), [16], "float64")));
        }, { "tolerance": 1e-5 });
    }
});
