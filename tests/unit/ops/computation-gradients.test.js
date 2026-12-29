// ops.gradients in a Computation's call(), on the CPU (src/ops/eager/gradients.js): the
// interpreter's results, bit for bit; central differences in float64 for products and a softmax, a
// convolution with a max pool, and attention; second derivatives; zeros where the target does not
// reach a source; the gradients' dtypes; an update of the weights in the same step beside a model's
// training step; what it refuses, and where it is refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Random } from "../../../src/core/random.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { withGradients } from "../../../src/ops/eager/gradients.js";
import { assertClose, assertSameValues, newGraph } from "../../helpers/helpers.js";
import { arrayDataset } from "../../helpers/models.js";

const { Computation } = gw.ops;

// Numbers from a seed, normally distributed.
const normals = (count, seed) => {
    const random = new Random(seed, "computation-gradients");
    return Array.from({ "length": count }, () => random.normal());
};

// The results of `call` by a Computation and by the interpreter on the graph that call emits,
// numbers fed as scalars of "float32": equal, bit for bit.
async function agreesWithInterpreter(call, inputs, label) {
    const { graph, ops } = newGraph();
    const symbols = inputs.map((input, k) => ops.input(`input${k}`, typeof input === "number" ? [] : [...input.shape], typeof input === "number" ? "float32" : input.dtype));
    const fetches = call(withGradients(graph, ops), ...symbols);
    const scalars = inputs.map((input) => (typeof input === "number" ? new Tensor([input], [], { "dtype": "float32" }) : null));
    const feeds = Object.fromEntries(inputs.map((input, k) => [`input${k}`, scalars[k] ?? input]));
    const expected = run(graph, { feeds, fetches });
    const computation = new Computation({ call });
    try {
        const actual = await computation.run(inputs);
        for (let k = 0; k < fetches.length; k++) {
            assert.deepEqual(actual[k].shape, expected[k].shape, `${label}, result ${k}`);
            assert.equal(actual[k].dtype, expected[k].dtype, `${label}, result ${k}`);
            assertSameValues(await actual[k].data(), await expected[k].data(), `${label}, result ${k}`);
        }
        [...actual, ...expected].forEach((tensor) => tensor.dispose());
    } finally {
        computation.dispose();
        scalars.forEach((scalar) => scalar?.dispose());
    }
}

test("ops.gradients gives the interpreter's results, bit for bit, -0 and NaN among them", async () => {
    using x = new Tensor(normals(12, 1), [4, 3]);
    using w = new Tensor([0.5, -0, 1.25, -0.75, 2, -0, 0.25, 1.5, -1], [3, 3]);
    await agreesWithInterpreter((ops, x, w, scale) => {
        const loss = ops.reduceSum(ops.mul(ops.tanh(ops.matmul(x, w)), scale));
        const gradients = ops.gradients(loss, [x, w, scale]);
        return [loss, ...gradients, ...ops.gradients(ops.reduceSum(ops.square(gradients[1])), [w])];
    }, [x, w, 0.5], "products");
    using values = new Tensor([1.5, -0, NaN, -3, Infinity, 0.25], [6]);
    using weights = new Tensor([2, -1, 0.5, -0, 3, 1], [6]);
    await agreesWithInterpreter((ops, x, w) => {
        const loss = ops.reduceSum(ops.mul(ops.sqrt(ops.abs(x)), w));
        return [loss, ...ops.gradients(loss, [x, w])];
    }, [values, weights], "element-wise");
});

// Central differences of `loss(ops, ...inputs)` beside its gradients by ops.gradients, in float64,
// for every element of every input ([values, shape] each).
async function agreesWithDifferences(loss, inputs, label) {
    const tensors = inputs.map(([values, shape]) => new Tensor(values, shape, { "dtype": "float64" }));
    const value = new Computation({ "call": loss });
    const gradients = new Computation({ "call": (ops, ...given) => ops.gradients(loss(ops, ...given), given) });
    const lossAt = async (k, element, delta) => {
        const values = Float64Array.from(inputs[k][0]);
        values[element] += delta;
        using moved = new Tensor(values, inputs[k][1], { "dtype": "float64" });
        using result = await value.run(tensors.map((tensor, j) => (j === k ? moved : tensor)));
        return (await result.data())[0];
    };
    try {
        const analytic = await gradients.run(tensors);
        for (let k = 0; k < inputs.length; k++) {
            const numeric = [];
            for (let element = 0; element < inputs[k][0].length; element++) {
                numeric.push((await lossAt(k, element, 1e-6) - await lossAt(k, element, -1e-6)) / 2e-6);
            }
            assert.equal(analytic[k].dtype, "float64");
            assertClose(await analytic[k].data(), numeric, 1e-6);
        }
        analytic.forEach((tensor) => tensor.dispose());
    } catch (error) {
        error.message = `${label}: ${error.message}`;
        throw error;
    } finally {
        [...tensors, value, gradients].forEach((item) => item.dispose());
    }
}

test("ops.gradients agrees with central differences in float64: products and a softmax, a convolution with a max pool, attention", async () => {
    const classes = [1, 0, 0, 0, 0, 1, 0, 1, 0];
    await agreesWithDifferences((ops, x, w, b, y) => {
        const scores = ops.logSoftmax(ops.add(ops.matmul(x, w), b), -1);
        return ops.reduceMean(ops.neg(ops.reduceSum(ops.mul(scores, y), [1])));
    }, [[normals(12, 2), [3, 4]], [normals(12, 3), [4, 3]], [normals(3, 4), [3]], [classes, [3, 3]]], "products");
    await agreesWithDifferences((ops, x, kernel) => {
        const pooled = ops.maxPool(ops.tanh(ops.conv2d(x, kernel, [1, 1], "same")), [2, 2]);
        return ops.reduceSum(ops.mul(pooled, pooled));
    }, [[normals(32, 5), [1, 4, 4, 2]], [normals(36, 6), [3, 3, 2, 2]]], "convolution");
    await agreesWithDifferences((ops, query, key, value) => ops.reduceSum(ops.sin(ops.attention(query, key, value, null, true))),
        [[normals(24, 7), [1, 3, 2, 4]], [normals(24, 8), [1, 3, 2, 4]], [normals(24, 9), [1, 3, 2, 4]]], "attention");
});

test("ops.gradients of gradients gives second derivatives: of an element-wise function, and a Hessian times a vector", async () => {
    using x = new Tensor([0.3, -1.2, 2.5, 0], [4], { "dtype": "float64" });
    using derivatives = new Computation({
        "call": (ops, x) => {
            const [first] = ops.gradients(ops.reduceSum(ops.sin(x)), [x]);
            return [first, ...ops.gradients(ops.reduceSum(first), [x])];
        }
    });
    const [first, second] = await derivatives.run([x]);
    assertClose(await first.data(), [0.3, -1.2, 2.5, 0].map(Math.cos), 1e-15);
    assertClose(await second.data(), [0.3, -1.2, 2.5, 0].map((value) => -Math.sin(value)), 1e-15);
    [first, second].forEach((tensor) => tensor.dispose());
    // The Hessian of sum(tanh(a w)) with respect to w times v, beside central differences of its gradient.
    const gradientOf = (ops, a, w) => ops.gradients(ops.reduceSum(ops.tanh(ops.matmul(a, w))), [w])[0];
    using a = new Tensor(normals(6, 10), [2, 3], { "dtype": "float64" });
    using w = new Tensor(normals(6, 11), [3, 2], { "dtype": "float64" });
    using v = new Tensor(normals(6, 12), [3, 2], { "dtype": "float64" });
    using hessianTimes = new Computation({ "call": (ops, a, w, v) => ops.gradients(ops.reduceSum(ops.mul(gradientOf(ops, a, w), v)), [w])[0] });
    using moved = new Computation({ "call": (ops, a, w, v, step) => gradientOf(ops, a, ops.add(w, ops.mul(v, step))) });
    using product = await hessianTimes.run([a, w, v]);
    const step = new Tensor([1e-6], [], { "dtype": "float64" });
    const back = new Tensor([-1e-6], [], { "dtype": "float64" });
    using up = await moved.run([a, w, v, step]);
    using down = await moved.run([a, w, v, back]);
    const [upValues, downValues] = [await up.data(), await down.data()];
    assertClose(await product.data(), Array.from(upValues, (value, k) => (value - downValues[k]) / 2e-6), 1e-6);
    [step, back].forEach((tensor) => tensor.dispose());
});

test("ops.gradients gives zeros where the target does not reach a source, 1 for the target itself, and a factor that is an input as it is", async () => {
    using x = new Tensor([1, 2, 3], [3]);
    using y = new Tensor([4, -0, 6], [3]);
    using computation = new Computation({
        "call": (ops, x, y) => {
            const loss = ops.reduceSum(ops.mul(x, y));
            return ops.gradients(loss, [x, ops.exp(y), loss, ops.add(loss, 1)]);
        }
    });
    const results = await computation.run([x, y]);
    const expected = [[4, -0, 6], [0, 0, 0], [1], [0]];
    for (let k = 0; k < results.length; k++) {
        assert.equal(results[k].dtype, "float32");
        assertSameValues(await results[k].data(), Float32Array.from(expected[k]), `gradient ${k}`);
        results[k].dispose();
    }
});

test("a gradient has its source's dtype, and a packed float's the native float it widens to", async () => {
    for (const [dtype, kept] of [["float32", "float32"], ["float64", "float64"], ["float16", "float16"], ["bfloat16", "float32"]]) {
        using x = new Tensor([0.5, -1.25, 2], [3], { dtype });
        using computation = new Computation({ "call": (ops, x) => ops.gradients(ops.reduceSum(ops.square(x)), [x]) });
        const [gradient] = await computation.run([x]);
        assert.equal(gradient.dtype, kept, dtype);
        assert.deepEqual(Array.from(await gradient.data()), [1, -2.5, 4], dtype);
        gradient.dispose();
    }
});

test("an update of the weights in the step that takes their gradients gives a model's training step", async () => {
    const samples = Array.from({ "length": 6 }, (_, k) => ({ "x": normals(4, 20 + k), "y": normals(3, 40 + k) }));
    const input = new gw.layers.Input({ "shape": [4] });
    const output = new gw.layers.Dense({ "units": 3, "name": "dense" }).connect(input);
    const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }) });
    using step = new Computation({
        "call": (ops, kernel, bias, x, y, rate) => {
            const loss = ops.reduceMean(ops.square(ops.sub(ops.add(ops.matmul(x, kernel), bias), y)));
            const gradients = ops.gradients(loss, [kernel, bias]);
            return [kernel, bias].map((weight, k) => ops.sub(weight, ops.mul(gradients[k], rate)));
        }
    });
    using x = new Tensor(samples.flatMap((sample) => sample.x), [6, 4]);
    using y = new Tensor(samples.flatMap((sample) => sample.y), [6, 3]);
    try {
        const before = await model.getWeights();
        const updated = await step.run([before["dense/kernel"], before["dense/bias"], x, y, 0.1]);
        await model.fit(arrayDataset(samples, { "batch": 6 }), { "epochs": 1 });
        const after = await model.getWeights();
        for (const [k, name] of ["dense/kernel", "dense/bias"].entries()) {
            const [mine, its, old] = [await updated[k].data(), await after[name].data(), await before[name].data()];
            assert.ok(mine.some((value, j) => value !== old[j]), `${name} changed`);
            assertClose(mine, its, 1e-6);
        }
        [...updated, ...Object.values(before), ...Object.values(after)].forEach((tensor) => tensor.dispose());
    } finally {
        await model.dispose();
    }
});

test("ops.gradients refuses what it cannot differentiate, and is refused outside a Computation", async () => {
    using w = new Tensor([1, 2, 3, 4], [2, 2]);
    const other = newGraph().ops.input("other", [], "float32");
    const refuses = async (call, pattern) => {
        using computation = new Computation({ call });
        await assert.rejects(computation.run([w]), (error) => error instanceof TypeError && pattern.test(error.message));
    };
    await refuses((ops, w) => ops.gradients(w, [w]), /a scalar of a float dtype, such as a loss, but its target has shape \[2, 2\] and dtype "float32"/);
    await refuses((ops, w) => ops.gradients(ops.reduceSum(ops.cast(w, "int32")), [w]), /dtype "int32"/);
    await refuses((ops, w) => ops.gradients(other, [w]), /the target is a value of another graph/);
    await refuses((ops, w) => ops.gradients(2, [w]), /the target is a number/);
    await refuses((ops, w) => ops.gradients(ops.reduceSum(w), w), /its sources as an array/);
    await refuses((ops, w) => ops.gradients(ops.reduceSum(w), [ops.cast(w, "int32")]), /source 0 has dtype "int32"/);
    await refuses((ops, w) => ops.gradients(ops.reduceSum(w), [w, other]), /source 1 is a value of another graph/);
    // Outside a Computation: every other op builder, the eager ops, and an op's name.
    assert.throws(() => createBuilder(new Graph()).gradients(), (error) => error instanceof TypeError && /in a Computation's call\(\)/.test(error.message));
    await assert.rejects(gw.ops.eager.gradients(w, [w]), /gw\.ops\.eager\.gradients\(\) is not an eager op: gradients are taken in a Computation/);
    assert.equal("gradients" in gw.ops.eager, false);
    assert.throws(() => gw.ops.define({ "name": "gradients", "inputs": ["x"], "shape": (shape) => shape }), /"gradients" cannot name an op/);
    class Differentiated extends gw.layers.Layer {
        call([x], ops) {
            return ops.gradients(ops.reduceSum(x), [x])[0];
        }
    }
    const input = new gw.layers.Input({ "shape": [2] });
    await assert.rejects(gw.model.create({ "inputs": [input], "outputs": [new Differentiated().connect(input)] }), /ops\.gradients\(\) takes gradients in a Computation's call\(\)/);
});
