// Runs whole graphs in the interpreter: a Dense layer, a loss and a metric, variables, a step of
// gradient descent written by hand, and what a run checks and hands back.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { assertClose, evaluate, newGraph } from "../../helpers/helpers.js";

const { Tensor } = gw.data;

test("a dense layer with relu, for two batch sizes", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const kernel = graph.addVariable("dense/kernel", [3, 2], { "initialValue": [1, -1, 0, 2, -3, 1] });
    const bias = graph.addVariable("dense/bias", [2], { "initialValue": [0.5, -0.5] });
    const output = ops.relu(ops.add(ops.matmul(x, ops.read(kernel)), ops.read(bias)));
    assert.deepEqual(output.shape, [BATCH, 2]);

    // Row [1, 2, 3]: [1 + 0 - 9, -1 + 4 + 3] + bias = [-7.5, 5.5] -> relu -> [0, 5.5]
    const [one] = await evaluate(graph, [output], { "feeds": { "x": [[1, 2, 3], [1, 3]] } });
    assert.deepEqual(one.shape, [1, 2]);
    assert.deepEqual(one.values, [0, 5.5]);

    // The same graph with a batch of two.
    const [two] = await evaluate(graph, [output], { "feeds": { "x": [[1, 2, 3, 2, 0, 0], [2, 3]] } });
    assert.deepEqual(two.shape, [2, 2]);
    assert.deepEqual(two.values, [0, 5.5, 2.5, 0]);
});

test("mean squared error and PSNR, as a model reports them", async () => {
    const { graph, ops } = newGraph();
    const prediction = ops.input("prediction", [BATCH, 2]);
    const target = ops.input("target", [BATCH, 2]);

    const difference = ops.sub(prediction, target);
    const perSample = ops.reduceMean(ops.mul(difference, difference), [1]);
    const mse = ops.reduceMean(perSample);
    // PSNR = 10 * log10(max^2 / mse), with max = 1.
    const psnr = ops.mul(10 / Math.LN10, ops.log(ops.div(1, mse)));

    const [samples, loss, metric] = await evaluate(graph, [perSample, mse, psnr], {
        "feeds": {
            "prediction": [[0.5, 0.5, 1, 0], [2, 2]],
            "target": [[0.5, 0.1, 0.8, 0], [2, 2]]
        }
    });
    assertClose(samples.values, [0.08, 0.02]);
    assertClose(loss.values, [0.05]);
    assertClose(metric.values, [10 * Math.log10(1 / 0.05)]);
});

test("a mean over the batch can be written with dim and broadcastTo", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    // What the gradient of reduceMean will need: the batch size as a value, and broadcasting.
    const count = ops.cast(ops.dim(x, 0), "float32");
    const mean = ops.div(ops.reduceSum(x, [0]), count);
    const spread = ops.broadcastTo(ops.reshape(mean, [1, 2]), [BATCH, 2]);

    const [meanValue, spreadValue] = await evaluate(graph, [mean, spread], {
        "feeds": { "x": [[1, 10, 3, 20, 5, 30], [3, 2]] }
    });
    assert.deepEqual(meanValue.values, [3, 20]);
    assert.deepEqual(spreadValue.shape, [3, 2]);
    assert.deepEqual(spreadValue.values, [3, 20, 3, 20, 3, 20]);
});

test("variables keep their value between steps", async () => {
    const { graph, ops } = newGraph();
    const counter = graph.addVariable("counter", [], { "dtype": "int32" });
    const next = ops.add(ops.read(counter), 1);
    ops.assign(counter, next);

    const variables = new VariableStore(graph);
    for (const expected of [1, 2, 3]) {
        const [value] = await evaluate(graph, [next], { variables });
        assert.deepEqual(value.values, [expected]);
    }
    assert.deepEqual(variables.get("counter").data, Int32Array.of(3));
});

test("every read sees the value from the start of the step", async () => {
    const { graph, ops } = newGraph();
    const a = graph.addVariable("a", [], { "initialValue": [1] });
    const b = graph.addVariable("b", [], { "initialValue": [2] });
    // Swap: with immediate assignment both would end up equal.
    ops.assign(a, ops.read(b));
    ops.assign(b, ops.read(a));

    const variables = new VariableStore(graph);
    await evaluate(graph, [], { variables });
    assert.deepEqual([variables.get("a").data[0], variables.get("b").data[0]], [2, 1]);
});

test("one step of gradient descent written by hand", async () => {
    // Minimise (w * x - y)^2 for w. The gradient is 2 * (w * x - y) * x.
    const { graph, ops } = newGraph();
    const x = ops.input("x", []);
    const y = ops.input("y", []);
    const w = graph.addVariable("w", [], { "initialValue": [0] });
    const error = ops.sub(ops.mul(ops.read(w), x), y);
    const loss = ops.mul(error, error);
    const gradient = ops.mul(ops.mul(error, 2), x);
    ops.assign(w, ops.sub(ops.read(w), ops.mul(gradient, 0.1)));

    const variables = new VariableStore(graph);
    const feeds = { "x": [[2], []], "y": [[6], []] };
    const losses = [];
    for (let step = 0; step < 20; step++) {
        const [value] = await evaluate(graph, [loss], { feeds, variables });
        losses.push(value.values[0]);
    }
    assert.ok(losses.at(-1) < losses[0] * 1e-6, `loss went from ${losses[0]} to ${losses.at(-1)}`);
    assertClose([variables.get("w").data[0]], [3], 1e-3);
});

test("assign: false leaves variables alone", async () => {
    const { graph, ops } = newGraph();
    const counter = graph.addVariable("counter", [], { "dtype": "int32" });
    const next = ops.add(ops.read(counter), 1);
    ops.assign(counter, next);

    const variables = new VariableStore(graph);
    const [value] = await evaluate(graph, [next], { variables, "assign": false });
    assert.deepEqual(value.values, [1]);
    assert.deepEqual(variables.get("counter").data, Int32Array.of(0));
});

test("only the nodes that are needed run", async () => {
    const { graph, ops } = newGraph();
    const used = ops.input("used", [2]);
    const unused = ops.input("unused", [2]);
    ops.add(unused, 1);
    // "unused" is not fed, and that is fine because nothing fetched depends on it.
    const [result] = await evaluate(graph, [ops.mul(used, 2)], { "feeds": { "used": [[1, 2], [2]] } });
    assert.deepEqual(result.values, [2, 4]);
});

test("feeds are checked", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const y = ops.input("y", [BATCH, 2]);
    const sum = ops.add(x, y);

    using good = new Tensor([1, 2], [1, 2]);
    using wrongShape = new Tensor([1, 2, 3], [1, 3]);
    using wrongDType = new Tensor([1, 2], [1, 2], { "dtype": "int32" });
    using otherBatch = new Tensor([1, 2, 3, 4], [2, 2]);

    assert.throws(() => run(graph, { "feeds": { "x": good }, "fetches": [sum] }), /Input "y" needs a Tensor/);
    assert.throws(() => run(graph, { "feeds": { "x": good, "y": wrongShape }, "fetches": [sum] }), /expects shape \[batch, 2\], but got \[1, 3\]/);
    assert.throws(() => run(graph, { "feeds": { "x": good, "y": wrongDType }, "fetches": [sum] }), /expects dtype float32, but got int32/);
    assert.throws(() => run(graph, { "feeds": { "x": good, "y": otherBatch }, "fetches": [sum] }), /disagree on the batch size/);
    assert.throws(() => run(graph, { "feeds": { "z": good }, "fetches": [sum] }), /no input named "z"/);
    assert.throws(() => run(newGraph().graph, { "fetches": [sum] }), /value of the graph that is run/);
});

test("a graph with variables needs a variable store", () => {
    const { graph, ops } = newGraph();
    const weights = graph.addVariable("weights", [2]);
    assert.throws(() => run(graph, { "fetches": [ops.read(weights)] }), /no variable store was given/);
    // Starting values are made when first read, and checked then.
    assert.throws(() => new VariableStore(newGraphWithBadInitialValue()).get("weights"), /initial value has 3 elements/);
});

function newGraphWithBadInitialValue() {
    const { graph } = newGraph();
    graph.addVariable("weights", [2], { "initialValue": [1, 2, 3] });
    return graph;
}

test("results are new tensors that the caller owns, and nothing else leaks", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    const weights = graph.addVariable("weights", [2], { "initialValue": [1, 2] });
    const output = ops.add(x, ops.read(weights));
    const variables = new VariableStore(graph);

    const before = gw.memory();
    const input = new Tensor([10, 20], [2]);
    const [result] = run(graph, { "feeds": { "x": input }, "fetches": [output], variables });
    assert.equal(gw.memory().tensors, before.tensors + 2);

    // Disposing the input does not affect the result.
    input.dispose();
    assert.deepEqual(Array.from(await result.data()), [11, 22]);
    result.dispose();
    assert.deepEqual(gw.memory(), before);
});

test("a variable's values can be read as a tensor without exposing them", async () => {
    const { graph } = newGraph();
    graph.addVariable("weights", [2], { "initialValue": [1, 2] });
    const variables = new VariableStore(graph);

    using copy = variables.tensor("weights");
    const values = await copy.data();
    values[0] = 99;
    assert.deepEqual(Array.from(variables.get("weights").data), [1, 2]);
    assert.throws(() => variables.set("weights", new Int32Array(2)), /does not fit variable/);
});
