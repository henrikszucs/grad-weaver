// Serializing graphs: what a graph is as data, its hash, and that a deserialized graph computes
// what the original did.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import "../../../src/backend/js/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { deserializeGraph, hashGraph, serializeGraph } from "../../../src/core/graph/serialize.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { newGraph } from "../../helpers/helpers.js";

test("a graph survives serialization, as data and in what it computes", async () => {
    const input = new gw.layers.Input({ "shape": [3], "name": "saved_input" });
    const output = new gw.layers.Dense({ "units": 2, "activation": "relu", "name": "saved_dense" }).connect(input);
    const built = buildModel({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.PSNR()],
        "optimizer": new gw.optimizers.Adam()
    });
    const { graph } = built;

    const data = serializeGraph(graph);
    // Plain data: it survives JSON.
    const text = JSON.stringify(data);
    const restored = deserializeGraph(JSON.parse(text));
    assert.equal(JSON.stringify(serializeGraph(restored)), text);
    assert.equal(hashGraph(restored), hashGraph(graph));
    assert.match(hashGraph(graph), /^[0-9a-f]{16}$/);
    assert.equal(restored.nodes.length, graph.nodes.length);
    assert.deepEqual([...restored.variables.keys()], [...graph.variables.keys()]);
    assert.equal(restored.nodes.find((node) => node.op === "matmul").scope, "saved_dense");

    // The restored graph computes the same: run the prediction of both with the same weights.
    const variables = new VariableStore(graph);
    const restoredVariables = new VariableStore(restored);
    for (const name of graph.variables.keys()) {
        restoredVariables.set(name, variables.get(name).data.slice());
    }
    using x = new Tensor([0.5, -1, 2], [1, 3]);
    const [expected] = run(graph, { "feeds": { [built.inputNames[0]]: x }, "fetches": built.predict.fetches, variables, "assign": false });
    const restoredFetch = restored.nodes[built.predict.fetches[0].node.id].outputs[0];
    const [actual] = run(restored, { "feeds": { [built.inputNames[0]]: x }, "fetches": [restoredFetch], "variables": restoredVariables, "assign": false });
    assert.deepEqual(actual[VALUES], expected[VALUES]);
    expected.dispose();
    actual.dispose();
});

test("serialization keeps exact constants and the batch dimension", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const special = ops.constant(new Float64Array([NaN, -0, Infinity, 0.1]), [2, 2], "float64");
    ops.add(ops.reshape(x, [BATCH, 2, 1]), ops.reshape(special, [1, 2, 2]));
    ops.cast(x, new gw.dtypes.Float({ "exponentBits": 3, "mantissaBits": 2 }));

    const restored = deserializeGraph(JSON.parse(JSON.stringify(serializeGraph(graph))));
    assert.deepEqual(restored.inputs.get("x").shape, [BATCH, 2]);
    const constant = restored.nodes.find((node) => node.op === "constant" && node.attrs.dtype === "float64");
    assert.deepEqual(constant.attrs.value, new Float64Array([NaN, -0, Infinity, 0.1]));
    assert.deepEqual(restored.nodes.find((node) => node.op === "reshape").attrs.shape, [BATCH, 2, 1]);
    assert.equal(restored.nodes.at(-1).attrs.dtype, "float6_e3m2");
});

test("the hash changes with the graph, and broken data is rejected", () => {
    const build = (units, constant) => {
        const { graph, ops } = newGraph();
        graph.addVariable("weights", [units]);
        ops.mul(ops.input("x", [units]), constant);
        return graph;
    };
    assert.equal(hashGraph(build(3, 2)), hashGraph(build(3, 2)));
    assert.notEqual(hashGraph(build(3, 2)), hashGraph(build(4, 2)));
    assert.notEqual(hashGraph(build(3, 2)), hashGraph(build(3, 2.5)));

    const data = serializeGraph(build(3, 2));
    assert.throws(() => deserializeGraph({ ...data, "format": 99 }), /Unknown graph format 99/);
    assert.throws(() => deserializeGraph(null), /Unknown graph format/);
    const futureOp = structuredClone(data);
    futureOp.nodes.at(-1).version = 7;
    assert.throws(() => deserializeGraph(futureOp), /Op "mul" has no version 7; this version of GradWeaver has version\(s\) 1/);
    const forward = structuredClone(data);
    forward.nodes.at(-1).inputs[0] = [50, 0];
    assert.throws(() => deserializeGraph(forward), /refers to output 0 of node 50, which does not exist before it/);
    const unknown = structuredClone(data);
    unknown.nodes.at(-1).op = "launchMissiles";
    assert.throws(() => deserializeGraph(unknown), /Unknown op "launchMissiles"/);
    const extra = structuredClone(data);
    extra.nodes.at(-1).attrs.extra = 1;
    assert.throws(() => deserializeGraph(extra), /Op "mul" has no attribute "extra"/);
});

test("a variable's note that freezing froze it survives serialization, written only where true", () => {
    const { graph, ops } = newGraph();
    const frozen = graph.addVariable("layer/kernel", [2], { "trainable": false, "frozen": true });
    const state = graph.addVariable("layer/average", [2], { "trainable": false });
    ops.add(ops.read(frozen), ops.read(state));
    const data = serializeGraph(graph);
    assert.deepEqual(data.variables.map((variable) => variable.frozen), [true, undefined]);
    assert.ok(!("frozen" in data.variables[1]), "a variable that is not frozen is written as before");
    const restored = deserializeGraph(JSON.parse(JSON.stringify(data)));
    assert.deepEqual([...restored.variables.values()].map((variable) => [variable.trainable, variable.frozen]), [[false, true], [false, false]]);
    // A frozen variable does not train, and the note is true or false.
    assert.throws(() => graph.addVariable("other", [1], { "frozen": true }), /Variable "other": a frozen variable is not trainable/);
    const damaged = structuredClone(data);
    damaged.variables[0].frozen = "yes";
    assert.throws(() => deserializeGraph(damaged), /Variable "layer\/kernel": "frozen" must be true or false/);
});

// An op of the user's own or of a plugin (gw.ops.define) that the loading process has not defined
// (tests/unit/api/extensions.test.js defines such ops, through the public package).
test("a saved graph with an op this process does not know says to define it", () => {
    const { graph, ops } = newGraph();
    ops.abs(ops.input("x", [2]));
    const data = serializeGraph(graph);
    data.nodes = data.nodes.map((node) => (node.op === "abs" ? { ...node, "op": "notDefinedHere" } : node));
    assert.throws(() => deserializeGraph(data), /Unknown op "notDefinedHere" \(node \d+\): this process does not know it\. An op of your own or of a plugin is defined with gw\.ops\.define\(\)/);
});
