// Hoisting (core/compiler/hoist.js): which work of a step on its weights and constants alone is
// kept between runs, how the program is split into the kept part and the rest, and how a value
// kept is named. The runs that keep the values are tested in kept-work.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import { hoist } from "../../../src/core/compiler/hoist.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { newGraph } from "../../helpers/helpers.js";

// The program of a step that fetches `fetches` and makes every assignment of the graph.
const programOf = (graph, fetches) => buildProgram(graph, { fetches, "assigns": graph.nodes.filter((node) => node.op === "assign") });
const split = (program) => hoist(program, (key) => `kept:${key.length}:${key.split("\n").length}`);
const opsOf = (instructions) => instructions.map((instruction) => instruction.op);

test("a batch normalization's sqrt(variance + epsilon) is kept, and the rest reads it as a variable", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const variance = graph.addVariable("variance", [4], { "trainable": false });
    const scaled = ops.div(x, ops.sqrt(ops.add(ops.read(variance), 1e-3)));
    const program = programOf(graph, [scaled]);
    const { kept, rest, values } = split(program);
    assert.deepEqual(opsOf(kept.instructions), ["add", "sqrt"]);
    assert.deepEqual(opsOf(rest.instructions), ["div"]);
    assert.equal(values.length, 1);
    const [value] = values;
    assert.deepEqual(value.sources, ["variance"]);
    assert.deepEqual(rest.values[value.index], { "kind": "variable", "name": value.name, "shape": [4], "dtype": "float32", "trainable": false, "masterDType": "float32", "assigned": true, "kept": true });
    // The kept part assigns the value kept, on values of its own, and reads no input.
    assert.deepEqual(kept.assigns, [{ "variable": value.name, "value": value.keptIndex }]);
    assert.deepEqual(kept.fetches, []);
    assert.ok(kept.values.every((entry) => entry.kind !== "input"));
    assert.equal(kept.instructions.at(-1).output, value.keptIndex);
    // The rest reads it where the sqrt was, and fetches as before.
    assert.deepEqual(rest.instructions[0].inputs.at(-1), value.index);
    assert.deepEqual(rest.fetches, program.fetches);
});

test("work on a variable that the step assigns is not kept, nor anything with a batch dimension", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const weights = graph.addVariable("weights", [3]);
    const read = ops.read(weights);
    const scores = ops.mul(x, ops.exp(read));
    ops.assign(weights, ops.sub(read, 0.1));
    // A constant broadcast to the batch: from constants alone, but of every batch size.
    const ones = ops.broadcastTo(ops.constant(1, [], "float32"), [BATCH, 3]);
    assert.equal(split(programOf(graph, [ops.add(scores, ones)])), null);
});

test("a view is taken in the rest, of the value kept or of the variable itself", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 6]);
    const weights = graph.addVariable("weights", [2, 3, 4], { "trainable": false });
    // A reshape of the variable itself: nothing to keep.
    assert.equal(split(programOf(graph, [ops.matmul(x, ops.reshape(ops.read(weights), [6, 4]))])), null);
    // A reshape of its cast: the cast is kept, the reshape reads it.
    const { kept, rest } = split(programOf(graph, [ops.matmul(x, ops.reshape(ops.cast(ops.read(weights), "bfloat16"), [6, 4]))]));
    assert.deepEqual(opsOf(kept.instructions), ["cast"]);
    assert.deepEqual(opsOf(rest.instructions), ["reshape", "matmul"]);
});

test("nothing larger than the largest weight or constant it is worked out from is kept: the instruction runs in the rest, from its inputs kept", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 6]);
    const y = ops.input("y", [BATCH, 12]);
    const bias = graph.addVariable("bias", [6], { "trainable": false });
    const codes = graph.addVariable("codes", [6], { "dtype": "int8", "trainable": false });
    const other = graph.addVariable("other", [6], { "trainable": false });
    const scale = graph.addVariable("scale", [6], { "trainable": false });
    // A tile of a weight's exp: the exp is kept, the tile stays.
    const tiled = ops.tile(ops.exp(ops.read(bias)), [4]);
    // int8 codes widened to float32, and two weights joined: neither is kept.
    const widened = ops.cast(ops.read(codes), "float32");
    const joined = ops.concat([ops.read(bias), ops.read(other)], 0);
    // A weight rounded to bfloat16 and widened again, as a layer of bfloat16 reads one for work in
    // float32: larger than the value rounded, but no larger than the weight, so kept.
    const rounded = ops.cast(ops.cast(ops.read(scale), "bfloat16"), "float32");
    const first = ops.add(ops.add(ops.mul(x, ops.reshape(tiled, [4, 6])), widened), ops.mul(x, rounded));
    const { kept, rest, values } = split(programOf(graph, [first, ops.mul(y, joined)]));
    assert.deepEqual(opsOf(kept.instructions), ["exp", "cast", "cast"]);
    assert.deepEqual(values.map(({ sources }) => sources), [["bias"], ["scale"]]);
    assert.equal(rest.values[values[1].index].dtype, "float32", "the weight widened again is kept");
    for (const op of ["tile", "cast", "concat"]) {
        assert.ok(opsOf(rest.instructions).includes(op), op);
    }
    assert.equal(opsOf(rest.instructions).filter((op) => op === "cast").length, 1, "the rest widens the int8 codes alone");
});

test("a value moved to the rest is worked out in the kept part too, where a value kept needs it", () => {
    const { graph, ops } = newGraph();
    const y = ops.input("y", [BATCH, 12]);
    const bias = graph.addVariable("bias", [6], { "trainable": false });
    const other = graph.addVariable("other", [6], { "trainable": false });
    const joined = ops.concat([ops.read(bias), ops.read(other)], 0);
    // The rest reads the two weights joined, and their sum, which is smaller, is kept.
    const result = ops.add(ops.mul(y, joined), ops.reduceSum(joined, [0], false));
    const { kept, rest } = split(programOf(graph, [result]));
    assert.deepEqual(opsOf(kept.instructions), ["concat", "reduceSum"]);
    assert.ok(opsOf(rest.instructions).includes("concat"));
    assert.ok(!opsOf(rest.instructions).includes("reduceSum"));
});

test("a value of weights alone that the step fetches or assigns is kept", () => {
    const { graph, ops } = newGraph();
    const source = graph.addVariable("source", [3], { "trainable": false });
    const target = graph.addVariable("target", [3]);
    const halved = ops.mul(ops.read(source), 0.5);
    ops.assign(target, ops.exp(ops.read(source)));
    const { kept, rest, values } = split(programOf(graph, [halved]));
    assert.deepEqual(opsOf(kept.instructions).sort(), ["exp", "mul"]);
    assert.deepEqual(rest.instructions, []);
    assert.deepEqual(rest.fetches, [values.find(({ key }) => key.includes("mul@")).index]);
    assert.deepEqual(rest.assigns, [{ "variable": "target", "value": values.find(({ key }) => key.includes("exp@")).index }]);
});

test("a value kept is named by its work: one name in two programs of a graph, another for other work", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const weights = graph.addVariable("weights", [3], { "trainable": false });
    const cast = (dtype) => ops.cast(ops.exp(ops.read(weights)), dtype);
    const keyOf = (fetches) => split(programOf(graph, fetches)).values.map(({ key }) => key);
    const [first] = keyOf([ops.mul(x, cast("bfloat16"))]);
    const [again] = keyOf([ops.add(ops.mul(x, cast("bfloat16")), 1)]);
    const [other] = keyOf([ops.mul(x, ops.cast(cast("float16"), "float32"))]);
    assert.equal(again, first);
    assert.notEqual(other, first);
    assert.match(first, /variable "weights" float32/);
});

test("constants are named by their contents up to 16 elements, larger ones by their array", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 32]);
    const weights = graph.addVariable("weights", [32], { "trainable": false });
    const small = (value) => ops.add(ops.read(weights), ops.constant(value, [], "float32"));
    const keyOf = (value) => split(programOf(graph, [ops.mul(x, value)])).values[0].key;
    assert.equal(keyOf(small(2)), keyOf(small(2)));
    assert.notEqual(keyOf(small(2)), keyOf(small(-0)));
    // One constant node read by two steps, and another of the same contents.
    const data = new Float32Array(32).fill(3);
    const large = ops.mul(ops.read(weights), ops.constant(data, [32], "float32"));
    assert.equal(keyOf(large), keyOf(large));
    assert.notEqual(keyOf(large), keyOf(ops.mul(ops.read(weights), ops.constant(data, [32], "float32"))));
});
