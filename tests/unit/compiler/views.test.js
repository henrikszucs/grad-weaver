// Slices read where they are used (src/core/compiler/views.js): a fused unit that reads parts of a
// value (an LSTM's four gates out of their sum, a step of a sequence through a reshape) reads the
// value through views, and the slices and reshapes go; a part that leaves the step, that a product
// or the host reads, or of a variable keeps its slice, and so does every part where the units
// cannot read through views.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { readThroughViews } from "../../../src/core/compiler/views.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { newGraph } from "../../helpers/helpers.js";

const fused = (graph, fetches, assigns = []) => fuse(buildProgram(graph, { fetches, assigns }), () => true);
const everywhere = () => true;
const ops = (program) => program.instructions.filter((unit) => !unit.fused).map((unit) => unit.op);
const unitsOf = (program) => program.instructions.filter((unit) => unit.fused);
// The program's value of an input or a variable.
const named = (program, name) => program.values.findIndex((value) => value.name === name);

// An LSTM's step: the projected sequence's part of a step, through a reshape, plus the state's
// product; its four gates cut out of that sum.
function lstmStep(ops) {
    const projected = ops.input("projected", [BATCH, 5, 16]);
    const state = ops.input("state", [BATCH, 4]);
    const cell = ops.input("cell", [BATCH, 4]);
    const part = ops.reshape(ops.slice(projected, 1, 2, 1), [BATCH, 16]);
    const sum = ops.add(part, ops.matmul(state, ops.input("recurrent", [4, 16])));
    const gates = [0, 1, 2, 3].map((index) => ops.slice(sum, -1, 4 * index, 4));
    const next = ops.add(ops.mul(ops.sigmoid(gates[1]), cell), ops.mul(ops.sigmoid(gates[0]), ops.tanh(gates[2])));
    return { gates, next, "output": ops.mul(ops.sigmoid(gates[3]), ops.tanh(next)) };
}

test("an LSTM's step reads its part of the sequence and its four gates through views, and its slices and reshapes go", () => {
    const { graph, ops: o } = newGraph();
    const { next, output } = lstmStep(o);
    const program = fused(graph, [output, next]);
    assert.deepEqual(ops(program).filter((op) => op === "slice").length, 5);
    const viewed = readThroughViews(program, everywhere, everywhere);
    assert.deepEqual(ops(viewed), ["matmul"], "no slice and no reshape left");
    const [first, gates] = unitsOf(viewed);
    // The sum's unit reads the sequence itself, through a slice and a reshape.
    const [step] = [...first.views.values()];
    assert.equal(step.source, named(viewed, "projected"));
    assert.deepEqual(step.chain.map((instruction) => instruction.op), ["slice", "reshape"]);
    assert.ok(first.inputs.includes(step.source) && !first.inputs.some((input) => first.views.has(input)), "the source bound in the part's place");
    // The gates' unit reads the sum four times through slices, and binds it once.
    assert.equal(gates.views.size, 4);
    const [sum] = first.outputs;
    assert.ok([...gates.views.values()].every((view) => view.source === sum && view.chain.length === 1));
    assert.equal(gates.inputs.filter((input) => input === sum).length, 1);
    assert.equal(gates.inputs.length, unitsOf(program)[1].inputs.length - 3, "four parts bound as one");
});

test("a part that leaves the step, that a product or the host reads, or of a variable keeps its slice", () => {
    const { graph, ops: o } = newGraph();
    const { gates: [, , , left], next, output } = lstmStep(o);
    const program = fused(graph, [output, next, left]);
    const viewed = readThroughViews(program, everywhere, everywhere);
    // The last gate leaves the step, so its slice stays; the others go.
    assert.deepEqual(ops(viewed).filter((op) => op === "slice").length, 1);
    const [, gates] = unitsOf(viewed);
    assert.equal(gates.views.size, 3);

    const { graph: graph2, ops: o2 } = newGraph();
    const x = o2.input("x", [BATCH, 8]);
    const part = o2.slice(x, 1, 0, 4);
    const weights = o2.read(graph2.addVariable("w", [6, 4], { "initialValue": new Array(24).fill(1) }));
    const fetches = [o2.exp(part), o2.matmul(part, o2.input("m", [4, 2])), o2.neg(o2.slice(weights, 0, 1, 2))];
    const kept = readThroughViews(fused(graph2, fetches), everywhere, everywhere);
    assert.deepEqual(ops(kept).filter((op) => op === "slice").length, 2, "a product reads one, the other is of a variable");
    assert.ok(unitsOf(kept).every((unit) => unit.views === undefined));

    const { graph: graph3, ops: o3 } = newGraph();
    const y = o3.input("y", [BATCH, 8]);
    const program3 = fused(graph3, [o3.exp(o3.slice(y, 1, 2, 4))]);
    const slice = program3.instructions.find((unit) => unit.op === "slice");
    assert.equal(readThroughViews(program3, everywhere, (instruction) => instruction !== slice), program3, "a slice on the host stays");
    assert.equal(readThroughViews(program3, () => false, everywhere), program3, "units that cannot read through views");
});

test("a slice of a slice, through reshapes, is one view of the first's source", () => {
    const { graph, ops: o } = newGraph();
    const x = o.input("x", [BATCH, 6, 10]);
    // The reshape between the slices changes the shape (one that does not, the program drops).
    const inner = o.slice(o.reshape(o.slice(x, 1, 1, 4), [BATCH, 2, 20]), 2, 3, 5);
    const program = fused(graph, [o.add(o.reshape(inner, [BATCH, 10]), o.input("b", [10]))]);
    const viewed = readThroughViews(program, everywhere, everywhere);
    assert.deepEqual(ops(viewed), []);
    const [view] = [...unitsOf(viewed)[0].views.values()];
    assert.equal(view.source, named(viewed, "x"));
    assert.deepEqual(view.chain.map((instruction) => instruction.op), ["slice", "reshape", "slice", "reshape"]);
});
