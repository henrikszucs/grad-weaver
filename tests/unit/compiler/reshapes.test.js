// Element-wise work moved before a reshape (src/core/compiler/program/reshapes.js): an op that reads
// values through a reshape works before it, so that fusion joins it with the work there, and the
// results are the interpreter's bit for bit; an op that also reads a value of the result's own
// shape, or a smaller one that is not a scalar, stays where it was.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { compareWithInterpreter, CPU, newGraph } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "test-device" });
const units = (graph, fetches) => fuse(buildProgram(graph, { fetches }), () => true).instructions;
const ops = (unit) => (unit.fused ? `fused(${unit.members.map((member) => member.op).join(", ")})` : unit.op);

test("element-wise work on a reshaped value works before the reshape, in one group with the work there", () => {
    const { graph, ops: o } = newGraph();
    const x = o.input("x", [BATCH, 6]);
    // A product's result scaled, reshaped to heads, cast, as GPT-2's queries are.
    const heads = o.cast(o.mul(o.reshape(o.exp(x), [BATCH, 2, 3]), 0.5), "float16");
    const step = units(graph, [heads]);
    assert.deepEqual(step.map(ops), ["fused(exp, mul, cast)", "reshape"]);
    const values = [1.5, -0, NaN, -Infinity, 3, 1e-8, -2, 0.25, 70000, -1, 5, 2];
    compareWithInterpreter(graph, { "fetches": [heads] }, { "x": [values, [2, 6]] }, { "backend": CPU.name, device });
});

test("two values reshaped from the same shape meet before the reshape, with a single value of no more dimensions than that shape", () => {
    const { graph, ops: o } = newGraph();
    const x = o.input("x", [4, 6]);
    const y = o.input("y", [4, 6]);
    const sum = o.add(o.add(o.reshape(o.neg(x), [4, 2, 3]), o.reshape(y, [4, 2, 3])), o.constant([2], [1, 1]));
    assert.deepEqual(units(graph, [sum]).map(ops), ["fused(neg, add, add)", "reshape"]);
    compareWithInterpreter(graph, { "fetches": [sum] }, { "x": [Array.from({ "length": 24 }, (_, k) => k - 12), [4, 6]], "y": [Array.from({ "length": 24 }, (_, k) => k / 3), [4, 6]] }, { "backend": CPU.name, device });
});

test("an op that reads a value of its own shape, a broadcast one, or a scalar of more dimensions stays after the reshape", () => {
    const { graph, ops: o } = newGraph();
    const x = o.input("x", [4, 6]);
    const reshaped = o.reshape(o.exp(x), [4, 2, 3]);
    const own = o.add(reshaped, o.input("y", [4, 2, 3]));
    const broadcast = o.mul(reshaped, o.input("row", [3]));
    const wider = o.mul(reshaped, o.constant([2], [1, 1, 1, 1]));
    const step = units(graph, [own, broadcast, wider]);
    assert.ok(step.some((unit) => unit.op === "reshape"), "the reshape stays");
    const after = step.filter((unit) => unit.fused && unit.members.some((member) => member.op !== "exp"));
    assert.ok(after.every((unit) => !unit.members.some((member) => member.op === "exp")), "none of them joins the exp before the reshape");
});

test("an update from a reshaped reduction stays one group with the update (an optimizer's of a bias)", () => {
    // Before, the learning rate's product went before the reshape, a kernel of its own for each
    // variable: 107 more dispatches in ResNet-50's step.
    const { graph, ops: o } = newGraph();
    const gradient = o.reshape(o.reduceSum(o.input("dy", [4, 1, 6]), [0], true), [6]);
    const rate = o.cast(o.input("rate", [], "float64"), "float32");
    const updated = o.sub(o.input("bias", [6]), o.mul(gradient, rate));
    const step = units(graph, [updated]);
    assert.ok(step.some((unit) => unit.fused && unit.members.map((member) => member.op).join(" ") === "mul sub"), step.map(ops).join(" | "));
});
