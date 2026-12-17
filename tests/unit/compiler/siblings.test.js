// Siblings (src/core/compiler/siblings.js): fused units of one shape without the batch dimension
// that do not depend on each other merge into one, in the later one's place; units of the batch's
// shape, of other shapes or sides, a unit that one in between reads, and units past the binding
// limit stay apart.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { mergeSiblings } from "../../../src/core/compiler/siblings.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { newGraph } from "../../helpers/helpers.js";

const fused = (graph, fetches) => fuse(buildProgram(graph, { fetches }), () => true);
const groups = (program) => program.instructions.filter((unit) => unit.fused).map((unit) => unit.members.map((member) => member.op).join(" "));

test("two running averages of one layer's channels, apart, become one unit; a reduction between them stays where it is", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 8]);
    const mean = ops.reduceMean(x, [0]);
    const average = ops.add(ops.mul(ops.input("running", [8]), 0.9), ops.mul(mean, 0.1));
    const spread = ops.variance(x, [0]);
    const other = ops.add(ops.mul(ops.input("runningSpread", [8]), 0.9), ops.mul(spread, 0.1));
    const program = fused(graph, [average, other]);
    assert.deepEqual(groups(program), ["mul mul add", "mul mul add"]);
    const merged = mergeSiblings(program, () => "device", 16);
    assert.deepEqual(groups(merged), ["mul mul add mul mul add"]);
    const [unit] = merged.instructions.filter((each) => each.fused);
    assert.deepEqual(unit.outputs, program.fetches);
    // In the later one's place: after the variance it reads.
    const at = (op) => merged.instructions.findIndex((each) => each.op === op);
    assert.ok(merged.instructions.indexOf(unit) > at("variance"));
});

test("units of the batch's shape, of other shapes or sides, one that a unit between reads, or past the binding limit stay apart", () => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 4]);
    const batched = [ops.exp(a), ops.neg(ops.input("b", [BATCH, 4]))];
    const first = ops.exp(ops.input("c", [4]));
    const read = ops.reduceSum(first);
    const second = ops.add(ops.neg(ops.input("d", [4])), read);
    const otherShape = ops.exp(ops.input("e", [5]));
    const program = fused(graph, [...batched, first, second, otherShape]);
    assert.equal(mergeSiblings(program, () => "device", 16), program, "nothing merges");
    const { graph: graph2, ops: ops2 } = newGraph();
    const sides = [ops2.exp(ops2.input("f", [4])), ops2.neg(ops2.input("g", [4]))];
    const apart = fused(graph2, sides);
    let side = 0;
    const keys = new Map(apart.instructions.map((unit) => [unit, side++]));
    assert.equal(mergeSiblings(apart, (unit) => keys.get(unit), 16), apart, "on two sides");
    assert.equal(mergeSiblings(apart, () => "device", 3), apart, "four buffers past a limit of three");
    assert.equal(groups(mergeSiblings(apart, () => "device", 4)).length, 1, "within a limit of four");
});
