// Statistics (src/core/compiler/statistics.js): a mean and a variance of one value over the same
// axes join into one unit of two results in the place of the first of them, where the device says
// it can; a variance of another value, other axes, or kept dimensions apart stay apart.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { joinStatistics } from "../../../src/core/compiler/statistics.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { newGraph } from "../../helpers/helpers.js";

const fused = (graph, fetches) => fuse(buildProgram(graph, { fetches }), () => true);

test("a mean and a variance of one value over the same axes join into one unit of two results in the first one's place, the variance first or the mean", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 6]);
    const mean = ops.reduceMean(x, [0, 1]);
    const between = ops.exp(ops.input("other", [3]));
    const variance = ops.variance(x, [0, 1]);
    const program = fused(graph, [mean, between, variance]);
    assert.equal(joinStatistics(program, () => false), program, "nothing where the device cannot");
    const joined = joinStatistics(program, () => true);
    const units = joined.instructions.filter((unit) => unit.statistics);
    assert.equal(units.length, 1);
    const [unit] = units;
    assert.deepEqual(unit.members.map((member) => member.op), ["reduceMean", "variance"]);
    assert.deepEqual(unit.inputs, [program.instructions.find((each) => each.op === "reduceMean").inputs[0]]);
    assert.deepEqual(unit.outputs, [program.fetches[0], program.fetches[2]]);
    assert.ok(joined.instructions.indexOf(unit) < joined.instructions.findIndex((each) => each.fused && !each.statistics), "in the mean's place, before the work between");
    assert.equal(joined.instructions.filter((each) => each.op === "variance" || each.op === "reduceMean").length, 0);
    // The variance first: the unit in its place.
    const swapped = { ...program, "instructions": [...program.instructions].reverse() };
    const [first] = joinStatistics(swapped, () => true).instructions;
    assert.ok(first.statistics, "the joined unit first, where the variance was");
});

test("a variance of another value, over other axes, or keeping its dimensions where the mean drops them stays apart", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 6]);
    const y = ops.input("y", [BATCH, 4, 6]);
    const fetches = [ops.reduceMean(x, [0, 1]), ops.variance(y, [0, 1]), ops.variance(x, [0]), ops.variance(x, [0, 1], true)];
    const program = fused(graph, fetches);
    assert.equal(joinStatistics(program, () => true), program);
});
