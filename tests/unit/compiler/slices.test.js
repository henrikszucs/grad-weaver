// The compiler's simplification of a slice of a concat (src/core/compiler/program/simplify.js): a
// slice that is one of the concat's parts, along its axis (as attentionGrad's decomposition joins
// its three gradients and attention's gradient rule cuts them apart), is that part, exactly, as
// the interpreter gives it; a slice across parts, of part of one, or along another axis stays.

import assert from "node:assert/strict";
import { test } from "node:test";
import "../../../src/index.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { compareWithInterpreter, CPU, newGraph } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "test-slices" });

test("a slice that is one of a concat's parts is that part; across parts, of a part or along another axis it stays", () => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 2, 3], "bfloat16");
    const b = ops.input("b", [BATCH, 4, 3], "bfloat16");
    const c = ops.input("c", [BATCH, 1, 3], "bfloat16");
    const joined = ops.concat([ops.neg(a), ops.neg(b), ops.neg(c)], 1);
    // Each part, the last one by a negative axis: the negations themselves.
    const parts = [ops.slice(joined, 1, 0, 2), ops.slice(joined, 1, 2, 4), ops.slice(joined, -2, 6, 1)];
    const program = buildProgram(graph, { "fetches": parts });
    assert.deepEqual(program.instructions.map((instruction) => instruction.op), ["neg", "neg", "neg"]);
    // Two parts at once, part of one, and along another axis: the concat and the slices stay.
    const kept = [ops.slice(joined, 1, 0, 6), ops.slice(joined, 1, 2, 3), ops.slice(joined, 2, 0, 2)];
    const counted = buildProgram(graph, { "fetches": kept }).instructions.map((instruction) => instruction.op);
    assert.deepEqual(counted.filter((op) => op === "slice").length, 3);
    assert.ok(counted.includes("concat"));
    const values = (count) => Array.from({ "length": count }, (_, k) => [-0, 1.5, NaN, -Infinity, 3.140625, 1e30][k % 6] * (k % 4 === 3 ? -1 : 1));
    const feeds = { "a": [values(12), [2, 2, 3], "bfloat16"], "b": [values(24), [2, 4, 3], "bfloat16"], "c": [values(6), [2, 1, 3], "bfloat16"] };
    compareWithInterpreter(graph, { "fetches": [...parts, ...kept] }, feeds, { "backend": CPU.name, device });
});
