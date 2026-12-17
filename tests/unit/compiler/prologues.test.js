// Reductions that read through the element-wise work before them (src/core/compiler/prologues.js):
// which reductions get a copy of the work, what the copy holds and where it goes, the second
// fusion that this frees (the group joins the work after the reduction), the join of each
// reduction with its copy, and the copies not made (more bytes read than saved, a product's result
// that would be written out). And the rule of fusion it relies on: recomputed work joins a group of
// the backward pass that plain work joined (src/core/compiler/fusion.js). The kernels are the GPUs'
// (tests/cases/vulkan/fused-reductions.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { copiesForReductions, startReductions } from "../../../src/core/compiler/prologues.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { newGraph } from "../../helpers/helpers.js";

const REDUCTIONS = new Set(["reduceSum", "reduceMean"]);
const startAll = (reduction) => REDUCTIONS.has(reduction.op);
const names = (unit) => (unit.fused ? `${unit.reduction ? `${unit.reduction.op} of ` : ""}fused(${unit.members.map((member) => member.op).join(", ")})` : unit.op);

// Fuses a program as a device does with reductions of work: once, with copies, again, then joined.
function fusedWithCopies(program, finishable) {
    const first = fuse(program, () => true);
    const copied = copiesForReductions(program, first, startAll, finishable);
    if (copied === null) {
        return { first, "second": null };
    }
    return { first, copied, "second": startReductions(fuse(copied.program, () => true, { "keyOf": (instruction) => copied.keys.get(instruction) ?? null }), copied.keys) };
}

// A batch normalization's gradient, as its parts: two sums of work on the gradient and x, and the
// work after them that reads the sums, which reads the same values.
function normalizationGradient() {
    const { graph, ops } = newGraph();
    const dy = ops.select(ops.input("mask", [BATCH, 4, 3], "bool"), ops.input("dy", [BATCH, 4, 3]), 0);
    const centered = ops.div(ops.sub(ops.cast(ops.input("x", [BATCH, 4, 3], "bfloat16"), "float32"), ops.input("mean", [3])), ops.input("deviation", [3]));
    const sumDy = ops.reduceSum(dy, [0, 1], true);
    const sumDyX = ops.reduceSum(ops.mul(dy, centered), [0, 1], true);
    const dx = ops.cast(ops.sub(ops.sub(dy, ops.mul(sumDy, 0.25)), ops.mul(centered, sumDyX)), "bfloat16");
    return buildProgram(graph, { "fetches": [dx] });
}

test("each sum reads a copy of the work it needs, and the group joins the work after the sums: no value of the input's size is written between them", () => {
    const program = normalizationGradient();
    const { first, second } = fusedWithCopies(program);
    // Once: a group writes the masked gradient and its product with x̂ for the sums to read.
    assert.ok(first.instructions.some((unit) => unit.fused && unit.outputs.length >= 2), first.instructions.map(names).join(" | "));
    const units = second.instructions.map(names);
    assert.deepEqual(units.filter((name) => name.startsWith("reduceSum of")), ["reduceSum of fused(select)", "reduceSum of fused(select, cast, sub, div, mul)"]);
    // The last kernel works the gradient and x̂ out again, and writes only dx.
    const last = second.instructions.at(-1);
    assert.equal(last.fused && !last.reduction, true);
    assert.deepEqual(last.outputs, program.fetches);
    assert.ok(last.members.some((member) => member.op === "select") && last.members.some((member) => member.op === "div"), units.join(" | "));
    const full = (index) => second.values[index].shape[0] === BATCH;
    assert.ok(second.instructions.every((unit) => !unit.fused || unit.reduction || unit.outputs.every((output) => !full(output) || program.fetches.includes(output))), units.join(" | "));
});

test("a sum whose copy would read more than twice the bytes of the value it saves, or a result its product would finish, reads the value", () => {
    // The value is bfloat16, 2 bytes; its work reads two float32 values of its size, 8.
    const { graph, ops } = newGraph();
    const narrow = ops.cast(ops.mul(ops.input("a", [4, 6]), ops.input("b", [4, 6])), "bfloat16");
    const wide = buildProgram(graph, { "fetches": [ops.reduceSum(narrow, [0]), ops.exp(narrow)] });
    assert.equal(fusedWithCopies(wide).second, null);

    const built = newGraph();
    const product = built.ops.matmul(built.ops.input("x", [4, 6]), built.ops.input("w", [6, 6]));
    const activated = built.ops.exp(product);
    const step = buildProgram(built.graph, { "fetches": [built.ops.reduceSum(activated, [0]), built.ops.neg(activated)] });
    assert.notEqual(fusedWithCopies(step).second, null, "without a product to finish, the sum reads a copy");
    assert.equal(fusedWithCopies(step, (instruction) => instruction.op === "matmul").second, null, "the product's result is read by its group alone");
});

test("recomputed work joins a group of the backward pass that plain work joined, so that the work after a sum of a copy is one group", () => {
    // x̂ worked out again (recomputed) for a sum of its product with dy, and again for the work
    // after the sum (y = x̂ · 2): before, y could join only groups of recomputed work, and the group
    // that x̂ and the product had made, plain since the product, wrote x̂ out for it.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const forward = ops.exp(x);
    graph.recomputing = true;
    const centered = ops.div(ops.sub(x, 1), 3);
    graph.recomputing = false;
    const dy = ops.input("dy", [BATCH, 4]);
    const total = ops.reduceSum(ops.mul(dy, centered), [0], true);
    graph.recomputing = true;
    const y = ops.mul(centered, 2);
    graph.recomputing = false;
    const dx = ops.mul(ops.sub(y, total), dy);
    const program = buildProgram(graph, { "fetches": [forward, dx] }, { "recompute": true });
    const { second } = fusedWithCopies(program);
    const groups = second.instructions.filter((unit) => unit.fused && !unit.reduction);
    const last = groups.find((unit) => unit.outputs.includes(program.fetches[1]));
    assert.ok(last.members.some((member) => member.op === "div") && last.members.some((member) => member.op === "mul" && member.recomputed), groups.map(names).join(" | "));
    assert.deepEqual(last.inputs.filter((input) => second.values[input].kind === "computed" && second.values[input].shape[0] === BATCH), [], "it reads no value of its size that another group wrote");
    const ofForward = groups.find((unit) => unit.outputs.includes(program.fetches[0]));
    assert.deepEqual(ofForward.members.map((member) => member.op), ["exp"], "the forward pass's group holds no recomputed work");
});
