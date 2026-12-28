// The compiler for the CPU backend: programs, fusion, placement, generated kernels and memory
// planning. Its promise is that compiled steps give bit-for-bit the results of the plain
// interpreter, so most tests here run both and compare exactly. Its kernels are tested in
// compiler-kernels.test.js, whole models in compiler-models.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import "../../../src/backend/js/index.js";
import { canGenerate } from "../../../src/backend/js/emit.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { rewriteProgram } from "../../../src/core/compiler/rewrite.js";
import { DEVICE, HOST, place } from "../../../src/core/compiler/placement.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { compareWithInterpreter, CPU, cpuKernel, newGraph } from "../../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "test-device" });
const options = (extra = {}) => ({ "backend": CPU.name, device, ...extra });

// Runs a step both ways and checks that every result is identical, bit for bit (see
// compareWithInterpreter()). Returns the results of the compiled run as plain arrays.
const runBoth = (graph, step, feeds = {}, extra = {}) => compareWithInterpreter(graph, step, feeds, options(extra));

// --- Programs ---------------------------------------------------------------------------------

test("a program holds only what the step needs", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const unused = ops.input("unused", [3]);
    ops.exp(unused);
    const wanted = ops.exp(x);
    const program = buildProgram(graph, { "fetches": [wanted] });
    assert.deepEqual(program.instructions.map((instruction) => instruction.op), ["exp"]);
    assert.equal(program.values.filter((value) => value.kind === "input").length, 1);
});

test("duplicate work is merged", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const weights = graph.addVariable("weights", [3]);
    // The same expression written twice, with separate reads and constants.
    const first = ops.mul(ops.add(x, ops.read(weights)), 2);
    const second = ops.mul(ops.add(x, ops.read(weights)), 2);
    const program = buildProgram(graph, { "fetches": [ops.sub(first, second)] });
    assert.deepEqual(program.instructions.map((instruction) => instruction.op), ["add", "mul", "sub"]);
    assert.equal(program.values.filter((value) => value.kind === "variable").length, 1);
    // Different attributes are different work.
    const sums = buildProgram(graph, { "fetches": [ops.reduceSum(x, [0]), ops.reduceSum(x, [0], true)] });
    assert.equal(sums.instructions.length, 2);
});

test("work on constants is done while compiling", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    const scale = ops.exp(ops.mul(ops.constant(3), Math.log(2)));
    const program = buildProgram(graph, { "fetches": [ops.mul(x, scale)] });
    assert.deepEqual(program.instructions.map((instruction) => instruction.op), ["mul"]);
    const folded = program.values[program.instructions[0].inputs[1]];
    assert.equal(folded.kind, "constant");
    assert.equal(folded.data[0], Math.fround(Math.exp(Math.fround(Math.fround(3) * Math.fround(Math.log(2))))));
    assert.deepEqual(runBoth(graph, { "fetches": [ops.mul(x, scale)] }, { "x": [[1, 2], [2]] }), [[8, 16]]);
});

test("ops that do nothing are removed, and only when that is exact", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const same = [
        ops.mul(x, 1),
        ops.mul(1, x),
        ops.div(x, 1),
        ops.sub(x, 0),
        ops.neg(ops.neg(x)),
        ops.cast(x, "float32"),
        ops.reshape(x, [BATCH, 2]),
        ops.broadcastTo(x, [BATCH, 2]),
        ops.transpose(ops.transpose(x)),
        ops.stopGradient(x),
        ops.reshape(ops.reshape(ops.reshape(x, [BATCH, 1, 2]), [BATCH, 2, 1]), [BATCH, 2]),
        ops.select(ops.constant(1, [], "bool"), x, 7),
        ops.select(ops.constant(0, [], "bool"), 3, x)
    ];
    const program = buildProgram(graph, { "fetches": same });
    assert.equal(program.instructions.length, 0);
    assert.ok(program.fetches.every((index) => index === program.fetches[0]));

    // These look like no-ops but are not: they change a value, a dtype or a shape.
    const different = [
        ops.add(x, 0),                                  // turns -0 into 0
        ops.mul(x, ops.constant(1, [], "float64")),     // widens to float64
        ops.mul(x, ops.constant([1], [1, 1, 1])),       // adds a dimension
        ops.transpose(ops.transpose(x), [0, 1]),        // the two do not undo each other
        ops.cast(x, "int32"),
        ops.select(ops.constant(1, [], "bool"), 5, x)   // picks one number, which the result broadcasts
    ];
    assert.equal(buildProgram(graph, { "fetches": different }).instructions.length, 7);

    // Two reshapes in a row become one.
    const chained = buildProgram(graph, { "fetches": [ops.reshape(ops.reshape(x, [BATCH, 1, 2]), [BATCH, 2, 1])] });
    assert.equal(chained.instructions.length, 1);

    const feeds = { "x": [[-0, 1.5, NaN, -3], [2, 2]] };
    runBoth(graph, { "fetches": [...same, ...different] }, feeds);
    runBoth(graph, { "fetches": [...same, ...different] }, feeds, { "fusion": false });
});

test("saturating dtypes keep -(-x), because it is not always x", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2], "int4");
    const twice = ops.neg(ops.neg(x));
    assert.equal(buildProgram(graph, { "fetches": [twice] }).instructions.length, 2);
    // -(-8) saturates at 7, and -7 is not -8.
    assert.deepEqual(runBoth(graph, { "fetches": [twice] }, { "x": [[-8, 3], [2], "int4"] }), [[-7, 3]]);
});

// --- Fusion -----------------------------------------------------------------------------------

test("connected element-wise ops become one unit", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const weights = graph.addVariable("weights", [3, 3]);
    const bias = graph.addVariable("bias", [3]);
    const hidden = ops.relu(ops.add(ops.matmul(x, ops.read(weights)), ops.read(bias)));
    const output = ops.mul(ops.exp(ops.neg(hidden)), hidden);
    const program = fuse(buildProgram(graph, { "fetches": [output] }), () => true);

    assert.equal(program.instructions.length, 2);
    const [matmul, group] = program.instructions;
    assert.equal(matmul.op, "matmul");
    assert.equal(group.fused, true);
    assert.deepEqual(group.members.map((member) => member.op), ["add", "relu", "neg", "exp", "mul"]);
    // Only the last value leaves the group.
    assert.equal(group.outputs.length, 1);
    assert.equal(group.inputs.length, 2);
});

test("a value needed outside a group becomes an extra output", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4]);
    const squared = ops.mul(x, x);
    const shifted = ops.add(squared, 1);
    const total = ops.reduceSum(squared);
    const program = fuse(buildProgram(graph, { "fetches": [shifted, total] }), () => true);
    const group = program.instructions.find((unit) => unit.fused);
    assert.equal(group.outputs.length, 2);
    assert.deepEqual(runBoth(graph, { "fetches": [shifted, total] }, { "x": [[1, 2, 3, 4], [4]] }), [[2, 5, 10, 17], [30]]);
});

test("fusion never makes two groups wait for each other", () => {
    // a and b form a group. c reads the sum of a (not element-wise, so outside the group) and
    // b. If c joined the group, the group would need the sum, and the sum needs the group.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const a = ops.exp(x);
    const b = ops.neg(a);
    const sum = ops.broadcastTo(ops.reshape(ops.reduceSum(a), [1]), [3]);
    const c = ops.add(b, sum);
    // A second chain that reads from both sides, to build the case where two groups could
    // come to depend on each other.
    const d = ops.mul(sum, 2);
    const e = ops.add(d, a);
    const f = ops.sub(c, e);
    const program = fuse(buildProgram(graph, { "fetches": [f, c, e] }), () => true);
    assertValidOrder(program);
    runBoth(graph, { "fetches": [f, c, e] }, { "x": [[0.5, -1, 2], [3]] });
});

test("chains that start apart and meet become one unit, unless that makes a cycle", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const y = ops.input("y", [BATCH, 3]);
    // As an optimizer's update: one chain from a gradient, one from a variable, which meet.
    const merged = ops.add(ops.mul(ops.exp(x), 0.5), ops.mul(ops.neg(y), 0.25));
    const program = fuse(buildProgram(graph, { "fetches": [merged] }), () => true);
    assert.equal(program.instructions.length, 1);
    assert.deepEqual(program.instructions[0].members.map((member) => member.op), ["exp", "mul", "neg", "mul", "add"]);
    // Here the second chain reads a sum of the first, which is not element-wise: one group
    // would need the sum, and the sum the group.
    const a = ops.exp(x);
    const apart = ops.add(a, ops.mul(ops.reduceSum(a, [1], true), y));
    const separate = fuse(buildProgram(graph, { "fetches": [apart] }), () => true);
    assertValidOrder(separate);
    assert.equal(separate.instructions.length, 3);
    runBoth(graph, { "fetches": [merged, apart] }, { "x": [[0.5, -1, 2, NaN, -0, 3], [2, 3]], "y": [[1, -0, 4, 2, NaN, -2], [2, 3]] });
});

test("on a GPU, an element-wise composite op is worked out again for its gradient: its forward kernel keeps nothing of its inside", () => {
    // gelu's decomposition (tanh, cubes, ...) between two products, as in a transformer's MLP: its
    // values are emitted again for the gradient, and that copy joins the backward pass's kernel,
    // where the forward kernel kept them for it.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const first = ops.read(graph.addVariable("first", [4, 4]));
    const hidden = ops.matmul(x, first);
    const out = ops.matmul(ops.gelu(hidden), ops.read(graph.addVariable("second", [4, 2])));
    const loss = ops.reduceSum(ops.mul(out, out));
    const [gradient] = gradients(graph, ops, loss, [first]);
    const step = { "fetches": [loss, gradient] };
    const program = fuse(buildProgram(graph, step, { "lower": () => true, "recompute": true }), () => true);
    const groups = program.instructions.filter((unit) => unit.fused);
    const forward = groups.find((group) => group.members.some((member) => member.op === "tanh" && !member.recomputed));
    const backward = groups.find((group) => group.members.some((member) => member.op === "tanh" && member.recomputed));
    assert.ok(forward && backward && forward !== backward, "gelu's tanh in a forward kernel and again in a backward one");
    // The forward kernel gives gelu's result alone, nothing of what is between.
    assert.equal(forward.outputs.length, 1);
    // On the CPU, where it costs more than it saves, the forward pass's values are kept.
    const kept = fuse(buildProgram(graph, step, { "lower": () => true }), () => true);
    assert.equal(kept.instructions.filter((unit) => unit.fused && unit.members.some((member) => member.op === "tanh")).length, 1);
    // Worked out twice, the values are the same: the compiled step is the interpreter's.
    runBoth(graph, step, { "x": [[0.5, -1, 2, -0, NaN, 3, -4, 0.25], [2, 4]] });
});

test("on a GPU, a bfloat16 batch normalization's statistics read x's 16 bits, and its gradient works x̂ out again from them", () => {
    // As a precision plan makes it: x in bfloat16, cast to float32 for the layer, its mean and
    // variance (reduce-widened rewrites them to read x), normalizeWith, and its gradient, which
    // works the normalized x out again (recomputed) through a copy of the cast of its own.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 3], "bfloat16");
    const wide = ops.cast(x, "float32");
    const scale = ops.read(graph.addVariable("scale", [3]));
    const offset = ops.read(graph.addVariable("offset", [3]));
    const [mean, variance] = [ops.reduceMean(wide, [0, 1]), ops.variance(wide, [0, 1])];
    const y = ops.relu(ops.normalizeWith(wide, scale, offset, mean, ops.add(variance, 1e-3), [0, 1]));
    // The next layer reads its bfloat16 cast, as in a bfloat16 model.
    const next = ops.cast(ops.matmul(ops.cast(y, "bfloat16"), ops.constant(new Float32Array(9).fill(0.5), [3, 3], "bfloat16")), "float32");
    const loss = ops.reduceSum(ops.mul(next, next));
    const step = { "fetches": [loss, ...gradients(graph, ops, loss, [scale, offset])] };
    // What a GPU keeps (it has kernels for them).
    const keeps = new Set(["normalizeWith", "variance", "reduceWidened"]);
    const built = buildProgram(graph, step, { "lower": (description) => !keeps.has(description.op), "recompute": true });
    const program = fuse(rewriteProgram(built, { "canRun": (description) => keeps.has(description.op) }), () => true);
    // The mean and the variance read x as it is (and so does the loss's sum of its bfloat16 cast).
    const xIndex = program.values.findIndex((value) => value.kind === "input" && value.name === "x");
    assert.deepEqual(program.instructions.filter((unit) => unit.op === "reduceWidened" && unit.inputs[0] === xIndex).map((unit) => unit.attrs.reduction).sort(), ["mean", "variance"]);
    // The forward pass's kernel writes no float32 value of x's shape for the backward pass: the
    // cast and x̂ are worked out again there (what it writes: the bfloat16 result, relu's mask).
    const forward = program.instructions.find((unit) => unit.fused && unit.members.some((member) => member.op === "normalizeWith"));
    assert.deepEqual(forward.outputs.map((index) => program.values[index].dtype).sort(), ["bfloat16", "bool"]);
    assert.ok(program.instructions.some((unit) => unit.fused && unit.members.some((member) => member.op === "cast" && member.recomputed)), "a recomputed cast of x in the backward pass");
    runBoth(graph, step, { "x": [[0.5, -1, 2, -0, 3, -4, 0.25, 1.5, -2, 0, 1, 2, 0.5, 4, -1, 2.5, 3, -3, 1, 0, 2, -0.5, 1, 1], [2, 4, 3], "bfloat16"] });
});

test("an element-wise op takes a broadcast input as it was, where its result keeps its shape", () => {
    const { graph, ops } = newGraph();
    const column = ops.input("column", [BATCH, 1]);
    const row = ops.input("row", [3]);
    const y = ops.input("y", [BATCH, 3]);
    const small = ops.input("small", [BATCH, 1], "int4");
    const values = ops.input("values", [BATCH, 3], "int4");
    // The broadcasts go, and with them a copy of the full size each.
    const fetches = [
        ops.mul(ops.broadcastTo(column, [BATCH, 3]), y),
        ops.add(y, ops.broadcastTo(row, [BATCH, 3])),
        ops.add(ops.broadcastTo(small, [BATCH, 3]), values)
    ];
    const program = buildProgram(graph, { fetches });
    assert.ok(program.instructions.every((instruction) => instruction.op !== "broadcastTo"), program.instructions.map((instruction) => instruction.op).join(", "));
    // A broadcast that gives the result its shape stays.
    const shaped = ops.div(ops.broadcastTo(column, [BATCH, 3]), 2);
    assert.ok(buildProgram(graph, { "fetches": [shaped] }).instructions.some((instruction) => instruction.op === "broadcastTo"));
    const feeds = {
        "column": [[NaN, -0], [2, 1]],
        "row": [[1, -0, 2.5], [3]],
        "y": [[-0, 3, NaN, 2, -1, 0], [2, 3]],
        "small": [[7, -8], [2, 1], "int4"],
        "values": [[1, -1, 7, -8, 0, 3], [2, 3], "int4"]
    };
    runBoth(graph, { "fetches": [...fetches, shaped] }, feeds);
    runBoth(graph, { "fetches": [...fetches, shaped] }, feeds, { "fusion": false });
});

test("a matmul of transposes reads them as they are (matmulTransposed), exactly as the interpreter", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 5]);
    const g = ops.input("g", [BATCH, 3]);
    const w = ops.input("w", [4, 5]);
    const q = ops.input("q", [BATCH, 4, 2, 3]);
    const k = ops.input("k", [BATCH, 6, 2, 3]);
    const ints = ops.input("ints", [BATCH, 5], "int32");
    const fetches = [
        ops.matmul(ops.transpose(x), g),                                            // a weight's gradient
        ops.matmul(x, ops.transpose(w)),                                            // an input's gradient
        ops.matmul(ops.transpose(q, [0, 2, 1, 3]), ops.transpose(k, [0, 2, 3, 1])),  // attention's scores
        ops.matmul(ops.transpose(ints), ints)                                       // int32 products wrap
    ];
    const random = new Random(9, "transposed");
    const numbers = (count) => Array.from({ "length": count }, (_, index) => (index % 7 === 3 ? -0 : random.normal()));
    const feeds = {
        "x": [[NaN, ...numbers(14)], [3, 5]],
        "g": [numbers(9), [3, 3]],
        "w": [numbers(20), [4, 5]],
        "q": [numbers(72), [3, 4, 2, 3]],
        "k": [numbers(108), [3, 6, 2, 3]],
        "ints": [Array.from({ "length": 15 }, () => random.below(2 ** 32) - 2 ** 31), [3, 5], "int32"]
    };
    const executable = new Executable(graph, { fetches }, options());
    const nodes = executable.plan(3).nodes;
    // The float32 products of matrices read their transposes in place on every CPU backend, and
    // on "wasm" those of a batch too; the others are made first, by the "js" kernel.
    const inPlace = cpuKernel("matmulTransposed");
    assert.deepEqual(nodes.map((node) => `${node.op}:${node.kernel}`), [inPlace, inPlace, inPlace, "js.matmulTransposed.rows"].map((kernel) => `matmulTransposed:${kernel}`));
    executable.dispose();
    runBoth(graph, { fetches }, feeds);
    // A kernel forced for matmul keeps the transposes and the products apart.
    const forced = new Executable(graph, { fetches }, options({ "kernels": { "matmul": "js.matmul.reference" } }));
    assert.ok(forced.plan(3).nodes.some((node) => node.op === "transpose"));
    forced.dispose();
    runBoth(graph, { fetches }, feeds, { "kernels": { "matmul": "js.matmul.reference" } });
});

test("reduceMaxGrad, the gradient of reduceMax, is one kernel with the decomposition's values", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 6]);
    // Max pooling's windows of 2 x 2, the last axis kept, and everything.
    const cases = [[ops.reshape(x, [BATCH, 2, 2, 3, 2]), [2, 4], false], [x, [2], true], [x, null, false]];
    const fetches = cases.map(([value, axes, keepDims]) => {
        const y = ops.reduceMax(value, axes, keepDims);
        return ops.reduceMaxGrad(value, y, ops.add(ops.mul(y, 0.5), 1), axes, keepDims);
    });
    const executable = new Executable(graph, { fetches }, options());
    const kernels = executable.plan(2).nodes.filter((node) => node.op === "reduceMaxGrad").map((node) => node.kernel);
    assert.deepEqual(kernels, new Array(3).fill(cpuKernel("reduceMaxGrad")));
    executable.dispose();
    // Ties share the gradient, NaN counts among the largest, and signed zeros tie.
    const values = [3, 3, 1, -0, 0, 2, NaN, 1, 5, 5, 5, -1, 2, 7, 7, 0, -0, 0, 4, 4, 4, 4, 1, 2];
    runBoth(graph, { fetches }, { "x": [[...values, ...values.map((value) => -value)], [2, 4, 6]] });
});

test("attention and its gradient are one kernel each, with their decompositions' values", () => {
    const { graph, ops } = newGraph();
    const fetches = [];
    // Attention and its gradients, for float32 and float64 sequences.
    const attend = (dtype, [steps, positions, heads, keyDim, valueDim], mask, causal) => {
        const name = `${dtype}-${fetches.length}`;
        const q = ops.input(`q${name}`, [BATCH, steps, heads, keyDim], dtype);
        const k = ops.input(`k${name}`, [BATCH, positions, heads, keyDim], dtype);
        const v = ops.input(`v${name}`, [BATCH, positions, heads, valueDim], dtype);
        const g = ops.input(`g${name}`, [BATCH, steps, heads, valueDim], dtype);
        const allowed = mask === null ? ops.constant(1, [], "bool") : ops.input(`mask${name}`, mask, "bool");
        const output = ops.attention(q, k, v, allowed, causal);
        fetches.push(output, ops.attentionGrad(q, k, v, allowed, output, g, causal));
    };
    for (const dtype of ["float32", "float64"]) {
        // Self-attention with the causal mask; a longer sequence with a mask per position, which
        // hides every position of the second sample; a mask per step and position and the causal
        // mask, which leave some steps nothing; a shorter one.
        attend(dtype, [4, 4, 2, 3, 2], null, true);
        attend(dtype, [4, 5, 2, 3, 2], [BATCH, 1, 1, 5], false);
        attend(dtype, [4, 5, 1, 2, 3], [BATCH, 1, 4, 5], true);
        attend(dtype, [5, 3, 3, 2, 2], [BATCH, 3, 5, 3], false);
    }
    const executable = new Executable(graph, { fetches }, options());
    const kernels = new Set(executable.plan(2).nodes.filter((node) => node.op.startsWith("attention")).map((node) => `${node.op}:${node.kernel}`));
    assert.deepEqual([...kernels].sort(), ["attention", "attentionGrad"].map((op) => `${op}:${cpuKernel(op)}`));
    executable.dispose();
    const random = new Random(41, "attention");
    const feeds = {};
    for (const input of graph.nodes.filter((node) => node.op === "input")) {
        const { shape, dtype } = input.outputs[0];
        const size = 2 * shape.slice(1).reduce((a, b) => a * b, 1);
        const values = dtype === "bool"
            // Every position of the second sample hidden; otherwise a third.
            ? Array.from({ "length": size }, (_, index) => (index >= size / 2 && shape[2] === 1 ? 0 : (random.below(3) === 0 ? 0 : 1)))
            : Array.from({ "length": size }, (_, index) => (index % 11 === 5 ? -0 : random.normal()));
        feeds[input.attrs.name] = [values, [2, ...shape.slice(1)], dtype];
    }
    // A NaN reaches a result and every gradient of its head.
    feeds["vfloat32-2"][0][3] = NaN;
    runBoth(graph, { fetches }, feeds);
});

// True if every unit comes after the units that make its inputs.
function assertValidOrder(program) {
    const made = new Set(program.values.map((value, index) => (value.kind === "computed" ? null : index)).filter((index) => index !== null));
    for (const unit of program.instructions) {
        for (const input of unit.inputs) {
            assert.ok(made.has(input), `input ${input} of ${unit.fused ? "a fused group" : unit.op} is not made yet`);
        }
        (unit.fused ? unit.members.map((member) => member.output) : [unit.output]).forEach((output) => made.add(output));
    }
}

test("fusion keeps apart what runs in different places, and splits groups to a kernel's limit", () => {
    const { graph, ops } = newGraph();
    const inputs = Array.from({ "length": 7 }, (_, index) => ops.input(`x${index}`, [BATCH, 2]));
    const total = inputs.reduce((sum, input) => ops.add(sum, input));
    const program = buildProgram(graph, { "fetches": [total] });

    // 7 inputs and 1 output do not fit a kernel that binds 4 buffers: the chain is cut into
    // parts that do, each passing its sum on to the next.
    const split = fuse(program, () => true, { "limitOf": () => 4 });
    assert.equal(split.instructions.length, 3);
    for (const unit of split.instructions) {
        assert.ok(unit.fused && unit.inputs.length + unit.outputs.length <= 4);
    }
    assert.equal(split.instructions.flatMap((unit) => unit.members).length, 6);
    assertValidOrder(split);

    // Instructions with different keys (the host and a GPU) never share a group.
    const keyed = fuse(program, () => true, { "keyOf": (instruction) => (program.instructions.indexOf(instruction) < 2 ? HOST : DEVICE) });
    assert.deepEqual(keyed.instructions.map((unit) => unit.members.length), [2, 4]);
    assertValidOrder(keyed);
});

test("placement: a GPU leaves float64, and small work on values the host has, to the host", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const weights = graph.addVariable("weights", [4, 4]);
    const moment = graph.addVariable("moment", [4]);
    const counter = graph.addVariable("counter", [], { "dtype": "int32" });
    const product = ops.matmul(x, ops.read(weights));
    const loss = ops.reduceSum(ops.cast(product, "float64"));
    ops.assign(counter, ops.add(ops.read(counter), 1));
    ops.assign(moment, ops.add(ops.mul(ops.read(moment), 0.5), ops.reduceSum(product, [0])));
    const program = buildProgram(graph, { "fetches": [loss], "assigns": graph.nodes.filter((node) => node.op === "assign") });

    const canStore = (dtype) => ["float32", "int32", "uint32", "bool"].includes(dtype);
    const canRun = (instruction) => [instruction.output, ...instruction.inputs].every((index) => canStore(program.values[index].dtype));
    const location = place(program, { canRun, canStore });
    const where = (op, dtype) => program.instructions
        .map((instruction, position) => (instruction.op === op && program.values[instruction.output].dtype === dtype ? location[position] : null))
        .filter((found) => found !== null);
    assert.deepEqual(where("matmul", "float32"), [DEVICE]);
    // float64, which a GPU cannot hold.
    assert.deepEqual(where("cast", "float64"), [HOST]);
    assert.deepEqual(where("reduceSum", "float64"), [HOST]);
    // A scalar from a small variable and a constant.
    assert.deepEqual(where("add", "int32"), [HOST]);
    // The moment is small too, but it is assigned from work on the GPU, so it lives there,
    // and its update runs there.
    assert.deepEqual(where("mul", "float32"), [DEVICE]);
    assert.deepEqual(where("add", "float32"), [DEVICE]);
    assert.deepEqual(where("reduceSum", "float32"), [DEVICE]);

    // A forced location wins.
    const forced = place(program, { canRun, canStore, "forced": (instruction) => (instruction.op === "matmul" ? HOST : undefined) });
    assert.equal(forced[program.instructions.findIndex((instruction) => instruction.op === "matmul")], HOST);
});

test("placement: a small accumulator that only its update reads (a metric's sum) is updated on the host, also on a GPU that holds float64", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const weights = graph.addVariable("weights", [4, 4]);
    const total = graph.addVariable("total", [], { "dtype": "float64" });
    const scale = graph.addVariable("scale", [], { "dtype": "float64" });
    const product = ops.matmul(x, ops.read(weights));
    const sum = ops.reduceSum(ops.cast(product, "float64"));
    // An accumulator: only its own update reads it.
    ops.assign(total, ops.add(ops.read(total), sum));
    // Not one: the step reads it elsewhere too.
    const scaled = ops.mul(ops.read(scale), sum);
    ops.assign(scale, ops.add(ops.read(scale), sum));
    const program = buildProgram(graph, { "fetches": [scaled], "assigns": graph.nodes.filter((node) => node.op === "assign") });
    const location = place(program, { "canRun": () => true, "canStore": () => true });
    const where = (op, dtype) => program.instructions
        .map((instruction, position) => (instruction.op === op && program.values[instruction.output].dtype === dtype ? location[position] : null))
        .filter((found) => found !== null);
    assert.deepEqual(where("matmul", "float32"), [DEVICE]);
    // The batch's sum on the GPU, read back with the step's results; the accumulator's update on the host.
    assert.deepEqual(where("reduceSum", "float64"), [DEVICE]);
    assert.deepEqual(where("add", "float64"), [HOST, DEVICE]);
    assert.deepEqual(where("mul", "float64"), [DEVICE]);
});

test("placement: a reshape of an input that only the GPU reads runs there, so that an input fed on the GPU is not read back for it", () => {
    const { graph, ops } = newGraph();
    const weights = graph.addVariable("weights", [4, 4]);
    // The reshape that drops a batch of one (a graph network's sample), read on the GPU.
    const x = ops.input("x", [1, 6, 4]);
    const product = ops.matmul(ops.reshape(x, [6, 4]), ops.read(weights));
    // One that work on the host reads (float64, which the GPU cannot hold), and one fetched.
    const y = ops.input("y", [1, 6, 4]);
    const wide = ops.reduceSum(ops.cast(ops.reshape(y, [6, 4]), "float64"));
    const z = ops.input("z", [1, 6, 4]);
    const kept = ops.reshape(z, [6, 4]);
    const program = buildProgram(graph, { "fetches": [product, wide, kept] });
    const canStore = (dtype) => dtype !== "float64";
    const canRun = (instruction) => [instruction.output, ...instruction.inputs].every((index) => canStore(program.values[index].dtype));
    const location = place(program, { canRun, canStore });
    const reshapeOf = (name) => {
        const input = program.values.findIndex((value) => value.kind === "input" && value.name === name);
        return location[program.instructions.findIndex((instruction) => instruction.op === "reshape" && instruction.inputs[0] === input)];
    };
    assert.equal(reshapeOf("x"), DEVICE);
    assert.equal(reshapeOf("y"), HOST);
    assert.equal(reshapeOf("z"), HOST);
    assert.equal(location[program.instructions.findIndex((instruction) => instruction.op === "matmul")], DEVICE);
});

test("placement: an input fed on the GPU counts as being there, so a reduction of it to a scalar runs there", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4096]);
    const program = buildProgram(graph, { "fetches": [ops.reduceSum(x), ops.reduceSum(ops.input("y", [4096]))] });
    const sums = program.instructions.flatMap((instruction, position) => (instruction.op === "reduceSum" ? [position] : []));
    // Small work whose inputs are on the host stays there: fed inputs count as on the host.
    const onHost = place(program, { "canRun": () => true, "canStore": () => true });
    assert.deepEqual(sums.map((position) => onHost[position]), [HOST, HOST]);
    // An input that every run feeds as a tensor on the GPU is there (eager ops, Computations).
    const fed = place(program, { "canRun": () => true, "canStore": () => true, "inputsOnDevice": new Set(["x"]) });
    assert.deepEqual(sums.map((position) => fed[position]), [DEVICE, HOST]);
});

test("generated kernels match the reference bit for bit, for every op and dtype", { "skip": !canGenerate() }, () => {
    const dtypes = ["float32", "float64", "float16", "int32", "int16", "int8", "uint32", "uint16", "uint8", "bool"];
    const samples = [0, -0, 1, -1, 0.5, -2.75, 3, 127, 128, -129, 255, 256, 65535, 70000, -70000, 2 ** 31, NaN, Infinity, -Infinity, 1e-30, 0.1];
    for (const left of dtypes) {
        for (const right of ["float32", "int32", "uint8", "bool", left]) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [samples.length], left);
            const b = ops.input("b", [samples.length], right);
            const condition = ops.greater(a, b);
            const fetches = [
                ops.add(a, b), ops.sub(a, b), ops.mul(a, b), ops.div(a, b), condition,
                ops.maximum(a, b), ops.minimum(a, b),
                ops.neg(a), ops.abs(a), ops.relu(a), ops.sqrt(a), ops.exp(a), ops.log(a), ops.tanh(a),
                ops.select(condition, a, b), ops.select(condition, 1, b),
                ...dtypes.map((dtype) => ops.cast(a, dtype)),
                // Chains, so that intermediate values are rounded as the reference rounds them.
                ops.mul(ops.add(ops.mul(a, b), a), 0.1),
                ops.cast(ops.div(ops.sub(a, b), 3), left),
                ops.neg(ops.abs(ops.sub(ops.cast(a, "int8"), ops.cast(b, "uint8")))),
                ops.tanh(ops.mul(ops.maximum(a, ops.minimum(b, 2)), 0.3))
            ];
            const reversed = [...samples].reverse();
            runBoth(graph, { fetches }, { "a": [samples, [samples.length], left], "b": [reversed, [samples.length], right] });
        }
    }
});

test("generated kernels broadcast: scalars, rows, columns and the batch dimension", () => {
    const { graph, ops } = newGraph();
    const matrix = ops.input("matrix", [BATCH, 3]);
    const row = ops.input("row", [3]);
    const column = ops.input("column", [BATCH, 1]);
    const scalar = ops.input("scalar", []);
    const result = ops.relu(ops.sub(ops.mul(ops.add(matrix, row), column), scalar));
    const program = fuse(buildProgram(graph, { "fetches": [result] }), () => true);
    assert.equal(program.instructions.length, 1);

    const feedsFor = (batch) => ({
        "matrix": [Array.from({ "length": batch * 3 }, (_, index) => index - 2), [batch, 3]],
        "row": [[10, 20, 30], [3]],
        "column": [Array.from({ "length": batch }, (_, index) => index + 1), [batch, 1]],
        "scalar": [[5], []]
    });
    // Rows [-2, -1, 0] and [1, 2, 3], plus [10, 20, 30], times 1 and 2, minus 5.
    assert.deepEqual(runBoth(graph, { "fetches": [result] }, feedsFor(2)), [[3, 14, 25, 17, 39, 61]]);
    runBoth(graph, { "fetches": [result] }, feedsFor(5));
});

test("tanh, maximum and minimum join generated code, bit for bit as the reference", { "skip": !canGenerate() }, () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const row = ops.input("row", [4], "float16");
    const result = ops.tanh(ops.minimum(ops.maximum(ops.mul(x, 2), row), 1.5));
    const executable = new Executable(graph, { "fetches": [result] }, options());
    assert.deepEqual(executable.plan(2).nodes.map((node) => `${node.op}:${node.kernel}`), ["fused(mul, maximum, minimum, tanh):js.generated"]);
    executable.dispose();
    runBoth(graph, { "fetches": [result] }, {
        "x": [[-0, 0.3, NaN, 2, -Infinity, 0.5, -3, 1e-9], [2, 4]],
        "row": [[0, -0, 1, -2], [4], "float16"]
    });
});

test("random element-wise graphs: compiled equals interpreted", () => {
    const random = new Random(11, "fuzz");
    const unary = ["neg", "abs", "relu", "sqrt", "exp", "log", "tanh"];
    const binary = ["add", "sub", "mul", "div", "maximum", "minimum"];
    for (let trial = 0; trial < 40; trial++) {
        const { graph, ops } = newGraph();
        const pool = [ops.input("a", [BATCH, 4]), ops.input("b", [4]), ops.input("c", [BATCH, 1], "int32")];
        for (let step = 0; step < 12; step++) {
            const pick = () => pool[random.below(pool.length)];
            const kind = random.below(5);
            if (kind === 0) {
                pool.push(ops[unary[random.below(unary.length)]](pick()));
            } else if (kind === 1) {
                pool.push(ops.select(ops.greater(pick(), pick()), pick(), pick()));
            } else if (kind === 2) {
                // A non-element-wise op in between.
                pool.push(ops[random.below(2) === 0 ? "reduceSum" : "reduceMax"](pick(), [-1], true));
            } else {
                pool.push(ops[binary[random.below(binary.length)]](pick(), random.below(3) === 0 ? random.below(5) - 2 : pick()));
            }
        }
        const fetches = pool.slice(-4);
        const feeds = {
            "a": [Array.from({ "length": 12 }, () => random.normal() * 3), [3, 4]],
            "b": [Array.from({ "length": 4 }, () => random.normal()), [4]],
            "c": [[-2, 0, 3], [3, 1], "int32"]
        };
        runBoth(graph, { fetches }, feeds);
    }
});

// --- Memory -----------------------------------------------------------------------------------

test("a step allocates once per batch size, and reuses buffers within the step", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64]);
    // A chain of non-fusable steps of the same size: two buffers are enough, however long it is.
    let value = x;
    for (let i = 0; i < 6; i++) {
        value = ops.transpose(ops.transpose(value, [1, 0]), [1, 0]);
        value = ops.broadcastTo(ops.reduceSum(value, [1], true), [BATCH, 64]);
    }
    const executable = new Executable(graph, { "fetches": [value] }, options());
    const before = gw.memory().bytes["test-device"] ?? 0;

    using four = new Tensor(new Float32Array(4 * 64).fill(1), [4, 64]);
    executable.run({ "feeds": { "x": four } })[0].dispose();
    const afterFirst = gw.memory().bytes["test-device"];
    assert.ok(afterFirst > before);
    // 12 instructions, but far less memory than 12 full results (each 4 * 64 * 4 = 1024 bytes).
    const plan = executable.plan(4);
    assert.equal(plan.nodes.length, 12);
    assert.equal(plan.peakMemory, afterFirst - before);
    assert.ok(plan.peakMemory <= 2 * 1024 + 16, `peak memory ${plan.peakMemory}`);

    // Running again allocates nothing; another batch size gets its own plan.
    executable.run({ "feeds": { "x": four } })[0].dispose();
    assert.equal(gw.memory().bytes["test-device"], afterFirst);
    using two = new Tensor(new Float32Array(2 * 64).fill(1), [2, 64]);
    executable.run({ "feeds": { "x": two } })[0].dispose();
    assert.ok(gw.memory().bytes["test-device"] > afterFirst);

    executable.dispose();
    assert.equal(gw.memory().bytes["test-device"] ?? 0, before);
});

test("results are copies: a later run does not change an earlier result", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    const executable = new Executable(graph, { "fetches": [ops.mul(x, 2), ops.reshape(x, [1, 2])] }, options());
    using first = new Tensor([1, 2], [2]);
    using second = new Tensor([10, 20], [2]);
    const [doubled, reshaped] = executable.run({ "feeds": { "x": first } });
    executable.run({ "feeds": { "x": second } }).forEach((tensor) => tensor.dispose());
    assert.deepEqual(Array.from(doubled[VALUES]), [2, 4]);
    assert.deepEqual(Array.from(reshaped[VALUES]), [1, 2]);
    assert.deepEqual(reshaped.shape, [1, 2]);
    doubled.dispose();
    reshaped.dispose();
    executable.dispose();
});

test("variables: reads see the start of the step, and swaps work", () => {
    const { graph, ops } = newGraph();
    const a = graph.addVariable("a", [2], { "initialValue": [1, 2] });
    const b = graph.addVariable("b", [2], { "initialValue": [3, 4] });
    ops.assign(a, ops.read(b));
    ops.assign(b, ops.add(ops.read(a), 10));
    const assigns = graph.nodes.filter((node) => node.op === "assign");
    runBoth(graph, { "fetches": [ops.read(a), ops.read(b)], assigns });
});

test("feeds are checked like in the interpreter", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const weights = graph.addVariable("weights", [2]);
    const executable = new Executable(graph, { "fetches": [ops.add(x, ops.read(weights))] }, options());
    using wrong = new Tensor([1, 2, 3], [1, 3]);
    using right = new Tensor([1, 2], [1, 2]);
    assert.throws(() => executable.run({ "feeds": { "x": wrong }, "variables": new VariableStore(graph) }), /Input "x" expects shape \[batch, 2\], but got \[1, 3\]/);
    assert.throws(() => executable.run({ "feeds": {}, "variables": new VariableStore(graph) }), /Input "x" needs a Tensor/);
    assert.throws(() => executable.run({ "feeds": { "y": right } }), /no input named "y"/);
    assert.throws(() => executable.run({ "feeds": { "x": right } }), /no variable store was given/);
    assert.throws(() => new Executable(graph, { "fetches": [newGraph().ops.input("z", [1])] }, options()), /value of the graph that is run/);
    executable.dispose();
});
