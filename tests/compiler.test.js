// The compiler for the "js" backend: programs, fusion, generated kernels, memory planning and
// kernel selection. Its promise is that compiled steps give bit-for-bit the results of the
// plain interpreter, so most tests here run both and compare exactly.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import js from "../src/backend/js/index.js";
import { canGenerate } from "../src/backend/js/emit.js";
import { listKernels, registerKernel, selectKernel } from "../src/backend/kernels.js";
import { fuse } from "../src/core/compiler/fusion.js";
import { DEVICE, HOST, place } from "../src/core/compiler/placement.js";
import { buildProgram } from "../src/core/compiler/program/index.js";
import { listRewrites, registerRewrite } from "../src/core/compiler/rewrite.js";
import { BATCH } from "../src/core/graph/batch.js";
import { deserializeGraph, hashGraph, serializeGraph } from "../src/core/graph/serialize.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { VariableStore } from "../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { buildModel, LEARNING_RATE, RANDOM_STEP } from "../src/model/build/index.js";
import { assertClose, assertSameValues, CPU, newGraph, productKernel } from "./helpers.js";

const { Dataset } = gw.data;

const device = await CPU.module.createDevice({ "resource": "test-device" });
const options = (extra = {}) => ({ "backend": CPU.name, device, ...extra });

// Runs a step both ways and checks that every result is identical, bit for bit.
// Returns the results of the compiled run as plain arrays.
function runBoth(graph, step, feeds = {}, extra = {}) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, dtype ? { dtype } : {})]));
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, step, options(extra));

    const results = [];
    for (let round = 0; round < 2; round++) {
        const expected = run(graph, { "feeds": tensors, "fetches": step.fetches ?? [], "variables": reference, "assign": step.assigns ?? [] });
        const actual = executable.run({ "feeds": tensors, "variables": compiled });
        assert.equal(actual.length, expected.length);
        actual.forEach((tensor, index) => {
            assert.deepEqual(tensor.shape, expected[index].shape);
            assert.equal(tensor.dtype, expected[index].dtype);
            assertSameValues(tensor[VALUES], expected[index][VALUES], `fetch ${index}, round ${round}`);
        });
        for (const name of graph.variables.keys()) {
            assertSameValues(compiled.get(name).data, reference.get(name).data, `variable ${name}, round ${round}`);
        }
        results.push(actual.map((tensor) => Array.from(tensor[VALUES])));
        [...actual, ...expected].forEach((tensor) => tensor.dispose());
    }
    executable.dispose();
    Object.values(tensors).forEach((tensor) => tensor.dispose());
    return results[0];
}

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
        ops.reshape(ops.reshape(ops.reshape(x, [BATCH, 1, 2]), [BATCH, 2, 1]), [BATCH, 2])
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
        ops.cast(x, "int32")
    ];
    assert.equal(buildProgram(graph, { "fetches": different }).instructions.length, 6);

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
    // The float32 products of matrices read their transposes in place on every CPU backend; the
    // others are made first, by the "js" kernel.
    const inPlace = productKernel("matmulTransposed");
    assert.deepEqual(nodes.map((node) => `${node.op}:${node.kernel}`), [inPlace, inPlace, "js.matmulTransposed.rows", "js.matmulTransposed.rows"].map((kernel) => `matmulTransposed:${kernel}`));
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
    assert.deepEqual(kernels, new Array(3).fill("js.reduceMaxGrad.groups"));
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
    assert.deepEqual([...kernels].sort(), ["attention:js.attention.heads", "attentionGrad:js.attentionGrad.heads"]);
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

// --- Kernels ----------------------------------------------------------------------------------

test("every op has a general \"js\" kernel, and matmul has a faster one", () => {
    const names = listKernels("js").map((kernel) => kernel.name);
    for (const op of ["add", "matmul", "reduceSum", "transpose", "cast", "select", "dim", "broadcastTo"]) {
        assert.ok(names.includes(`js.${op}.reference`), op);
    }
    // Passthrough ops need no kernel: their result is their input's memory.
    assert.ok(!names.includes("js.reshape.reference"));
    assert.ok(names.includes("js.matmul.rows"));

    const node = { "op": "matmul", "attrs": {}, "inputs": [{ "shape": [2, 3], "dtype": "float32" }, { "shape": [3, 2], "dtype": "float32" }], "output": { "shape": [2, 2], "dtype": "float32" } };
    assert.equal(selectKernel(node, "js", device).name, "js.matmul.rows");
    assert.equal(selectKernel(node, "js", device, { "matmul": "js.matmul.reference" }).name, "js.matmul.reference");
    assert.throws(() => selectKernel(node, "js", device, { "matmul": "js.add.reference" }), /cannot run op "matmul" here. Kernels that can: js.matmul.reference, js.matmul.rows/);
    assert.throws(() => selectKernel(node, "nowhere", device), /Backend "nowhere" has no kernel for op "matmul"/);
});

test("the fast matmul kernel matches the reference bit for bit", () => {
    const random = new Random(3, "matmul");
    for (const dtype of ["float32", "float64", "int32", "uint8", "fp8_e4m3"]) {
        for (const [rows, inner, columns] of [[1, 1, 1], [3, 5, 2], [7, 4, 9], [2, 0, 3], [0, 3, 2]]) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [rows, inner], dtype);
            const b = ops.input("b", [inner, columns], dtype);
            const product = ops.matmul(a, b);
            const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 50));
            runBoth(graph, { "fetches": [product] }, {
                "a": [numbers(rows * inner), [rows, inner], dtype],
                "b": [numbers(inner * columns), [inner, columns], dtype]
            });
        }
    }
});

test("the fast matmul kernel matches the reference for a matrix applied to the last axis and for batches of products", () => {
    const random = new Random(4, "batched matmul");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 50));
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    for (const dtype of ["float32", "float64", "int32", "fp8_e4m3"]) {
        for (const [aShape, bShape] of [[[2, 3, 4], [4, 5]], [[2, 2, 3, 4], [2, 2, 4, 3]], [[3, 1, 4], [3, 4, 2]], [[2, 0, 3], [3, 2]], [[2, 3, 4], [2, 4, 0]]]) {
            const { graph, ops } = newGraph();
            const product = ops.matmul(ops.input("a", aShape, dtype), ops.input("b", bShape, dtype));
            runBoth(graph, { "fetches": [product] }, { "a": [numbers(count(aShape)), aShape, dtype], "b": [numbers(count(bShape)), bShape, dtype] });
        }
        // With the batch dimension: steps of a sequence times a matrix, and a product per sample.
        const { graph, ops } = newGraph();
        const sequence = ops.input("sequence", [BATCH, 3, 4], dtype);
        const fetches = [ops.matmul(sequence, ops.input("matrix", [4, 2], dtype)), ops.matmul(sequence, ops.input("own", [BATCH, 4, 5], dtype))];
        runBoth(graph, { fetches }, {
            "sequence": [numbers(24), [2, 3, 4], dtype],
            "matrix": [numbers(8), [4, 2], dtype],
            "own": [numbers(40), [2, 4, 5], dtype]
        });
    }
});

test("the products in blocks: full blocks, leftover rows and columns, transposes read where they are, bit for bit", () => {
    const random = new Random(12, "blocks");
    // An infinity first, then NaN now and then: a term added twice or not at all shows.
    const numbers = (count) => Array.from({ "length": count }, (_, index) => (index === 0 ? Infinity : random.below(25) === 0 ? NaN : random.normal() * 50));
    for (const dtype of ["float32", "float64", "int16", "fp8_e4m3", "int32"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 10], dtype);
        const g = ops.input("g", [BATCH, 7], dtype);
        const w = ops.input("w", [6, 10], dtype);
        const m = ops.input("m", [10, 9], dtype);
        const bias = ops.input("bias", [9], dtype);
        const sequence = ops.input("sequence", [BATCH, 5, 10], dtype);
        const fetches = [
            ops.matmul(x, ops.transpose(w)),            // [9, 6]: the right operand transposed
            ops.matmul(ops.transpose(x), g),            // [10, 7]: the left operand transposed
            ops.matmul(ops.transpose(g), x),            // [7, 10]
            ops.matmul(sequence, ops.transpose(w)),     // a sequence's rows times a transposed matrix
            ops.relu(ops.add(ops.matmul(x, m), bias))   // a Dense layer
        ];
        runBoth(graph, { fetches }, {
            "x": [numbers(90), [9, 10], dtype],
            "g": [numbers(63), [9, 7], dtype],
            "w": [numbers(60), [6, 10], dtype],
            "m": [numbers(90), [10, 9], dtype],
            "bias": [numbers(9), [9], dtype],
            "sequence": [numbers(450), [9, 5, 10], dtype]
        });
    }
});

test("a step that a backend cannot run fails when it is compiled", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const fetches = [ops.reduceSum(ops.matmul(x, ops.transpose(ops.reduceMean(x, [0], true))))];
    // A backend with nothing registered for these ops.
    assert.throws(() => new Executable(graph, { fetches }, { "backend": "empty", device }), /Backend "empty" has no general kernel for: reduceMean \(float32\), transpose \(float32\), matmul \(float32\), reduceSum \(float32\)/);
});

test("kernel selection: dtypes, features, limits, cost and ties", () => {
    const made = (name) => ({ "create": () => ({ "run": () => name }) });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.general", ...made("general"), "cost": () => 10 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.float32", "dtypes": ["float32"], ...made("float32"), "cost": () => 5 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.simd", "requires": ["simd"], ...made("simd"), "cost": () => 1 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.small", "supports": (node) => node.output.shape[0] <= 4, ...made("small"), "cost": () => 2 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.b", ...made("b"), "cost": () => 10 });
    registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.narrow", "dtypes": [{ "storage": "fp8_e4m3", "compute": "float16", "accumulate": "float32" }], ...made("narrow") });

    const node = (dtype, size) => ({ "op": "exp", "attrs": {}, "inputs": [{ "shape": [size], dtype }], "output": { "shape": [size], dtype } });
    const plain = { "features": new Set() };
    const simd = { "features": new Set(["simd"]) };

    assert.equal(selectKernel(node("float32", 100), "test", plain).name, "test.exp.float32");
    assert.equal(selectKernel(node("float32", 3), "test", plain).name, "test.exp.small");
    assert.equal(selectKernel(node("float32", 3), "test", simd).name, "test.exp.simd");
    // No dtype-specific kernel: the general ones tie on cost, and the name decides.
    assert.equal(selectKernel(node("float64", 100), "test", plain).name, "test.exp.b");
    assert.equal(selectKernel(node("fp8_e4m3", 100), "test", plain).name, "test.exp.narrow");

    assert.throws(() => registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.b", ...made("again") }), /already registered/);
    assert.throws(() => registerKernel({ "op": "nope", "backend": "test", "name": "test.nope", ...made("x") }), /Unknown op/);
    assert.throws(() => registerKernel({ "op": "exp", "backend": "test", "name": "test.exp.broken" }), /needs a create/);
});

// --- Whole models -----------------------------------------------------------------------------

test("a training step compiles to few units, and trains exactly like the interpreter", async () => {
    const input = new gw.layers.Input({ "shape": [6] });
    const hidden = new gw.layers.Dense({ "units": 5, "activation": "relu" }).connect(input);
    const output = new gw.layers.Dense({ "units": 3 }).connect(hidden);
    const built = buildModel({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.PSNR()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01, "clipNorm": 1 })
    });
    const { graph, train } = built;

    const needed = graph.nodes.length;
    const plain = buildProgram(graph, train);
    const fused = fuse(plain, () => true);
    assert.ok(plain.instructions.length < needed * 0.6, `${needed} nodes -> ${plain.instructions.length} instructions`);
    assert.ok(fused.instructions.length < plain.instructions.length * 0.5, `${plain.instructions.length} instructions -> ${fused.instructions.length} units`);

    const random = new Random(8, "training");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 25; step++) {
        const batch = step % 3 === 2 ? 3 : 8;   // a smaller batch now and then
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 6 }, () => random.normal()), [batch, 6]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, () => random.normal()), [batch, 3]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        assert.deepEqual(actual[0][VALUES], expected[0][VALUES], `loss at step ${step}`);
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

test("a classifier with softmax cross-entropy and the class metrics trains exactly like the interpreter", () => {
    const input = new gw.layers.Input({ "shape": [6] });
    const hidden = new gw.layers.Dense({ "units": 5, "activation": "relu" }).connect(input);
    const scores = new gw.layers.Dense({ "units": 4 }).connect(hidden);
    const flags = new gw.layers.Dense({ "units": 2 }).connect(hidden);
    const built = buildModel({
        "inputs": [input],
        "outputs": [scores, flags],
        "losses": [new gw.losses.SoftmaxCrossEntropy(), new gw.losses.BinaryCrossEntropy()],
        "metrics": [
            new gw.metrics.CategoricalAccuracy({ "output": 0 }),
            new gw.metrics.MeanAbsoluteError({ "output": 0 }),
            new gw.metrics.BinaryAccuracy({ "output": 1 })
        ],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(9, "classes");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 20; step++) {
        const batch = step % 3 === 2 ? 3 : 8;
        const classes = Array.from({ "length": batch * 4 }, (_, index) => (index % 4 === Math.floor(index / 4) % 4 ? 1 : 0));
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 6 }, () => random.normal()), [batch, 6]),
            [built.targetNames[0]]: new Tensor(classes, [batch, 4]),
            [built.targetNames[1]]: new Tensor(Array.from({ "length": batch * 2 }, () => random.below(2)), [batch, 2]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    // The weights, Adam's moments and the metrics' accumulators.
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

test("class numbers as targets, with an ignored class, train exactly like the interpreter", () => {
    const steps = new gw.layers.Input({ "shape": [5, 6] });
    const scores = new gw.layers.Dense({ "units": 4 }).connect(new gw.layers.Dense({ "units": 8, "activation": "relu" }).connect(steps));
    const built = buildModel({
        "inputs": [steps],
        "outputs": [scores],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy({ "ignoreClass": -1 })],
        "metrics": [new gw.metrics.SparseCategoricalAccuracy({ "ignoreClass": -1 })],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    assert.deepEqual(graph.inputs.get(built.targetNames[0]).shape, [BATCH, 5]);
    assert.equal(graph.inputs.get(built.targetNames[0]).dtype, "int32");
    const random = new Random(19, "class numbers");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 12; step++) {
        const batch = step % 3 === 2 ? 3 : 6;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 30 }, () => random.normal()), [batch, 5, 6]),
            // Classes 0 to 3, padding (-1), and now and then a number that names no class (4).
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 5 }, () => random.below(6) - 1), [batch, 5], { "dtype": "int32" }),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

test("model.plan() shows units, layers, kernels and memory", async () => {
    const input = new gw.layers.Input({ "shape": [4], "name": "plan_input" });
    const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu", "name": "plan_hidden" }).connect(input);
    const output = new gw.layers.Dense({ "units": 2, "name": "plan_output" }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });

    const plan = model.plan();
    assert.ok(plan.peakMemory > 0);
    // Each layer is one op (its product, bias and activation; see ops/rewrites.js), and the
    // backward pass has the products for the gradients with respect to the weights and to the
    // hidden layer, each with a transposed operand, which it reads as it is (matmulTransposed).
    const layers = plan.nodes.filter((node) => node.op === "dense");
    assert.deepEqual(layers.map((node) => node.layer), ["plan_hidden", "plan_output"]);
    assert.ok(layers.every((node) => node.kernel === productKernel("dense") && node.dtype === "float32"));
    const products = plan.nodes.filter((node) => node.op === "matmulTransposed");
    assert.equal(products.length, 3);
    assert.ok(products.every((node) => node.kernel === productKernel("matmulTransposed") && node.dtype === "float32" && node.computeDType === "float32"));
    assert.ok(!plan.nodes.some((node) => node.op === "transpose" || node.op === "matmul"));
    assert.ok(plan.nodes.some((node) => node.kernel === "js.generated" && node.op.startsWith("fused(")));
    assert.ok(plan.nodes.some((node) => node.layer === "plan_hidden"));
    assert.ok(plan.nodes.some((node) => node.layer.includes("optimizer")));
    // The plan is a copy.
    plan.nodes.length = 0;
    assert.ok(model.plan().nodes.length > 0);

    // Memory grows with the batch size that was last trained.
    const small = model.plan().peakMemory;
    const dataset = new gw.data.Dataset(async () => ({ "x": new Tensor([1, 2, 3, 4], [4]), "y": new Tensor([1, 0], [2]) }), { "batch": 16 });
    dataset.add(...new Array(16).fill(0));
    await model.fit(dataset, { "epochs": 1 });
    assert.ok(model.plan().peakMemory > small);
    assert.throws(() => model.plan("elsewhere"), /does not run on resource "elsewhere"/);
    // The memory is always for the last training batch; there is no option to ask for another.
    assert.throws(() => model.plan({ "batch": 64 }), /plan\(\) takes the id of a resource \(a string\) or nothing, not an object\. The memory it shows is for the batch size of the last training step\./);

    const resource = gw.backend.listResources()[0].id;
    assert.ok(gw.memory().bytes[resource] > 0);
    await model.dispose();
    assert.equal(gw.memory().bytes[resource], undefined);
    assert.throws(() => model.plan(), /has been disposed/);
});

test("compile options force a kernel or turn fusion off, without changing results", async () => {
    const train = async (compile) => {
        const input = new gw.layers.Input({ "shape": [3], "name": "option_input" });
        const hidden = new gw.layers.Dense({ "units": 4, "activation": "relu", "name": "option_hidden" }).connect(input);
        const output = new gw.layers.Dense({ "units": 2, "name": "option_output" }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            compile
        });
        const dataset = new gw.data.Dataset(async (n) => ({ "x": new Tensor([n, n * 2, 1], [3]), "y": new Tensor([n, -n], [2]) }), { "batch": 2 });
        dataset.add(0.1, 0.5, -0.3, 0.9);
        const history = await model.fit(dataset, { "epochs": 4 });
        const kernels = model.plan().nodes.map((node) => node.kernel);
        await model.dispose();
        return { "losses": history.map((logs) => logs.losses.train[0]), kernels };
    };
    const normal = await train(undefined);
    const reference = await train({ "kernels": { "matmul": "js.matmul.reference" } });
    const unfused = await train({ "fusion": false });

    assert.deepEqual(reference.losses, normal.losses);
    assert.deepEqual(unfused.losses, normal.losses);
    assert.ok(normal.kernels.includes(productKernel("matmulTransposed")) && normal.kernels.includes("js.generated"));
    assert.ok(reference.kernels.includes("js.matmul.reference") && !reference.kernels.includes("js.matmul.rows"));
    assert.ok(!unfused.kernels.includes("js.generated") && unfused.kernels.includes("js.add.reference"));

    const input = new gw.layers.Input({ "shape": [1] });
    const base = { "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 1 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    // A wrong kernel name fails in model.create(), not at the first training step.
    await assert.rejects(gw.model.create({ ...base, "compile": { "kernels": { "matmul": "js.nope" } } }), new RegExp(`Kernel "js.nope" cannot run op "matmul" on backend "${CPU.name}". Kernels that can: (wasm.matmul.simd, )?js.matmul.reference, js.matmul.rows`));
});

// --- Diagnostics ------------------------------------------------------------------------------

test("diagnostics: a packed dtype is calculated in a wider one, and the model says so", async () => {
    // A layer whose weights and product are fp8.
    class Fp8Dense extends gw.layers.Layer {
        build([shape]) {
            this.weights = this.addVariable("weights", [shape.at(-1), 3], { "dtype": "fp8_e4m3", "initializer": new gw.initializers.HeNormal() });
        }

        call([x], ops) {
            return ops.cast(ops.matmul(ops.cast(x, "fp8_e4m3"), ops.read(this.weights)), "float32");
        }
    }
    const input = new gw.layers.Input({ "shape": [4] });
    const narrow = new Fp8Dense({ "name": "fp8_layer" }).connect(input);
    const options = { "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    const model = await gw.model.create({ "inputs": [input], "outputs": [narrow], ...options });
    const resource = gw.backend.listResources().find((info) => info.backend === CPU.name).id;
    const [widened, masters] = model.diagnostics();
    assert.deepEqual(widened, {
        "level": "warning",
        "code": "dtype-widened",
        "message": `fp8_e4m3 is not calculated natively on resource "${resource}": it is calculated in float32 and each result is rounded back to fp8_e4m3. The results are fp8_e4m3's; the speed is float32's.`,
        resource,
        "dtype": "fp8_e4m3",
        "computeDType": "float32",
        // The optimizer is not among them: it updates the float32 master.
        "ops": ["cast", "matmul", "transpose"],
        "layers": ["fp8_layer"]
    });
    assert.deepEqual({ ...masters, "message": undefined }, {
        "level": "info",
        "code": "master-weights",
        "message": undefined,
        resource,
        "dtype": "fp8_e4m3",
        "masterDType": "float32",
        "ops": [],
        "layers": ["fp8_layer"],
        "variables": ["fp8_layer/weights"]
    });
    assert.match(masters.message, /Variable fp8_layer\/weights of fp8_e4m3 is kept and trained in float32/);
    assert.equal(model.diagnostics().length, 2);
    assert.ok(model.plan().nodes.some((node) => node.op === "matmul" && node.dtype === "fp8_e4m3" && node.computeDType === "float32"));
    assert.throws(() => model.diagnostics("elsewhere"), /does not run on resource "elsewhere"/);
    assert.throws(() => model.diagnostics(0), /diagnostics\(\) takes the id of a resource \(a string\) or nothing, not a number\.$/);
    await model.dispose();
    assert.throws(() => model.diagnostics(), /has been disposed/);

    // Packed integers are calculated in doubles on the CPU, so that sums saturate instead of wrapping.
    const counter = new gw.layers.Input({ "shape": [4] });
    class Int4Sum extends gw.layers.Layer {
        call([x], ops) {
            return ops.cast(ops.reduceSum(ops.cast(x, "int4"), [1], true), "float32");
        }
    }
    const summed = await gw.model.create({ "inputs": [counter], "outputs": [new Int4Sum().connect(counter)], ...options });
    assert.deepEqual(summed.diagnostics().map(({ code, dtype, computeDType }) => [code, dtype, computeDType]), [["dtype-widened", "int4", "float64"]]);
    assert.match(summed.diagnostics()[0].message, /each result is saturated back to int4/);
    await summed.dispose();

    // A model in native dtypes runs as it says: nothing to tell.
    const plain = new gw.layers.Input({ "shape": [4] });
    const ordinary = await gw.model.create({ "inputs": [plain], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(plain)], ...options, "metrics": [new gw.metrics.PSNR()] });
    assert.deepEqual(ordinary.diagnostics(), []);
    await ordinary.dispose();
});

// --- Master weights ---------------------------------------------------------------------------

// Starting values of 1.
class Ones extends gw.initializers.Initializer {
    initialize(shape) {
        return new Float32Array(shape.reduce((count, size) => count * size, 1)).fill(1);
    }
}

// y = x * factor, with the factor in fp8.
class Fp8Scale extends gw.layers.Layer {
    build([shape]) {
        this.factor = this.addVariable("factor", [shape.at(-1)], { "dtype": "fp8_e4m3", "initializer": new Ones() });
    }

    call([x], ops) {
        return ops.mul(x, ops.cast(ops.read(this.factor), "float32"));
    }
}

test("master weights: a narrow weight trains in float32, and every forward pass uses it rounded", async () => {
    const input = new gw.layers.Input({ "shape": [1] });
    const scale = new Fp8Scale({ "name": "scale" }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scale],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    assert.equal(scale.factor.dtype, "fp8_e4m3");
    assert.equal(scale.factor.masterDType, "float32");

    // The factor starts at 1 and should become 1.2. Adam moves it by about 0.01 per step,
    // far less than the gap to the next fp8 value (1.125): rounded into fp8 after every step,
    // the factor would never move.
    const dataset = new Dataset(async () => ({ "x": new Tensor([1], [1]), "y": new Tensor([1.2], [1]) }), { "batch": 1 });
    dataset.add(0);
    using one = new Tensor([1], [1, 1]);
    const prediction = async (options) => {
        const output = await model.predict(one, options);
        const [value] = await output.data();
        output.dispose();
        return value;
    };
    assert.equal(await prediction(), 1);
    await model.fit(dataset, { "epochs": 15 });
    const master = await prediction({ "weights": "master" });
    const declared = await prediction();
    assert.ok(master > 1.1 && master < 1.2, `master ${master}`);
    // The model calculates with the master rounded to fp8.
    using rounded = new Tensor([master], [1], { "dtype": "fp8_e4m3" });
    assert.equal(declared, (await rounded.data())[0]);
    assert.notEqual(declared, 1);

    // evaluate() measures either; the difference is what fp8 costs.
    const used = await model.evaluate(dataset);
    const masters = await model.evaluate(dataset, { "weights": "master" });
    assertClose(used.losses, [(1.2 - declared) ** 2]);
    assertClose(masters.losses, [(1.2 - master) ** 2]);

    await assert.rejects(model.evaluate(dataset, { "weights": "fp8" }), /"weights" must be "declared" or "master"/);
    await assert.rejects(model.predict(one, "master"), /The options of predict\(\) must be an object/);
    await model.dispose();
});

test("master weights: only for trained narrow floats; the compiled step trains exactly like the interpreter", async () => {
    class Variables extends gw.layers.Layer {
        build([shape]) {
            const size = shape.at(-1);
            this.half = this.addVariable("half", [size], { "dtype": "float16", "initializer": new Ones() });
            this.wide = this.addVariable("wide", [size], { "dtype": "float64", "initializer": new Ones() });
            this.plain = this.addVariable("plain", [size], { "initializer": new Ones() });
            this.frozen = this.addVariable("frozen", [size], { "dtype": "fp8_e5m2", "trainable": false, "initializer": new Ones() });
            this.ternary = this.addVariable("ternary", [size], { "dtype": new gw.dtypes.Codebook({ "levels": [-1, 0, 1] }), "initializer": new Ones() });
        }

        call([x], ops) {
            const factors = [this.half, this.wide, this.plain, this.frozen, this.ternary].map((variable) => ops.cast(ops.read(variable), "float32"));
            return factors.reduce((product, factor) => ops.mul(product, factor), x);
        }
    }
    const input = new gw.layers.Input({ "shape": [4] });
    const layer = new Variables({ "name": "variables" }).connect(input);
    const built = buildModel({ "inputs": [input], "outputs": [layer], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }) });
    const { graph, train } = built;
    // float16 and the codebook get float32 masters; float32 and float64 are wide enough, and a
    // frozen variable is never updated.
    assert.deepEqual([layer.half, layer.wide, layer.plain, layer.frozen, layer.ternary].map(({ dtype, masterDType, trainable }) => [dtype, masterDType, trainable]), [
        ["float16", "float32", true],
        ["float64", "float64", true],
        ["float32", "float32", true],
        ["fp8_e5m2", "fp8_e5m2", false],
        [layer.ternary.dtype, "float32", true]
    ]);
    assert.deepEqual(built.masterVariables.map((variable) => variable.name), ["variables/half", "variables/ternary"]);

    // A saved graph keeps its master weights.
    const restored = deserializeGraph(serializeGraph(graph));
    assert.equal(restored.getVariable("variables/half").masterDType, "float32");
    assert.equal(restored.getVariable("variables/frozen").masterDType, "fp8_e5m2");

    // Bit for bit as the interpreter, and the masters move by less than a step of their dtype.
    const random = new Random(9, "masters");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 10; step++) {
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": 12 }, () => random.normal()), [3, 4]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": 12 }, () => random.normal()), [3, 4]),
            [LEARNING_RATE]: new Tensor([0.05], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        assert.deepEqual(actual[0][VALUES], expected[0][VALUES], `loss at step ${step}`);
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
    // The masters are float32 and have left the values their dtypes can hold.
    const half = compiled.get("variables/half").data;
    assert.ok(half instanceof Float32Array);
    assert.ok(Array.from(half).some((value) => Math.f16round(value) !== value), Array.from(half).join(", "));
    assert.deepEqual(Array.from(compiled.get("variables/frozen").data), [1, 1, 1, 1]);
});

test("a CompileError lists every problem of every step", async () => {
    const input = new gw.layers.Input({ "shape": [2] });
    const output = new gw.layers.Dense({ "units": 1 }).connect(input);
    const options = { "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    const failure = await gw.model.create({ ...options, "compile": { "kernels": { "matmul": "nope", "reshape": "js.reshape.reference", "add": "js.matmul.rows" } } })
        .then(() => null, (error) => error);
    assert.ok(failure instanceof gw.errors.CompileError && failure instanceof gw.errors.GradWeaverError);
    assert.equal(failure.name, "CompileError");
    // Each problem once, although the training, evaluation and prediction steps all have it.
    assert.deepEqual(failure.diagnostics.map(({ level, code, ops }) => [level, code, ops]), [
        ["error", "kernel-not-found", ["matmul"]],
        ["error", "kernel-not-applicable", ["reshape"]],
        ["error", "kernel-not-found", ["add"]]
    ]);
    assert.ok(failure.diagnostics.every((diagnostic) => diagnostic.resource === failure.diagnostics[0].resource && typeof diagnostic.resource === "string"));
    assert.equal(failure.message, failure.diagnostics.map((diagnostic) => diagnostic.message).join("\n"));
    // The layers are free for another attempt.
    const model = await gw.model.create(options);
    await model.dispose();
});

// --- Serialization ----------------------------------------------------------------------------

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

test("the fast convolution kernels match the reference bit for bit", () => {
    const random = new Random(5, "conv");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 50));
    for (const dtype of ["float32", "float64", "int32", "uint8", "fp8_e4m3"]) {
        for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding] of [
            [4, 4, 3, 3, 2, 3, [1, 1], "valid"], [5, 6, 3, 2, 3, 2, [2, 2], "same"], [6, 5, 2, 3, 1, 4, [1, 2], "same"], [3, 3, 3, 3, 2, 2, [3, 3], "valid"]
        ]) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [2, height, width, inChannels], dtype);
            const kernel = ops.input("kernel", [kernelHeight, kernelWidth, inChannels, outChannels], dtype);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape, dtype);
            const fetches = [
                result,
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], strides, padding)
            ];
            runBoth(graph, { fetches }, {
                "x": [numbers(2 * height * width * inChannels), [2, height, width, inChannels], dtype],
                "kernel": [numbers(kernelHeight * kernelWidth * inChannels * outChannels), [kernelHeight, kernelWidth, inChannels, outChannels], dtype],
                "gradient": [numbers(result.shape.reduce((a, b) => a * b, 1)), result.shape, dtype]
            });
        }
    }
});

test("the convolutions in blocks: full blocks, borders, strides and infinities at skipped taps, bit for bit", () => {
    const random = new Random(13, "conv blocks");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(25) === 0 ? NaN : random.normal() * 50));
    // Infinities at the corners of the images and of the kernel, which the border's taps skip:
    // a skipped tap added as zero times infinity would be NaN.
    const cornered = (count) => [Infinity, ...numbers(count - 2), -Infinity];
    for (const dtype of ["float32", "float64", "int16", "fp8_e4m3", "int32"]) {
        for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding] of [
            [9, 10, 3, 3, 4, 8, [1, 1], "same"], [9, 10, 3, 3, 8, 4, [1, 1], "valid"], [11, 9, 3, 2, 5, 6, [2, 2], "same"],
            [8, 9, 5, 5, 4, 5, [1, 2], "same"], [6, 13, 1, 1, 4, 8, [1, 1], "valid"]
        ]) {
            const { graph, ops } = newGraph();
            const xShape = [2, height, width, inChannels];
            const kernelShape = [kernelHeight, kernelWidth, inChannels, outChannels];
            const x = ops.input("x", xShape, dtype);
            const kernel = ops.input("kernel", kernelShape, dtype);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape, dtype);
            const fetches = [
                result,
                ops.relu(ops.add(ops.conv2d(x, kernel, strides, padding), ops.input("bias", [outChannels], dtype))),
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], strides, padding)
            ];
            const size = (shape) => shape.reduce((a, b) => a * b, 1);
            runBoth(graph, { fetches }, {
                "x": [cornered(size(xShape)), xShape, dtype],
                "kernel": [cornered(size(kernelShape)), kernelShape, dtype],
                "bias": [numbers(outChannels), [outChannels], dtype],
                "gradient": [cornered(size(result.shape)), result.shape, dtype]
            });
        }
    }
});

test("a convolutional network trains exactly like the interpreter", () => {
    const input = new gw.layers.Input({ "shape": [6, 6, 2] });
    const first = new gw.layers.Conv2D({ "filters": 3, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
    const pooled = new gw.layers.MaxPooling2D().connect(first);
    const second = new gw.layers.Conv2D({ "filters": 4, "kernelSize": 2, "strides": 1 }).connect(pooled);
    const averaged = new gw.layers.AveragePooling2D().connect(second);
    const global = new gw.layers.GlobalMaxPooling2D().connect(averaged);
    const scores = new gw.layers.Dense({ "units": 3 }).connect(global);
    const built = buildModel({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.CategoricalAccuracy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(10, "images");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 12; step++) {
        const batch = step % 3 === 2 ? 3 : 5;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 72 }, () => random.normal()), [batch, 6, 6, 2]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, (_, index) => (index % 3 === step % 3 ? 1 : 0)), [batch, 3]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    // The fast kernels did the work.
    const kernels = new Set(executable.plan(5).nodes.map((node) => node.kernel));
    executable.dispose();
    for (const name of ["js.conv2dBias.rows", "js.conv2dTranspose.rows", "js.conv2dKernelGradient.rows"]) {
        assert.ok(kernels.has(name), name);
    }
});

test("gathering, joining and random numbers compile to the interpreter's results, bit for bit", () => {
    const random = new Random(8, "gathering");
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(20) === 0 ? NaN : random.normal() * 10));
    for (const dtype of ["float32", "float64", "int32", "uint8", "fp8_e4m3", "bool"]) {
        const { graph, ops } = newGraph();
        const table = ops.input("table", [5, 3], dtype);
        const indices = ops.input("indices", [BATCH, 2], "int32");
        const values = ops.input("values", [BATCH, 2, 3], dtype);
        const x = ops.input("x", [BATCH, 4], dtype);
        const step = ops.input("step", [], "uint32");
        const fetches = [
            ops.gather(table, indices),
            ops.scatterAdd(indices, values, 5),
            ops.concat([x, ops.slice(x, 1, 1, 2), x], -1),
            ops.slice(ops.concat([x, x], 1), 1, 3, 4),
            ops.randomUniform(step, [BATCH, 7], 4, "compiled")
        ];
        runBoth(graph, { fetches }, {
            "table": [numbers(15), [5, 3], dtype],
            "indices": [[4, -1, 0, 4, 7, 2], [3, 2], "int32"],
            "values": [numbers(18), [3, 2, 3], dtype],
            "x": [numbers(12), [3, 4], dtype],
            "step": [[9], [], "uint32"]
        });
    }
});

test("a model with dropout, normalization, an embedding and a concatenation trains exactly like the interpreter", () => {
    const tokens = new gw.layers.Input({ "shape": [3], "dtype": "int32" });
    const numbers = new gw.layers.Input({ "shape": [4] });
    const embedded = new gw.layers.Flatten().connect(new gw.layers.Embedding({ "inputDim": 6, "outputDim": 2 }).connect(tokens));
    const joined = new gw.layers.Concatenate().connect(embedded, numbers);
    const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu" }).connect(joined);
    const normal = new gw.layers.BatchNormalization().connect(hidden);
    const dropped = new gw.layers.Dropout({ "rate": 0.25 }).connect(normal);
    const scores = new gw.layers.Dense({ "units": 3 }).connect(new gw.layers.LayerNormalization().connect(dropped));
    const built = buildModel({
        "inputs": [tokens, numbers],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(11, "embedded");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 12; step++) {
        const batch = step % 3 === 2 ? 3 : 5;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, () => random.below(7)), [batch, 3], { "dtype": "int32" }),
            [built.inputNames[1]]: new Tensor(Array.from({ "length": batch * 4 }, () => random.normal()), [batch, 4]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, (_, index) => (index % 3 === step % 3 ? 1 : 0)), [batch, 3]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" }),
            [RANDOM_STEP]: new Tensor([step], [], { "dtype": "uint32" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
    // The moving averages of the normalization moved.
    const movingMean = [...graph.variables.keys()].find((name) => name.endsWith("/movingMean"));
    assert.ok(compiled.get(movingMean).data.some((value) => value !== 0));
});

// --- Composite ops ----------------------------------------------------------------------------

test("composite ops run with kernels of their own, bit for bit as their decompositions", () => {
    const random = new Random(13, "composite");
    const special = [NaN, Infinity, -Infinity, -0];
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(30) === 0 ? special[random.below(4)] : random.normal() * 3));
    for (const dtype of ["float32", "float64"]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 4, 5], dtype);
        const scale = ops.input("scale", [5], dtype);
        const offset = ops.input("offset", [4, 5], dtype);
        const g = ops.input("g", [BATCH, 3, 4, 5], dtype);
        const statistics = (axes) => [ops.reduceMean(x, axes, true), ops.variance(x, axes, true)];
        const fetches = [
            ops.softmax(x), ops.softmax(x, 1), ops.logSoftmax(x, 0), ops.logSoftmax(x, -2), ops.sigmoid(x),
            ops.variance(x, [0, 1, 2]), ops.variance(x, [1, 3], true), ops.variance(x),
            // Per channel (batch normalization), per row (layer normalization), and middle axes.
            ops.normalize(x, scale, offset, [0, 1, 2]),
            ops.normalize(x, scale, offset, [3], 1e-5),
            ops.normalize(x, offset, scale, [1, 2]),
            ops.normalizeGrad(x, scale, g, ...statistics([0, 1, 2]), [0, 1, 2]),
            ops.normalizeGrad(x, offset, g, ...statistics([1, 2]), [1, 2], 1e-2)
        ];
        runBoth(graph, { fetches }, {
            "x": [numbers(120), [2, 3, 4, 5], dtype],
            "scale": [numbers(5), [5], dtype],
            "offset": [numbers(20), [4, 5], dtype],
            "g": [numbers(120), [2, 3, 4, 5], dtype]
        });
        const executable = new Executable(graph, { fetches }, options());
        const kernels = new Set(executable.plan(2).nodes.map((node) => node.kernel));
        executable.dispose();
        for (const name of ["js.softmax.rows", "js.logSoftmax.rows", "js.variance.groups", "js.normalize.groups", "js.normalizeGrad.groups"]) {
            assert.ok(kernels.has(name), `${name} (${dtype})`);
        }
    }
});

test("quantization: generated code and the quantizedMatmul kernel, bit for bit as the reference", () => {
    const random = new Random(17, "quantize");
    const special = [NaN, Infinity, -Infinity, -0, 0.5, 2.5, -1.5];
    const numbers = (count, size) => Array.from({ "length": count }, () => (random.below(8) === 0 ? special[random.below(special.length)] : random.normal() * size));
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 6]);
    const scale = ops.input("scale", [6]);
    const half = ops.input("half", [BATCH, 6], "float16");
    const a = ops.input("a", [BATCH, 6], "int8");
    const b = ops.input("b", [6, 5], "int4");
    const wide = ops.input("wide", [6, 5], "int32");
    const rows = ops.input("rows", [BATCH, 1]);
    const columns = ops.input("columns", [5]);
    const fetches = [
        // Generated: float32 operands, also inside a chain.
        ops.quantize(x, scale, "int8"), ops.quantize(ops.mul(x, 3), ops.constant(0.25, []), "int4"),
        ops.quantize(x, ops.constant(1e-3, []), "uint8"), ops.quantize(ops.mul(x, 1e10), scale, "int32"),
        ops.dequantize(ops.quantize(x, scale, "int8"), scale),
        // The reference kernel: float16 and float64 operands.
        ops.quantize(half, ops.constant(0.25, [], "float16"), "int8"), ops.quantize(x, ops.cast(scale, "float64"), "int16"),
        // quantizedMatmul's kernel, with scales per row and column, of one value, and int32 sums
        // that wrap.
        ops.quantizedMatmul(a, rows, b, columns), ops.quantizedMatmul(a, ops.constant(0.5, []), b, ops.constant(-3, [])),
        ops.quantizedMatmul(ops.cast(a, "int32"), rows, ops.mul(wide, 65537), columns)
    ];
    const feeds = {
        "x": [numbers(18, 4), [3, 6]],
        "scale": [numbers(6, 1).map((value) => (Number.isFinite(value) ? Math.abs(value) + 0.05 : value)), [6]],
        "half": [numbers(18, 4), [3, 6], "float16"],
        "a": [Array.from({ "length": 18 }, () => random.below(256) - 128), [3, 6], "int8"],
        "b": [Array.from({ "length": 30 }, () => random.below(16) - 8), [6, 5], "int4"],
        "wide": [Array.from({ "length": 30 }, () => random.below(2 ** 31)), [6, 5], "int32"],
        "rows": [numbers(3, 1), [3, 1]],
        "columns": [numbers(5, 1), [5]]
    };
    runBoth(graph, { fetches }, feeds);
    runBoth(graph, { fetches }, feeds, { "fusion": false });
    const executable = new Executable(graph, { fetches }, options());
    const nodes = executable.plan(3).nodes;
    executable.dispose();
    assert.equal(nodes.filter((node) => node.kernel === "js.quantizedMatmul.rows").length, 3);
    assert.ok(nodes.some((node) => node.op.startsWith("fused(") && node.op.includes("quantize")), "quantize joins a generated group");
    assert.ok(nodes.some((node) => node.op === "quantize" && node.kernel === "js.quantize.reference"), "float16 operands use the reference kernel");
    assert.ok(!nodes.some((node) => node.op === "dequantize"), "dequantize is lowered: no kernel of its own");
});

test("composite ops are lowered where no kernel runs them, with the same results", () => {
    const { graph, ops } = newGraph();
    const half = ops.input("half", [BATCH, 6], "float16");
    const ints = ops.input("ints", [BATCH, 6], "int32");
    const narrow = ops.cast(half, "fp8_e4m3");
    // float16 and fp8 have no kernels of their own on the CPU; an int32 input gives a float32
    // result, and kernels work in one dtype.
    const fetches = [
        ops.softmax(half), ops.logSoftmax(ints), ops.variance(half, [0]), ops.sigmoid(ints), ops.softmax(narrow),
        ops.normalize(half, ops.constant(2, [], "float16"), ops.constant(1, [], "float16"), [1])
    ];
    const random = new Random(14, "lowered");
    const values = Array.from({ "length": 18 }, () => random.normal() * 4);
    runBoth(graph, { fetches }, { "half": [values, [3, 6], "float16"], "ints": [values.map(Math.round), [3, 6], "int32"] });
    const executable = new Executable(graph, { fetches }, options());
    const lowered = executable.plan(3).nodes.map((node) => node.op);
    executable.dispose();
    assert.ok(!lowered.some((op) => ["softmax", "logSoftmax", "variance", "normalize"].includes(op)), lowered.join(" "));
    assert.ok(lowered.includes("reduceMax"), "softmax as the ops it is made of");

    // Without fusion, sigmoid has no kernel on the CPU at all: it is lowered too.
    const floats = ops.input("floats", [4]);
    const sigmoid = ops.sigmoid(floats);
    runBoth(graph, { "fetches": [sigmoid] }, { "floats": [[-50, -0, 1, NaN], [4]] }, { "fusion": false });
    const unfused = new Executable(graph, { "fetches": [sigmoid] }, options({ "fusion": false }));
    assert.deepEqual(unfused.plan().nodes.map((node) => node.op).sort(), ["abs", "add", "div", "div", "exp", "greater", "neg", "select"]);
    unfused.dispose();
});

test("a composite op on constants is computed while compiling", () => {
    const { graph, ops } = newGraph();
    const result = ops.softmax(ops.constant([1, 2, 3], [3]));
    const program = buildProgram(graph, { "fetches": [result] });
    assert.equal(program.instructions.length, 0);
    assert.equal(program.values[program.fetches[0]].kind, "constant");
});

test("batch normalization keeps only its result: no value of the size of its input for the backward pass", () => {
    // The planned memory of a training step with and without it differs by one copy of its input,
    // its own result; made of separate ops, it was six.
    const peak = (normalize) => {
        const input = new gw.layers.Input({ "shape": [16, 16, 4] });
        let x = new gw.layers.Conv2D({ "filters": 8, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
        if (normalize) {
            x = new gw.layers.BatchNormalization().connect(x);
        }
        const pooled = new gw.layers.MaxPooling2D().connect(x);
        const scores = new gw.layers.Dense({ "units": 3 }).connect(new gw.layers.Flatten().connect(pooled));
        const built = buildModel({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam() });
        const executable = new Executable(built.graph, built.train, options());
        const bytes = executable.plan(32).peakMemory;
        executable.dispose();
        built.release();
        return bytes;
    };
    const copy = 32 * 16 * 16 * 8 * 4;
    const extra = peak(true) - peak(false);
    assert.ok(extra <= 1.01 * copy, `batch normalization takes ${(extra / copy).toFixed(2)} copies of its input`);
});

// --- Rewrite rules ----------------------------------------------------------------------------

// A layer's ops on inputs: activation(product(x, kernel) + bias).
function layerGraph(dtype, { conv = false, relu = true, fetchInside = false } = {}) {
    const { graph, ops } = newGraph();
    const x = ops.input("x", conv ? [BATCH, 5, 5, 3] : [BATCH, 6], dtype);
    const kernel = ops.input("kernel", conv ? [3, 3, 3, 4] : [6, 4], dtype);
    const bias = ops.input("bias", [4], dtype);
    const product = conv ? ops.conv2d(x, kernel, [1, 1], "same") : ops.matmul(x, kernel);
    const sum = ops.add(product, bias);
    const result = relu ? ops.relu(sum) : sum;
    return { graph, "fetches": fetchInside ? [result, sum] : [result] };
}

const layerFeeds = (dtype, conv) => {
    const random = new Random(17, `layer ${conv}`);
    const numbers = (count) => Array.from({ "length": count }, () => (random.below(25) === 0 ? [NaN, -0, Infinity][random.below(3)] : random.normal() * 2));
    return conv
        ? { "x": [numbers(150), [2, 5, 5, 3], dtype], "kernel": [numbers(108), [3, 3, 3, 4], dtype], "bias": [numbers(4), [4], dtype] }
        : { "x": [numbers(18), [3, 6], dtype], "kernel": [numbers(24), [6, 4], dtype], "bias": [numbers(4), [4], dtype] };
};

const opsOf = (graph, fetches, extra = {}) => {
    const executable = new Executable(graph, { fetches }, options(extra));
    const plan = executable.plan(2).nodes.map((node) => `${node.op}:${node.kernel}`);
    executable.dispose();
    return plan;
};

test("rewrite rules make a layer's ops one op, bit for bit as the ops it replaces", () => {
    for (const dtype of ["float32", "float64"]) {
        for (const conv of [false, true]) {
            for (const relu of [false, true]) {
                const { graph, fetches } = layerGraph(dtype, { conv, relu });
                runBoth(graph, { fetches }, layerFeeds(dtype, conv));
                const name = conv ? "conv2dBias:js.conv2dBias.rows" : `dense:${productKernel("dense")}`;
                assert.deepEqual(opsOf(graph, fetches), [name], `${dtype}, ${conv ? "conv2d" : "matmul"}, ${relu ? "relu" : "linear"}`);
            }
        }
    }
});

test("rewrite rules leave a pattern alone where a value inside it is used, or the backend cannot run it", () => {
    // The sum before the activation is fetched too: replacing the whole pattern would lose it, so
    // only the product and the bias become one op, whose result is that sum, and relu stays.
    const inside = layerGraph("float32", { "fetchInside": true });
    runBoth(inside.graph, { "fetches": inside.fetches }, layerFeeds("float32", false));
    assert.deepEqual(opsOf(inside.graph, inside.fetches), [`dense:${productKernel("dense")}`, "fused(relu):js.generated"]);
    // float16 has no kernel of dense on "js": the ops stay.
    const half = layerGraph("float16");
    assert.ok(opsOf(half.graph, half.fetches).some((entry) => entry.startsWith("matmul:")));
    // A kernel forced for matmul keeps matmul; and rewrites can be turned off.
    const forced = layerGraph("float32");
    assert.ok(opsOf(forced.graph, forced.fetches, { "kernels": { "matmul": "js.matmul.reference" } }).includes("matmul:js.matmul.reference"));
    assert.ok(opsOf(forced.graph, forced.fetches, { "rewrites": false }).some((entry) => entry.startsWith("matmul:")));
});

test("a Dense layer on a sequence becomes one dense op; a batch of products plus a bias stays as it is", () => {
    for (const relu of [false, true]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3, 6]);
        const sum = ops.add(ops.matmul(x, ops.input("kernel", [6, 4])), ops.input("bias", [4]));
        const fetches = [relu ? ops.relu(sum) : sum];
        const random = new Random(23, "sequence layer");
        const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 2);
        runBoth(graph, { fetches }, { "x": [numbers(36), [2, 3, 6]], "kernel": [numbers(24), [6, 4]], "bias": [numbers(4), [4]] });
        assert.deepEqual(opsOf(graph, fetches), [`dense:${productKernel("dense")}`]);
    }
    const { graph, ops } = newGraph();
    const fetches = [ops.relu(ops.add(ops.matmul(ops.input("a", [BATCH, 3, 6]), ops.input("b", [BATCH, 6, 4])), ops.input("bias", [4])))];
    assert.ok(opsOf(graph, fetches).some((entry) => entry === `matmul:${productKernel("matmul")}`));
});

test("a model of Dense layers on sequences trains exactly like the interpreter", () => {
    const steps = new gw.layers.Input({ "shape": [4, 3] });
    const hidden = new gw.layers.Dense({ "units": 5, "activation": "relu" }).connect(steps);
    const scores = new gw.layers.Dense({ "units": 2 }).connect(hidden);
    const built = buildModel({
        "inputs": [steps],
        "outputs": [scores],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    assert.deepEqual(graph.inputs.get(built.targetNames[0]).shape, [BATCH, 4, 2]);
    const random = new Random(29, "sequences");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    // The training step runs both layers as dense ops, also in the backward pass's products.
    const kernels = executable.plan(3).nodes.map((node) => node.kernel);
    assert.equal(kernels.filter((kernel) => kernel === productKernel("dense")).length, 2);
    for (let step = 0; step < 8; step++) {
        const batch = step % 3 === 2 ? 2 : 3;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 12 }, () => random.normal()), [batch, 4, 3]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 8 }, () => random.normal()), [batch, 4, 2]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

// A Transformer block (embedding, positions, causal attention with dropout, a residual connection,
// layer normalization and Dense layers) trains bit for bit like the interpreter. With `mask`, its
// attention takes a PaddingMask of the tokens too, which are padded with 0 in front: steps that
// may look at no position (padding, and every step of a sequence of padding alone) included.
// Without dropout, attention is one op (and its gradient's), also in training.
function transformerBlockTrainsExactly(mask, dropout = 0.25) {
    const tokens = new gw.layers.Input({ "shape": [6], "dtype": "int32" });
    const embedded = new gw.layers.PositionEmbedding().connect(new gw.layers.Embedding({ "inputDim": 7, "outputDim": 8 }).connect(tokens));
    const sources = mask ? [embedded, new gw.layers.PaddingMask().connect(tokens)] : [embedded];
    const attended = new gw.layers.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true, mask, dropout, "seed": 3 }).connect(...sources);
    const block = new gw.layers.LayerNormalization().connect(new gw.layers.Add().connect(embedded, attended));
    const scores = new gw.layers.Dense({ "units": 5 }).connect(new gw.layers.Dense({ "units": 12, "activation": "relu" }).connect(block));
    const built = buildModel({
        "inputs": [tokens],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(37, "transformer");
    // 0 to 6 tokens from 1 to 6, after padding.
    const padded = () => {
        const padding = 6 - random.below(7);
        return Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : 1 + random.below(6)));
    };
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    const attentionOps = executable.plan(4).nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel);
    assert.deepEqual(new Set(attentionOps), new Set(dropout > 0 ? [] : ["js.attention.heads", "js.attentionGrad.heads"]));
    for (let step = 0; step < 6; step++) {
        const batch = step % 3 === 2 ? 2 : 4;
        const sequences = mask ? Array.from({ "length": batch }, padded).flat() : Array.from({ "length": batch * 6 }, () => random.below(7));
        const feeds = {
            [built.inputNames[0]]: new Tensor(sequences, [batch, 6], { "dtype": "int32" }),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 30 }, (_, index) => (index % 5 === (step + Math.floor(index / 5)) % 5 ? 1 : 0)), [batch, 6, 5]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" }),
            // Only dropout draws random numbers.
            ...(dropout > 0 ? { [RANDOM_STEP]: new Tensor([step], [], { "dtype": "uint32" }) } : {})
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
}

test("a Transformer block with attention dropout trains exactly like the interpreter", () => {
    transformerBlockTrainsExactly(false);
});

test("a Transformer block with a padding mask and the causal mask trains exactly like the interpreter", () => {
    transformerBlockTrainsExactly(true);
});

test("a Transformer block without dropout, whose attention is one op, trains exactly like the interpreter, also with a padding mask", () => {
    transformerBlockTrainsExactly(false, 0);
    transformerBlockTrainsExactly(true, 0);
});

test("rewrite rules are checked when they are registered, and when they match", () => {
    assert.throws(() => registerRewrite({ "name": "dense", "replacement": "dense", "match": () => null }), /"dense" is already registered/);
    assert.throws(() => registerRewrite({ "name": "test-primitive", "replacement": "add", "match": () => null }), /must be a composite op/);
    assert.throws(() => registerRewrite({ "name": "test-unknown", "replacement": "noSuchOp", "match": () => null }), /Unknown op "noSuchOp"/);
    assert.throws(() => registerRewrite({ "name": "test-no-match", "replacement": "dense" }), /a match function/);
    assert.ok(listRewrites().findIndex((rule) => rule.name === "dense-relu") < listRewrites().findIndex((rule) => rule.name === "dense"), "the larger pattern first");
    // A rule whose replacement does not give what its pattern gave is a bug, and says so. (Rules
    // are global: this one only matches work of its own scope.)
    registerRewrite({
        "name": "test-wrong-shape",
        "replacement": "variance",
        "match": (instruction) => (instruction.scopes.includes("test-wrong-shape") ? { "nodes": [instruction], "inputs": [instruction.inputs[0]] } : null)
    });
    const { graph, ops } = newGraph();
    graph.scope = "test-wrong-shape";
    const result = ops.exp(ops.input("x", [2, 4]));
    graph.scope = null;
    assert.throws(() => new Executable(graph, { "fetches": [result] }, options()), /Rewrite rule "test-wrong-shape" replaces a result of \[2, 4\] float32 with "variance", which gives \[\] float32/);
});
