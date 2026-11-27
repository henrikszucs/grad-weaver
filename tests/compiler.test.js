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
import { buildProgram } from "../src/core/compiler/program.js";
import { BATCH } from "../src/core/graph/batch.js";
import { deserializeGraph, hashGraph, serializeGraph } from "../src/core/graph/serialize.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable.js";
import { run } from "../src/core/runtime/interpreter.js";
import { VariableStore } from "../src/core/runtime/variables.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { buildModel, LEARNING_RATE } from "../src/model/build.js";
import { newGraph } from "./helpers.js";

const device = await js.createDevice({ "resource": "test-device" });
const options = (extra = {}) => ({ "backend": "js", device, ...extra });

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
            // deepEqual on typed arrays is strict: it tells -0 from 0 and compares NaN as equal.
            assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index}, round ${round}`);
        });
        for (const name of graph.variables.keys()) {
            assert.deepEqual(compiled.get(name).data, reference.get(name).data, `variable ${name}, round ${round}`);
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

    // The order is valid: every unit comes after the units that make its inputs.
    const made = new Set(program.values.map((value, index) => (value.kind === "computed" ? null : index)).filter((index) => index !== null));
    for (const unit of program.instructions) {
        for (const input of unit.inputs) {
            assert.ok(made.has(input), `input ${input} of ${unit.fused ? "a fused group" : unit.op} is not made yet`);
        }
        (unit.fused ? unit.members.map((member) => member.output) : [unit.output]).forEach((output) => made.add(output));
    }
    runBoth(graph, { "fetches": [f, c, e] }, { "x": [[0.5, -1, 2], [3]] });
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
                ops.neg(a), ops.abs(a), ops.relu(a), ops.sqrt(a), ops.exp(a), ops.log(a),
                ops.select(condition, a, b), ops.select(condition, 1, b),
                ...dtypes.map((dtype) => ops.cast(a, dtype)),
                // Chains, so that intermediate values are rounded as the reference rounds them.
                ops.mul(ops.add(ops.mul(a, b), a), 0.1),
                ops.cast(ops.div(ops.sub(a, b), 3), left),
                ops.neg(ops.abs(ops.sub(ops.cast(a, "int8"), ops.cast(b, "uint8"))))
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

test("random element-wise graphs: compiled equals interpreted", () => {
    const random = new Random(11, "fuzz");
    const unary = ["neg", "abs", "relu", "sqrt", "exp", "log"];
    const binary = ["add", "sub", "mul", "div"];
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
                pool.push(ops.reduceSum(pick(), [-1], true));   // a non-element-wise op in between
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
    const matmuls = plan.nodes.filter((node) => node.op === "matmul");
    // Two forward products, and the gradients with respect to weights and to the hidden layer.
    assert.equal(matmuls.length, 5);
    assert.ok(matmuls.every((node) => node.kernel === "js.matmul.rows" && node.dtype === "float32" && node.computeDType === "float32"));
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
    assert.ok(normal.kernels.includes("js.matmul.rows") && normal.kernels.includes("js.generated"));
    assert.ok(reference.kernels.includes("js.matmul.reference") && !reference.kernels.includes("js.matmul.rows"));
    assert.ok(!unfused.kernels.includes("js.generated") && unfused.kernels.includes("js.add.reference"));

    const input = new gw.layers.Input({ "shape": [1] });
    const base = { "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 1 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    // A wrong kernel name fails in model.create(), not at the first training step.
    await assert.rejects(gw.model.create({ ...base, "compile": { "kernels": { "matmul": "js.nope" } } }), /Kernel "js.nope" cannot run op "matmul" on backend "js". Kernels that can: js.matmul.reference, js.matmul.rows/);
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
