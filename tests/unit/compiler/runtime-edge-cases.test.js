// Edge cases of compiled steps: memory, kernel choice, failures, and the values where the
// compiled step and the interpreter could drift apart.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import "../../../src/backend/js/index.js";
import { emitElementwise } from "../../../src/backend/js/emit.js";
import { getGenerator, registerKernel, selectKernel } from "../../../src/backend/kernels.js";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { DEVICE, HOST } from "../../../src/core/compiler/placement.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { copiesForReductions } from "../../../src/core/compiler/prologues.js";
import { BATCH, batchTimes } from "../../../src/core/graph/batch.js";
import { computedAfterDevice, planPhases, turnEndOf } from "../../../src/core/runtime/executable/device-phases.js";
import { inPlaceAssigns } from "../../../src/core/runtime/executable/in-place.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { packedReads } from "../../../src/core/runtime/executable/packed-reads.js";
import { PreparedPlans } from "../../../src/core/runtime/executable/prepared-plans.js";
import { Sides } from "../../../src/core/runtime/executable/sides.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { compareWithInterpreter, CPU, GENERATED, newGraph } from "../../helpers/helpers.js";

const RESOURCE = "runtime-edge-cases";
const device = await CPU.module.createDevice({ "resource": RESOURCE });
const allocated = () => gw.memory().bytes[RESOURCE] ?? 0;

// The test device with some of its methods replaced: everything else is the device's own.
function wrapped(overrides) {
    return new Proxy(device, {
        "get": (target, key) => {
            if (Object.hasOwn(overrides, key)) {
                return overrides[key];
            }
            const value = Reflect.get(target, key);
            return typeof value === "function" ? value.bind(target) : value;
        }
    });
}

// Runs a step with the interpreter and with every way of compiling it, and checks that all
// results are the same values. Returns them as plain arrays.
function runEveryWay(graph, fetches, feeds) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, { dtype })]));
    const expected = run(graph, { "feeds": tensors, fetches });
    for (const fusion of [true, false]) {
        for (const matmul of ["js.matmul.rows", "js.matmul.reference"]) {
            const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device, fusion, "kernels": { matmul } });
            const actual = executable.run({ "feeds": tensors });
            actual.forEach((tensor, index) => {
                assert.equal(tensor.dtype, expected[index].dtype);
                assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index}, fusion ${fusion}, ${matmul}`);
                tensor.dispose();
            });
            executable.dispose();
        }
    }
    const values = expected.map((tensor) => Array.from(tensor[VALUES]));
    [...expected, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    return values;
}

// --- Values -----------------------------------------------------------------------------------

test("32-bit integer products and sums agree, compiled or not", () => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [2, 2], "int32");
    const u = ops.input("u", [2, 2], "uint32");
    const fetches = [
        ops.add(ops.mul(a, a), 1),
        ops.mul(ops.mul(u, u), u),
        ops.matmul(a, a),
        ops.matmul(u, u),
        ops.reduceSum(a),
        ops.reduceSum(u, [0])
    ];
    const [squares, cubes, , , sum] = runEveryWay(graph, fetches, {
        "a": [[2147483647, -2147483648, 123456789, -987654321], [2, 2], "int32"],
        "u": [[4294967295, 65537, 3000000000, 7], [2, 2], "uint32"]
    });
    assert.equal(squares[0], 2);   // (2^31 - 1)^2 is 1 modulo 2^32
    assert.equal(cubes[0], 4294967295);   // (-1)^3 modulo 2^32
    assert.equal(sum[0], (2147483647 - 2147483648 + 123456789 - 987654321) | 0);
});

test("booleans and packed integers agree, compiled or not", () => {
    const { graph, ops } = newGraph();
    const flags = ops.input("flags", [3], "bool");
    const wide = ops.input("wide", [1, 3], "uint15");
    const fetches = [
        ops.cast(flags, "bool"),
        ops.cast(flags, "float32"),
        ops.add(flags, flags),
        ops.matmul(wide, ops.transpose(wide)),
        ops.add(ops.reduceSum(wide), 1)
    ];
    const [same, numbers, counted, product, sum] = runEveryWay(graph, fetches, {
        "flags": [Uint8Array.of(2, 0, 1), [3], "bool"],
        "wide": [[32767, 32767, 32767], [1, 3], "uint15"]
    });
    assert.deepEqual(same, [1, 0, 1]);
    assert.deepEqual(numbers, [1, 0, 1]);
    assert.deepEqual(counted, [2, 0, 2]);
    assert.deepEqual(product, [32767]);
    assert.deepEqual(sum, [32767]);
});

// --- Memory -----------------------------------------------------------------------------------

function batchStep() {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64]);
    return { graph, "fetches": [ops.transpose(ops.reduceSum(ops.transpose(x), [1], true))] };
}

test("memory does not grow with the number of batch sizes a step has seen", () => {
    const { graph, fetches } = batchStep();
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    const sizes = [];
    for (let batch = 1; batch <= 60; batch++) {
        using x = new Tensor(new Float32Array(batch * 64), [batch, 64]);
        executable.run({ "feeds": { x } }).forEach((tensor) => tensor.dispose());
        sizes.push(allocated());
    }
    const largest = executable.plan(60).peakMemory;
    assert.ok(Math.max(...sizes) <= 4 * largest, `${Math.max(...sizes)} bytes allocated, the largest plan needs ${largest}`);
    // A batch size that is used again and again keeps its plan: nothing is allocated.
    using x = new Tensor(new Float32Array(60 * 64), [60, 64]);
    const steady = allocated();
    for (let round = 0; round < 3; round++) {
        executable.run({ "feeds": { x } }).forEach((tensor) => tensor.dispose());
    }
    assert.equal(allocated(), steady);
    executable.dispose();
    assert.equal(allocated(), 0);
});

test("asking for a plan allocates nothing that stays", () => {
    const { graph, fetches } = batchStep();
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    assert.ok(executable.plan().peakMemory > 0);
    assert.ok(executable.plan(7).peakMemory > executable.plan(1).peakMemory);
    assert.equal(allocated(), 0);

    // A step without a batch dimension has one plan, whatever batch size is asked for.
    const { graph: fixed, ops } = newGraph();
    const sum = ops.add(ops.transpose(ops.input("m", [2, 3])), 1);
    const plain = new Executable(fixed, { "fetches": [sum] }, { "backend": CPU.name, device });
    using m = new Tensor(new Float32Array(6), [2, 3]);
    plain.run({ "feeds": { m } }).forEach((tensor) => tensor.dispose());
    const held = allocated();
    plain.plan();
    plain.plan(7);
    assert.equal(allocated(), held);
    plain.dispose();
    executable.dispose();
    assert.equal(allocated(), 0);
});

test("a step that cannot be prepared leaves no memory behind", () => {
    // A device that runs out of memory at its third allocation.
    let allocations = 0;
    const small = wrapped({
        "allocate": (bytes) => {
            allocations++;
            if (allocations === 3) {
                throw new gw.errors.OutOfMemoryError(RESOURCE, bytes);
            }
            return device.allocate(bytes);
        }
    });
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const fetches = [ops.reduceSum(ops.transpose(ops.matmul(ops.transpose(x), x)), [0])];
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, "device": small, "fusion": false });
    using fed = new Tensor(new Float32Array(8), [2, 4]);
    assert.throws(() => executable.run({ "feeds": { "x": fed } }), gw.errors.OutOfMemoryError);
    assert.equal(allocated(), 0);
    // The executable is still usable once memory is available.
    executable.run({ "feeds": { "x": fed } }).forEach((tensor) => tensor.dispose());
    executable.dispose();
    assert.equal(allocated(), 0);
});

test("a device reports failed allocations and its own removal as the public errors", async () => {
    const lost = await CPU.module.createDevice({ "resource": "short-lived" });
    assert.throws(() => lost.allocate(2 ** 52), (error) => error instanceof gw.errors.OutOfMemoryError
        && error.resource === "short-lived" && error.bytes === 2 ** 52);
    assert.equal(lost.alive, true);
    lost.destroy();
    assert.equal(lost.alive, false);
    assert.throws(() => lost.allocate(8), (error) => error instanceof gw.errors.ResourceLostError && error.resource === "short-lived");
    assert.equal(gw.memory().bytes["short-lived"], undefined);
});

test("an executable cannot be used after it was disposed", () => {
    const { graph, ops } = newGraph();
    const executable = new Executable(graph, { "fetches": [ops.neg(ops.input("x", [2]))] }, { "backend": CPU.name, device });
    executable.dispose();
    executable.dispose();
    using x = new Tensor([1, 2], [2]);
    assert.throws(() => executable.run({ "feeds": { x } }), /has been disposed/);
    assert.throws(() => executable.plan(), /has been disposed/);
    assert.equal(allocated(), 0);
});

// --- Kernel choice ----------------------------------------------------------------------------

test("a forced kernel is used even where the op would have been fused", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const fetches = [ops.add(ops.exp(x), 1)];
    const kernelsOf = (kernels) => {
        const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device, kernels });
        const names = executable.plan().nodes.map((node) => `${node.op} -> ${node.kernel}`);
        using fed = new Tensor([0, 1, 2], [3]);
        const [result] = executable.run({ "feeds": { "x": fed } });
        const values = Array.from(result[VALUES]);
        result.dispose();
        executable.dispose();
        return { names, values };
    };
    const fused = kernelsOf({});
    assert.deepEqual(fused.names, [`fused(exp, add) -> ${GENERATED}`]);
    const forced = kernelsOf({ "add": "js.add.reference" });
    assert.deepEqual(forced.names, [`fused(exp) -> ${GENERATED}`, "add -> js.add.reference"]);
    assert.deepEqual(forced.values, fused.values);
});

test("a forced kernel that cannot do the job is refused with a reason", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2, 2]);
    const step = { "fetches": [ops.matmul(ops.reshape(x, [4, 1]), ops.reshape(x, [1, 4]))] };
    const compile = (kernels) => new Executable(graph, step, { "backend": CPU.name, device, kernels });

    assert.throws(() => compile({ "reshape": "js.reshape.reference" }), /Op "reshape" has no kernels to choose from: its result shares the memory of its input/);
    assert.throws(() => compile({ "matmul": "nope" }), new RegExp(`Kernel "nope" cannot run op "matmul" on backend "${CPU.name}". Kernels that can: (wasm.matmul.simd, )?js.matmul.reference, js.matmul.rows`));

    const create = () => ({ "run": () => new Float32Array(16) });
    registerKernel({ "op": "matmul", "backend": "js", "name": "test.matmul.ints", "dtypes": ["int32"], create });
    assert.throws(() => compile({ "matmul": "test.matmul.ints" }), /Kernel "test.matmul.ints" cannot run op "matmul" with dtype float32 on this device/);

    // Shape limits are only known when a batch size is prepared; nothing leaks then either.
    registerKernel({ "op": "matmul", "backend": "js", "name": "test.matmul.never", "supports": () => false, create });
    const executable = compile({ "matmul": "test.matmul.never" });
    using fed = new Tensor([1, 2, 3, 4], [2, 2]);
    assert.throws(() => executable.run({ "feeds": { "x": fed } }), /Kernel "test.matmul.never" cannot run op "matmul" here/);
    executable.dispose();
    assert.equal(allocated(), 0);
});

test("a kernel is found even if cost estimates are not numbers", () => {
    const create = () => ({ "run": () => new Float32Array(0) });
    assert.throws(() => registerKernel({ "op": "dim", "backend": "test-costs", "name": "test.dim.bad", "cost": 5, create }), /"cost" and "supports" must be functions/);
    registerKernel({ "op": "dim", "backend": "test-costs", "name": "test.dim.nan", "cost": () => NaN, create });
    const node = { "op": "dim", "attrs": {}, "inputs": [], "output": { "shape": [], "dtype": "int32" } };
    assert.equal(selectKernel(node, "test-costs", device).name, "test.dim.nan");
    registerKernel({ "op": "dim", "backend": "test-costs", "name": "test.dim.priced", "cost": () => 3, create });
    assert.equal(selectKernel(node, "test-costs", device).name, "test.dim.priced");
});

test("equal fused groups of different programs share one generated function", () => {
    assert.equal(getGenerator("js").emit, emitElementwise);
    assert.equal(getGenerator("nowhere"), null);
    const sourceOf = (extra) => {
        const { graph, ops } = newGraph();
        // Unrelated values in front shift the numbering of the program's values.
        const unrelated = Array.from({ "length": extra }, (_, index) => ops.transpose(ops.input(`other${index}`, [2, 2])));
        const x = ops.input("x", [3]);
        const program = fuse(buildProgram(graph, { "fetches": [...unrelated, ops.add(ops.exp(x), 1)] }), () => true);
        const group = program.instructions.find((unit) => unit.fused);
        return emitElementwise(group, program.values, program.values.map((value) => [...value.shape])).source;
    };
    assert.equal(sourceOf(0), sourceOf(3));
});

test("no more than four prepared plans hold memory, also while the plan of a fifth batch size is prepared", () => {
    // The CPU device, counting the buffers it holds.
    let live = 0;
    let most = 0;
    const counting = wrapped({
        "allocate": (bytes) => {
            live++;
            most = Math.max(most, live);
            return device.allocate(bytes);
        },
        "free": (buffer) => {
            live--;
            device.free(buffer);
        }
    });
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const result = ops.reduceSum(ops.matmul(ops.relu(x), ops.constant(new Float32Array(12).fill(0.5), [4, 3])), [1]);
    const executable = new Executable(graph, { "fetches": [result] }, { "backend": CPU.name, "device": counting });
    const runWith = (batch) => {
        const fed = new Tensor(new Float32Array(batch * 4).fill(1), [batch, 4]);
        executable.run({ "feeds": { "x": fed } }).forEach((tensor) => tensor.dispose());
        fed.dispose();
    };
    runWith(1);
    const perPlan = live;
    assert.ok(perPlan > 0);
    for (const batch of [2, 3, 4, 5, 6]) {
        runWith(batch);
    }
    assert.equal(live, 4 * perPlan);
    assert.equal(most, 4 * perPlan);
    executable.dispose();
    assert.equal(live, 0);
});

test("a batch size whose plan could not be prepared is not taken for the step's own", () => {
    // The first plan fails (a forced kernel that refuses its shapes, or memory): the step's own
    // batch size is still the first that runs, and only the others get plans for any batch size.
    const built = [];
    let fails = true;
    const plans = new PreparedPlans(true, (batch, keep, anyBatch) => {
        if (fails) {
            fails = false;
            throw new gw.errors.OutOfMemoryError(RESOURCE, 1024);
        }
        built.push([batch, anyBatch]);
        return { batch };
    }, () => {});
    assert.throws(() => plans.prepare(32), gw.errors.OutOfMemoryError);
    plans.prepare(8);
    plans.prepare(32);
    assert.deepEqual(built, [[8, false], [32, true]]);
});

test("a composite op on a multiple of the batch dimension is lowered where no kernel runs it", async () => {
    // "js" has no kernels of softmax, sigmoid or logSoftmax for float16, fp8 or bfloat16, so these
    // are lowered, on placeholders whose shapes hold the multiple (once a compile error). sigmoid's
    // decomposition also gave float32 for a packed float, the 1s it adds being float32: lowering
    // refused it, and the interpreter gave a float32 value where the op said fp8.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4, 3]);
    const fetches = [
        ops.softmax(ops.reshape(ops.cast(x, "float16"), [-1, 3])),
        ops.sigmoid(ops.reshape(ops.cast(x, "fp8_e4m3"), [-1, 3])),
        ops.logSoftmax(ops.reshape(ops.cast(x, "bfloat16"), [-1, 3]))
    ];
    const values = Array.from({ "length": 24 }, (_, index) => Math.sin(index) * 3);
    runEveryWay(graph, fetches, { "x": [values, [2, 4, 3], "float32"] });
    // The same in a layer of the user's own, which model.create() compiles.
    class Merged extends gw.layers.Layer {
        call([input], builder) {
            const rows = builder.softmax(builder.reshape(builder.cast(input, "float16"), [-1, 3]));
            return builder.cast(builder.reshape(rows, [-1, 4, 3]), "float32");
        }
    }
    const input = new gw.layers.Input({ "shape": [4, 3] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new Merged().connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const probe = new gw.data.Tensor(values, [2, 4, 3]);
    const output = await model.predict(probe);
    assert.deepEqual(output.shape, [2, 4, 3]);
    [probe, output].forEach((tensor) => tensor.dispose());
    await model.dispose();
});

test("a graph input with a multiple of the batch dimension can be built, but not fed", () => {
    const { graph, ops } = newGraph();
    const merged = ops.input("merged", [batchTimes(2), 3]);
    const tensor = new Tensor(new Float32Array(12), [4, 3]);
    assert.throws(() => run(graph, { "feeds": { "merged": tensor }, "fetches": [ops.neg(merged)] }), /multiple of the batch dimension, \[batch\*2, 3\], which cannot be fed/);
    tensor.dispose();
});

test("work whose attributes differ only as 0 and -0 is not merged into one", () => {
    gw.ops.define({
        "name": "edgeScaleBy", "inputs": ["x"], "attrs": { "factor": { "type": "number" } }, "args": ["factor"],
        "shape": ([x]) => x, "dtype": ([x]) => x,
        "reference": ([x], { factor }) => Float32Array.from(x.data, (value) => value * factor)
    });
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    const fetches = [ops.edgeScaleBy(x, 0), ops.edgeScaleBy(x, -0)];
    const feeds = { "x": new Tensor([1, 2], [2]) };
    const expected = run(graph, { feeds, fetches });
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    const compiled = executable.run({ feeds });
    assert.ok(Object.is(compiled[1][VALUES][0], -0) && Object.is(compiled[0][VALUES][0], 0));
    compiled.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES]));
    executable.dispose();
});

test("an input that broadcastTo made larger stays large where the op's rule takes only that size", () => {
    // quantize's scale must broadcast to x: [3] does to [4, 3], not to [4, 1].
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4, 1]);
    const scale = ops.input("scale", [3]);
    const fetches = [ops.quantize(ops.broadcastTo(x, [4, 3]), scale, "int8")];
    const feeds = { "x": new Tensor([1, 2, 3, 4], [4, 1]), "scale": new Tensor([1, 2, 4], [3]) };
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    assert.deepEqual(executable.run({ feeds })[0][VALUES], run(graph, { feeds, fetches })[0][VALUES]);
    executable.dispose();
});

test("a decomposition that gives another dtype than its op is refused by the interpreter too", () => {
    gw.ops.define({ "name": "edgeWrongDType", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "decompose": (ops, [x]) => ops.cast(x, "float64") });
    const { graph, ops } = newGraph();
    const y = ops.edgeWrongDType(ops.input("x", [2]));
    const message = /The decomposition of op "edgeWrongDType" gives \[2\] of float64, but the op \[2\] of float32/;
    assert.throws(() => run(graph, { "feeds": { "x": new Tensor([1, 2], [2]) }, "fetches": [y] }), message);
    assert.throws(() => new Executable(graph, { "fetches": [y] }, { "backend": CPU.name, device }), message);
});

// Every unit of a fused program reads only values from outside the step or of units before it.
function assertUnitsInOrder(program) {
    const ready = new Set(program.values.flatMap((value, index) => (value.kind === "computed" ? [] : [index])));
    for (const unit of program.instructions) {
        unit.inputs.forEach((input) => assert.ok(ready.has(input), `value ${input} is computed before it is read`));
        (unit.fused ? unit.members.map((member) => member.output) : [unit.output]).forEach((output) => ready.add(output));
    }
}

test("fusion sees a cycle through a group that came to need a later one", () => {
    // By side (keyOf): a and b are one group, s another, t a third. b reads t, which was made
    // after s: the group of a and b now needs t, and so does s, which reads a. c reads s and t,
    // and must not join t's group, which s needs through a's.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const y = ops.input("y", [3]);
    const a = ops.exp(x);
    const s = ops.neg(a);
    const t = ops.abs(y);
    const b = ops.add(a, t);
    const c = ops.mul(s, t);
    const program = buildProgram(graph, { "fetches": [b, c] });
    const side = new Map([["exp", 1], ["add", 1], ["neg", 2], ["abs", 3], ["mul", 3]]);
    const fused = fuse(program, () => true, { "keyOf": (instruction) => side.get(instruction.op) });
    assertUnitsInOrder(fused);
    assert.deepEqual(fused.instructions.map((unit) => unit.members.map((member) => member.op)), [["abs"], ["exp", "add"], ["neg"], ["mul"]]);
});

// A fixed bug: every instruction that joined a group walked all that the group needs, so fusion
// took time with the square of a program's length (10 s for 20 000 instructions, now well under 1).
test("fusion of a long program takes time with its length, not with the square of it", () => {
    const { graph, ops } = newGraph();
    let hidden = ops.input("x", [8, 4]);
    for (let step = 0; step < 4000; step++) {
        hidden = ops.tanh(ops.mul(ops.add(hidden, 0.1), ops.reduceMax(hidden, [-1], true)));
    }
    const program = buildProgram(graph, { "fetches": [hidden] });
    const start = performance.now();
    const fused = fuse(program, () => true);
    const elapsed = performance.now() - start;
    assertUnitsInOrder(fused);
    assert.equal(fused.instructions.length, 8000);
    assert.ok(elapsed < 5000, `fusing ${program.instructions.length} instructions took ${Math.round(elapsed)} ms`);
});

// A fixed bug: the number of phases was Math.max() of one argument per unit, which a step of
// about 125,000 units or more failed with "Maximum call stack size exceeded".
test("the phases of a step on a device are planned for any number of units", () => {
    const count = 200000;
    // A chain on the device, but one unit in the middle on the host: a second phase from there.
    const units = Array.from({ "length": count }, (_, index) => ({ "inputs": index === 0 ? [] : [index - 1], "output": index }));
    const sides = { "locationOf": (unit) => (unit.output === count / 2 ? HOST : DEVICE) };
    const { phases, phaseOf, order, endOf } = planPhases(units, units.map((unit) => sides.locationOf(unit)), sides);
    assert.equal(phases.length, 2);
    assert.deepEqual([phaseOf.get(units[0]), phaseOf.get(units[count / 2]), phaseOf.get(units[count - 1])], [0, 1, 1]);
    assert.equal(order.length, count);
    assert.deepEqual(endOf, [count / 2 - 1, count - 1]);
});

test("a reduction of a codebook runs on several threads: the job names no dtype that a worker does not know", async () => {
    // Its threads' workers know only the built-in dtypes; the reduction's job used to carry the
    // codebook's name, which a worker looked up and did not find.
    const codebook = new gw.dtypes.Codebook({ "levels": [-2, -0.5, 0, 0.75, 3] });
    const threaded = await CPU.module.createDevice({ "resource": `${RESOURCE}-threads`, "options": { "threads": 2 } });
    const { graph, ops } = newGraph();
    // Large enough to be shared among the threads (THREAD_WORK).
    const x = ops.cast(ops.input("x", [64, 4096]), codebook.name);
    const fetches = [ops.reduceMax(x, [1]), ops.softmax(x)];
    const values = Array.from({ "length": 64 * 4096 }, (_, index) => ((index * 7919) % 13) - 6);
    const tensors = { "x": new Tensor(values, [64, 4096]) };
    const expected = run(graph, { "feeds": tensors, fetches });
    // The "js" kernel, whose job it was ("wasm" runs a codebook as float32 in a kernel of its own).
    const kernels = { "reduceMax": "js.reduceMax.rows" };
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, "device": threaded, kernels });
    try {
        const jobs = threaded.pool.jobs;
        const actual = executable.run({ "feeds": tensors });
        assert.ok(threaded.pool.jobs > jobs, "the threads ran the reduction");
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index}`));
        [...actual, ...expected].forEach((tensor) => tensor.dispose());
    } finally {
        executable.dispose();
        threaded.destroy();
        tensors.x.dispose();
    }
});

test("an integer product of cast codes times an integer scale is no dequantized product, and compiles", () => {
    // mul(cast(codes), scale) with an int32 scale looks like dequantize's decomposition, but
    // dequantize takes a float scale: the rewrite to dequantizedMatmul threw for it.
    const { graph, ops } = newGraph();
    const weight = ops.mul(ops.cast(ops.input("codes", [2, 2], "int8"), "int32"), ops.input("scale", [2], "int32"));
    const fetches = [ops.matmul(ops.input("x", [2, 2], "int32"), weight)];
    const values = runEveryWay(graph, fetches, { "x": [[1, 2, 3, 4], [2, 2], "int32"], "codes": [[1, -2, 3, 4], [2, 2], "int8"], "scale": [[3, 5], [2], "int32"] });
    assert.deepEqual(values, [[21, 30, 45, 50]]);
});

test("a composite op that only the device has a kernel for is kept on a device with memory of its own", () => {
    // maxPool's only kernels are the GPUs': the host's "js" has none. Keeping a composite op asked
    // for a kernel on the host too, as placement might put the op there, so a GPU ran max pooling
    // as its windows' copies; placement puts work the device runs on the host only where the host
    // has a kernel of its own.
    registerKernel({ "op": "maxPool", "backend": "test-device-only", "name": "test.maxPool.windows", "dtypes": ["float32"], "create": () => ({ "run": () => null }) });
    const device = { "features": new Set(), "hostMemory": false, "canStore": () => true };
    const sides = new Sides({ "backend": "test-device-only", device, "overrides": {}, "fusion": false });
    const description = (dtype) => ({ "op": "maxPool", "attrs": { "window": [2, 2], "strides": null, "padding": "valid" }, "inputs": [{ "shape": [2, 4, 4, 3], dtype }], "output": { "shape": [2, 2, 2, 3], dtype } });
    assert.equal(sides.keepsComposite(description("float32")), true);
    // A dtype its kernel does not take is the decomposition's.
    assert.equal(sides.keepsComposite(description("float16")), false);
    // So is one the device does not store, which placement puts on the host: the host must run
    // it there too ("vulkan" without float64 lost a step of sigmoid in float64 without fusion).
    registerKernel({ "op": "maxPool", "backend": "test-device-only", "name": "test.maxPool.wide", "dtypes": ["float64"], "create": () => ({ "run": () => null }) });
    const narrow = new Sides({ "backend": "test-device-only", "device": { ...device, "canStore": (dtype) => dtype !== "float64" }, "overrides": {}, "fusion": false });
    assert.equal(narrow.keepsComposite(description("float64")), false);
    assert.equal(narrow.keepsComposite(description("float32")), true);
    // On the host it is lowered: "js" has no kernel of its own for it.
    assert.equal(new Sides({ "backend": "js", "device": { "features": new Set() }, "overrides": {}, "fusion": false }).keepsComposite(description("float32")), false);
});

test("a value that only dim reads stays inside its fused group, and dim still counts its shape", () => {
    // dim reads a value's shape alone: a batch normalization's gradient counted its samples from
    // the normalized float32 values, which the forward kernel then wrote out for nothing.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const normalized = ops.exp(x);
    const next = ops.neg(normalized);
    const count = ops.cast(ops.dim(normalized, 0), "float32");
    const fetches = [next, count];
    const [group] = fuse(buildProgram(graph, { fetches }), () => true).instructions.filter((unit) => unit.fused && unit.members.some((member) => member.op === "exp"));
    assert.deepEqual(group.outputs.length, 1, "the group writes only what another unit reads");
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    const feeds = { "x": new Tensor([1, -2, 0.5, 3, 0, -1], [2, 3]) };
    const results = executable.run({ feeds });
    assert.deepEqual(Array.from(results[1][VALUES]), [2]);
    assert.deepEqual(Array.from(results[0][VALUES]), Array.from(run(graph, { feeds, fetches })[0][VALUES]));
    results.forEach((tensor) => tensor.dispose());
    executable.dispose();
});

// A fixed bug: the groups were placed by a function that called itself along a chain of groups,
// which a chain of about 6,000 units that an earlier group came to need overflowed.
test("fusion places a group that an early group needs after a chain of any length", () => {
    const { graph, ops } = newGraph();
    const early = ops.mul(ops.input("x", [BATCH, 1]), 2);
    let chain = ops.input("y", [BATCH, 1]);
    for (let step = 0; step < 12000; step++) {
        chain = ops.reduceSum(chain, [1], true);
    }
    const fused = fuse(buildProgram(graph, { "fetches": [ops.add(early, chain)] }), () => true);
    assertUnitsInOrder(fused);
    assert.equal(fused.instructions.length, 12001);
});

// Fixed bugs of a device with memory of its own, seen on a stand-in of one: a packed variable
// (int8, not trained) that a step assigned was held plain from then on, while other plans still
// read it packed; and a reduction of a group's work, which reads many elements for each it
// writes, was given the variable it reads as its result.
test("a variable that the graph assigns is not read packed, and no reduction that reads a variable assigns it in place", () => {
    const { graph, ops } = newGraph();
    const mask = graph.addVariable("mask", [4], { "dtype": "int8", "trainable": false });
    const kept = graph.addVariable("kept", [4], { "dtype": "int8", "trainable": false });
    const read = ops.add(ops.cast(ops.read(mask), "float32"), ops.cast(ops.read(kept), "float32"));
    ops.assign(mask, ops.cast(ops.input("x", [4]), "int8"));
    // The step that reads does not assign: the graph's other step does.
    const program = buildProgram(graph, { "fetches": [read] });
    const device = { "packed": { "bitsOf": () => 8 } };
    const packed = packedReads(program, fuse(program, () => true).instructions, device, () => true);
    assert.deepEqual([...packed.keys()].map((index) => program.values[index].name), ["kept"]);

    const values = [{ "kind": "variable", "name": "v" }, { "kind": "input" }, { "kind": "computed" }];
    const sides = { "locationOf": () => DEVICE };
    const assigns = [{ "variable": "v", "index": 2, "staging": null }];
    const inPlace = (unit) => inPlaceAssigns({ values }, [unit], sides, assigns, (index) => index, new Set()).length;
    const unit = { "fused": true, "inputs": [0, 1], "outputs": [2], "members": [] };
    assert.equal(inPlace(unit), 1);
    assert.equal(inPlace({ ...unit, "reduction": {} }), 0);
    assert.equal(inPlace({ ...unit, "statistics": {} }), 0);
    // A reduction that does not read the variable writes straight into it.
    assert.equal(inPlace({ ...unit, "inputs": [1], "reduction": {} }), 1);
});

// Fixed bugs of a step that ends its turn at its one submit, on a device with memory of its own:
// a variable only the host holds was read after the submit although the step had assigned it at
// the submit, so that the read saw the new value; and a host value computed after the submit shared
// its array with one computed before it, which the next run, already at work, overwrote.
test("a turn does not end early where a variable read after the submit is assigned at it, and host values on the two sides of the device's work share no array", () => {
    const values = [{ "kind": "input", "dtype": "float32" }, { "kind": "input", "dtype": "float64" }, { "kind": "computed", "dtype": "float32" }, { "kind": "variable", "name": "scale", "dtype": "float64" }, { "kind": "computed", "dtype": "float64" }, { "kind": "computed", "dtype": "float64" }];
    const first = { "inputs": [1], "output": 5 };
    const onDevice = { "inputs": [0], "output": 2 };
    const last = { "inputs": [2, 3], "output": 4 };
    const units = [first, onDevice, last];
    const phases = [{ "sends": true, "downloads": [2] }, { "sends": false, "downloads": [] }];
    const phaseOf = new Map([[first, 0], [onDevice, 0], [last, 1]]);
    const origin = ["input", "input", DEVICE, "variable", HOST, HOST];
    const end = (hostAssigns) => turnEndOf(phases, units, phaseOf, origin, { values, hostAssigns, "variablesOnDevice": [], "canStore": (dtype) => dtype !== "float64" });
    assert.deepEqual([...end([]).deferred], [3]);
    assert.deepEqual([...end([{ "variable": "scale", "index": 4 }]).deferred], [3], "a value of after the submit is assigned after the read");
    assert.equal(end([{ "variable": "scale", "index": 1 }]), null, "an input is assigned at the submit");
    assert.equal(end([{ "variable": "scale", "index": 5 }]), null, "and so is host work of before it");

    const sides = { "locationOf": (unit) => (unit === onDevice ? DEVICE : HOST) };
    assert.deepEqual([...computedAfterDevice(units, phases, phaseOf, sides)], [4]);
});

// A fixed bug: the group whose work a reduction took a copy of stayed in the program where nothing
// else read it, and ran with nothing to write.
test("the work that only a reduction read is gone once the reduction reads a copy of it", () => {
    const { graph, ops } = newGraph();
    const sum = ops.reduceSum(ops.mul(ops.input("a", [4, 3]), ops.input("b", [4, 3])), [1]);
    const program = buildProgram(graph, { "fetches": [sum] });
    const copied = copiesForReductions(program, fuse(program, (instruction) => instruction.elementwise), () => true);
    assert.deepEqual(copied.program.instructions.map((instruction) => instruction.op), ["mul", "reduceSum"]);
    assert.ok(copied.keys.has(copied.program.instructions[0]), "the product left is the copy");
});

// A fixed bug: an op with a kernel forced by name was kept as one op whatever its inputs' dtypes,
// so that "js.dense.rows" ran a float32 product with a float64 bias and rounded the product as
// float64, not as the decomposition rounds it.
test("a composite op's forced kernel runs only the nodes whose inputs it takes: the others are their decompositions", () => {
    const { graph, ops } = newGraph();
    const numbers = (count) => Array.from({ "length": count }, (_, k) => Math.sin(k * 12.9898) * 3.7);
    const fetches = [ops.add(ops.matmul(ops.input("x", [5, 7]), ops.input("k", [7, 6])), ops.input("b", [6], "float64"))];
    const feeds = { "x": [numbers(35), [5, 7], "float32"], "k": [numbers(42), [7, 6], "float32"], "b": [numbers(6), [6], "float64"] };
    compareWithInterpreter(graph, { fetches }, feeds, { "backend": CPU.name, device, "kernels": { "dense": "js.dense.rows" } });
});
