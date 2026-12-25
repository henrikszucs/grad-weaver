// The "wasm" backend's own parts: its memory (an arena in a WebAssembly memory that grows), its
// device, plans and variables that stay right when the memory grows under them, the store that
// keeps variables in the memory, and how the backend is offered. Everything else of it is the
// "js" kernels, which the whole suite tests on "wasm" with `npm run test:wasm`.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { listKernels, registerKernel } from "../../../src/backend/kernels.js";
import cuda from "../../../src/backend/cuda/index.js";
import vulkan from "../../../src/backend/vulkan/index.js";
import wasm from "../../../src/backend/wasm/index.js";
import { WasmMemory } from "../../../src/backend/wasm/memory.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { MemoryVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, newGraph } from "../../helpers/helpers.js";

const PAGE = 65536;

test("the memory hands out aligned regions that do not overlap, and reuses what is freed", () => {
    const memory = new WasmMemory();
    const sizes = [1, 3, 16, 17, 100, 0, 4096];
    const regions = sizes.map((size) => memory.allocate(size));
    const ends = regions.map((region) => [region.offset, region.offset + Math.max(region.byteLength, 1)]).sort((a, b) => a[0] - b[0]);
    for (let i = 0; i < ends.length; i++) {
        assert.equal(ends[i][0] % 16, 0);
        assert.ok(i === 0 || ends[i - 1][1] <= ends[i][0], "regions overlap");
    }
    assert.equal(memory.allocatedBytes, sizes.reduce((sum, size) => sum + size, 0));
    // Freed neighbours merge (16 bytes each), so a region as large as all three fits where they were.
    const [first, second, third] = regions;
    [second, first, third].forEach((region) => assert.equal(memory.free(region), true));
    assert.equal(memory.free(first), false, "a region is freed once");
    const merged = memory.allocate(40);
    assert.equal(merged.offset, first.offset);
    assert.equal(memory.byteLength, PAGE);
    assert.equal(memory.generation, 0);
});

test("the memory grows when nothing free fits, keeps its contents, and says so by its generation", () => {
    const memory = new WasmMemory();
    const small = memory.allocate(8);
    memory.arrayOf(small, Float64Array).set([Math.PI]);
    const stale = memory.arrayOf(small, Float64Array);
    const large = memory.allocate(3 * PAGE);
    assert.ok(memory.byteLength >= 4 * PAGE);
    assert.equal(memory.generation, 1);
    // Growing detaches an unshared memory's buffer: the old array is empty, a new one is right.
    assert.equal(stale.length, 0);
    assert.equal(memory.arrayOf(small, Float64Array)[0], Math.PI);
    assert.equal(memory.arrayOf(large, Uint8Array).length, 3 * PAGE);
    // Growing again only where the free tail is too small: by at least a quarter of the size.
    memory.free(large);
    memory.allocate(3 * PAGE);
    assert.equal(memory.generation, 1);
    assert.throws(() => memory.allocate(2 ** 33), RangeError);
});

test("the memory grows by what is needed where the engine refuses the quarter more it asks for", () => {
    const memory = new WasmMemory();
    memory.allocate(40 * 65536);
    const pages = memory.byteLength / 65536;
    // An engine that gives at most 2 pages at a time: a quarter of the memory is more.
    const grow = memory.memory.grow.bind(memory.memory);
    const asked = [];
    memory.memory.grow = (count) => {
        asked.push(count);
        if (count > 2) {
            throw new RangeError("WebAssembly.Memory.grow(): Maximum memory size exceeded");
        }
        return grow(count);
    };
    const region = memory.allocate(memory.byteLength - 40 * 65536 + 65536);
    assert.equal(asked.length, 2);
    assert.ok(asked[0] > 2 && asked[1] <= 2, `asked for ${asked}`);
    assert.equal(memory.byteLength / 65536, pages + asked[1]);
    assert.equal(memory.arrayOf(region, Uint8Array).length, region.byteLength);
    // What it needs is refused too: the engine's error, once.
    assert.throws(() => memory.allocate(10 * 65536), RangeError);
    assert.equal(asked.length, 4);
    assert.equal(asked[3], 10);
});

test("a shared memory grows without making older arrays stale", () => {
    const memory = new WasmMemory({ "shared": true });
    const region = memory.allocate(4);
    const array = memory.arrayOf(region, Int32Array);
    memory.allocate(2 * PAGE);
    array[0] = 7;
    assert.equal(memory.generation, 1);
    assert.equal(memory.arrayOf(region, Int32Array)[0], 7);
    assert.ok(memory.memory.buffer instanceof SharedArrayBuffer);
});

test("a device counts its memory, reports failures as the public errors, and frees all when removed", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-device" });
    const region = device.allocate(1000);
    assert.equal(gw.memory().bytes["wasm-device"], 1000);
    device.free(region);
    device.free(region);
    assert.equal(gw.memory().bytes["wasm-device"], undefined);
    // More than a memory holds is a buffer outside them (wasm-outside.test.js): what no engine gives fails.
    assert.throws(() => device.allocate(2 ** 50), (error) => error instanceof gw.errors.OutOfMemoryError && error.bytes === 2 ** 50);
    device.allocate(64);
    device.destroy();
    assert.equal(device.alive, false);
    assert.equal(gw.memory().bytes["wasm-device"], undefined);
    assert.throws(() => device.allocate(8), gw.errors.ResourceLostError);
    // Freeing after the removal does nothing.
    device.free(region);
});

// A step with variables that it reads and assigns (a swap among them), a product and fused
// element-wise work, fed a batch.
function training() {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64]);
    const weights = graph.addVariable("weights", [64, 32], { "initialValue": Array.from({ "length": 64 * 32 }, (_, i) => Math.sin(i) / 8) });
    const a = graph.addVariable("a", [32], { "initialValue": Array.from({ "length": 32 }, (_, i) => i) });
    const b = graph.addVariable("b", [32]);
    const hidden = ops.tanh(ops.add(ops.matmul(x, ops.read(weights)), ops.read(a)));
    const loss = ops.reduceMean(ops.mul(hidden, hidden));
    ops.assign(a, ops.read(b));
    ops.assign(b, ops.add(ops.read(a), ops.reduceSum(hidden, [0])));
    ops.assign(weights, ops.mul(ops.read(weights), 0.99));
    const assigns = graph.nodes.filter((node) => node.op === "assign");
    return { graph, "fetches": [loss, hidden], assigns, "names": ["weights", "a", "b"] };
}

const batchOf = (rows, seed) => new Tensor(Float32Array.from({ "length": rows * 64 }, (_, i) => Math.cos(i * seed)), [rows, 64]);

test("steps give the interpreter's results bit for bit while the memory grows under their plans and variables", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-growth" });
    const { graph, fetches, assigns, names } = training();
    const executable = new Executable(graph, { fetches, assigns }, { "backend": "wasm", device });
    const expectedStore = new VariableStore(graph);
    const store = new MemoryVariableStore(graph, device);
    // Batch sizes that need new plans, between which the memory grows: by the plans themselves,
    // and by regions taken from outside (a detached array would hold no values at all).
    const outside = [];
    for (const [step, rows] of [1, 2, 300, 1, 2, 300, 7].entries()) {
        if (step % 2 === 1) {
            outside.push(device.allocate(PAGE * (step + 1)));
        }
        using x = batchOf(rows, step + 1);
        const expected = run(graph, { "feeds": { x }, fetches, "variables": expectedStore });
        const actual = executable.run({ "feeds": { x }, "variables": store });
        expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `step ${step}, fetch ${index}`));
        [...expected, ...actual].forEach((tensor) => tensor.dispose());
        for (const name of names) {
            assertSameValues(store.get(name).data, expectedStore.get(name).data, `step ${step}, ${name}`);
        }
    }
    assert.ok(device.generation >= 3);
    // The variables are in the device's memory.
    assert.equal(store.get("weights").data.buffer, device.memory.buffer);
    executable.dispose();
    store.dispose();
    outside.forEach((region) => device.free(region));
    assert.equal(gw.memory().bytes["wasm-growth"], undefined);
    device.destroy();
});

test("the variable store copies values in and out, and gives each pass accumulators of its own", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-store" });
    const { graph } = training();
    const store = new MemoryVariableStore(graph, device);
    const saved = store.hostData("a");
    store.set("a", new Float32Array(32).fill(5));
    assert.equal(saved[3], 3, "hostData() is a copy");
    assert.equal(store.get("a").data[3], 5);
    assert.throws(() => store.set("a", new Float64Array(32)), /does not fit variable "a"/);
    const own = store.withOwn(["b"]);
    own.set("b", new Float32Array(32).fill(1));
    assert.equal(store.get("b").data[0], 0);
    own.set("a", new Float32Array(32).fill(2));
    assert.equal(store.get("a").data[0], 2, "the others are shared");
    own.dispose();
    // The memory of the two variables used: one never read has none (variable-stores.test.js).
    const bytes = (32 + 32) * 4;
    assert.equal(gw.memory().bytes["wasm-store"], bytes);
    store.dispose();
    assert.equal(gw.memory().bytes["wasm-store"], undefined);
    device.destroy();
});

test("\"wasm\" runs the \"js\" kernels, also those registered after it, under their own names", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 8], "int32");
    const output = ops.exp(ops.matmul(x, ops.constant(new Int32Array(64).fill(3), [8, 8], "int32")));
    const device = await wasm.createDevice({ "resource": "wasm-kernels" });
    const executable = new Executable(graph, { "fetches": [output] }, { "backend": "wasm", device });
    // Its own kernels take float32 and float64 products; integer ones run on the "js" kernel.
    assert.deepEqual(executable.plan(2).nodes.map((node) => `${node.op}:${node.kernel}`), ["matmul:js.matmul.rows", "fused(exp):js.generated"]);
    registerKernel({ "op": "neg", "backend": "js", "name": "test.wasm.neg", "cost": () => 0, "create": () => ({ "run": () => null }) });
    assert.ok(listKernels("wasm", "neg").some((kernel) => kernel.name === "test.wasm.neg"));
    assert.equal(listKernels("js", "neg").length, listKernels("wasm", "neg").length);
    executable.dispose();
    device.destroy();
});

test("the backend is offered by name, with threads, and picked by \"auto\" where there is no GPU", async () => {
    assert.equal(await gw.backend.isAvailable("wasm"), true);
    const id = await gw.backend.addResource({ "backend": "wasm", "options": { "threads": 2 } });
    assert.deepEqual(gw.backend.listResources().find((info) => info.id === id), { id, "backend": "wasm", "features": [], "dtypes": gw.backend.listResources().find((info) => info.id === id).dtypes, "threads": 2 });
    await gw.backend.removeResource(id);
    for (const threads of [0, 1.5, "2"]) {
        await assert.rejects(gw.backend.addResource({ "backend": "wasm", "options": { threads } }), /"threads" option of the "wasm" backend must be a whole number of at least 1/);
    }
    // "wasm" where "auto" finds no GPU: neither CUDA or Vulkan on a GPU they take, nor WebGPU on
    // a GPU (it passes over an adapter that runs on the CPU, lavapipe or SwiftShader).
    const chosen = await gw.backend.addResource({ "backend": "auto" });
    const native = await cuda.isAvailable({ "auto": true }) ? "cuda" : (await vulkan.isAvailable({ "auto": true }) ? "vulkan" : null);
    const gpu = native ?? (await webgpu.isAvailable({ "auto": true }) ? "webgpu" : null);
    assert.equal(gw.backend.listResources().find((info) => info.id === chosen).backend, gpu ?? "wasm");
    await gw.backend.removeResource(chosen);
});

// A fixed bug: the interpreter copied and set one assignment at a time, and this store keeps a
// variable's values in place, so the second half of a swap read what the first had written.
test("the interpreter's assignments are simultaneous on a store that keeps values in place", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-swap" });
    const { graph, ops } = newGraph();
    const a = graph.addVariable("a", [2], { "initialValue": [1, 2] });
    const b = graph.addVariable("b", [2], { "initialValue": [8, 9] });
    const [readA, readB] = [ops.read(a), ops.read(b)];
    ops.assign(a, readB);
    ops.assign(b, readA);
    for (const store of [new VariableStore(graph), new MemoryVariableStore(graph, device)]) {
        // A read that is fetched is the value at the start of the step (a fixed bug: the
        // fetches were copied after the assignments, which this store makes in place).
        const fetched = run(graph, { "fetches": [readA, readB], "variables": store });
        assert.deepEqual(fetched.map((tensor) => Array.from(tensor[VALUES])), [[1, 2], [8, 9]]);
        fetched.forEach((tensor) => tensor.dispose());
        assert.deepEqual(Array.from(store.get("a").data), [8, 9]);
        assert.deepEqual(Array.from(store.get("b").data), [1, 2]);
        store.dispose();
    }
    device.destroy();
});

// The store copies the values it is given into the variables' memory, so a step gives it those in
// the plan's own memory as they are, and copies only those that may be a variable's memory.
test("a step's assignments on a store that keeps values in place: swaps, shared values, fetched reads", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-assign" });
    const { graph, ops } = newGraph();
    const a = graph.addVariable("a", [2], { "initialValue": [1, 2] });
    const b = graph.addVariable("b", [2], { "initialValue": [8, 9] });
    const c = graph.addVariable("c", [2]);
    const d = graph.addVariable("d", [2]);
    const store = new MemoryVariableStore(graph, device);
    // Declared after the store was made, and only assigned: it gets its memory, more than a page
    // of it, when the first run starts.
    const late = graph.addVariable("late", [40000]);
    const [readA, readB, readC] = [ops.read(a), ops.read(b), ops.read(c)];
    const sum = ops.add(readA, readB);
    // A swap (each value another variable's memory), one value of the plan for two variables,
    // a view of a variable, and a value that is fetched as well.
    ops.assign(a, readB);
    ops.assign(b, ops.reshape(readA, [2]));
    ops.assign(c, sum);
    ops.assign(d, ops.add(readA, readB));
    ops.assign(late, ops.broadcastTo(ops.reduceSum(sum), [40000]));
    const step = { "fetches": [readA, readC, sum], "assigns": graph.nodes.filter((node) => node.op === "assign") };
    const executable = new Executable(graph, step, { "backend": "wasm", device });
    const expected = new VariableStore(graph);
    for (let round = 0; round < 3; round++) {
        const results = await executable.run({ "variables": store });
        const reference = run(graph, { "fetches": step.fetches, "variables": expected });
        results.forEach((tensor, index) => assertSameValues(tensor[VALUES], reference[index][VALUES], `round ${round}, fetch ${index}`));
        [...results, ...reference].forEach((tensor) => tensor.dispose());
        for (const name of graph.variables.keys()) {
            assertSameValues(store.get(name).data, expected.get(name).data, `round ${round}, ${name}`);
        }
    }
    // Three swaps; the reads fetched were the values before each.
    assert.deepEqual(Array.from(store.get("a").data), [8, 9]);
    assert.deepEqual(Array.from(store.get("c").data), [9, 11]);
    assert.deepEqual(Array.from(store.get("d").data), [9, 11]);
    assert.equal(store.get("late").data[39999], 20);
    // A pass's own store (withOwn()) takes them the same way.
    const own = store.withOwn(["c"]);
    (await executable.run({ "variables": own })).forEach((tensor) => tensor.dispose());
    assert.deepEqual([Array.from(own.get("c").data), Array.from(store.get("c").data), Array.from(store.get("a").data)], [[9, 11], [9, 11], [1, 2]]);
    own.dispose();
    executable.dispose();
    store.dispose();
    device.destroy();
});
