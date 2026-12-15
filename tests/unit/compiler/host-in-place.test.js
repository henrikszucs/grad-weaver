// Assignments made in place on a device whose memory is host memory and holds the variables
// (src/core/runtime/executable/host-in-place.js): a fused unit that computes a variable's new
// value after every other reader of it writes into the variable's own memory, and the plan holds
// no buffer for it; any other assignment goes through a buffer of the plan as before. Either way
// the variables and the fetches are the interpreter's, bit for bit, step after step.

import assert from "node:assert/strict";
import { test } from "node:test";
import { splitEveryJob } from "../../../src/backend/cpu/threads/run.js";
import wasm from "../../../src/backend/wasm/index.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { MemoryVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, newGraph, untilWorkersCompute } from "../../helpers/helpers.js";

const COUNT = 3000;
const random = new Random(3, "host-in-place");
const numbers = () => Array.from({ "length": COUNT }, (_, index) => (index % 97 === 5 ? NaN : random.normal()));

// A graph of an optimizer's kind: a gradient from the weights, then the moment's and the
// weights' new values, each from its old one. `more(ops, values)` adds to it and returns fetches.
function updates(more = () => []) {
    const { graph, ops } = newGraph();
    const weights = graph.addVariable("weights", [COUNT], { "initialValue": numbers() });
    const moment = graph.addVariable("moment", [COUNT], { "initialValue": numbers() });
    const count = graph.addVariable("count", [], { "initialValue": [0] });
    const [w, m] = [ops.read(weights), ops.read(moment)];
    const gradient = ops.tanh(ops.mul(w, 0.5));
    const newMoment = ops.add(ops.mul(m, 0.9), ops.mul(gradient, 0.1));
    ops.assign(moment, newMoment);
    ops.assign(weights, ops.sub(w, ops.mul(newMoment, 0.01)));
    ops.assign(count, ops.add(ops.read(count), 1));
    const fetches = [ops.reduceSum(gradient), ...more(ops, { graph, w, m, newMoment })];
    return { graph, fetches, "assigns": graph.nodes.filter((node) => node.op === "assign") };
}

// Runs the step three times on the device beside the interpreter; returns the plan's memory.
async function agrees({ graph, fetches, assigns }, device, makeStore = () => new MemoryVariableStore(graph, device)) {
    const executable = new Executable(graph, { fetches, assigns }, { "backend": "wasm", device });
    const store = makeStore(graph);
    const expected = new VariableStore(graph);
    for (let round = 0; round < 3; round++) {
        const results = await executable.run({ "variables": store });
        const reference = run(graph, { fetches, "variables": expected });
        results.forEach((tensor, index) => assertSameValues(tensor[VALUES], reference[index][VALUES], `round ${round}, fetch ${index}`));
        [...results, ...reference].forEach((tensor) => tensor.dispose());
        for (const name of graph.variables.keys()) {
            assertSameValues(store.get(name).data, expected.get(name).data, `round ${round}, ${name}`);
        }
    }
    const { peakMemory } = executable.plan();
    executable.dispose();
    store.dispose();
    return peakMemory;
}

test("an update that a fused unit computes is written into the variable's memory: the plan holds no buffer for it", async () => {
    const device = await wasm.createDevice({ "resource": "in-place" });
    const bytes = COUNT * 4;
    const plain = await agrees(updates(), device);
    // The new weights and the new moment need no buffer: what is left is the gradient's.
    assert.ok(plain < 2 * bytes, `${plain} bytes planned`);
    // What keeps an update a value of the plan, each one buffer of its size more: the old value
    // read by a later unit, the old value fetched, the new value fetched.
    const lateReader = await agrees(updates((ops, { w, newMoment }) => [ops.reduceSum(ops.mul(ops.exp(newMoment), w))]), device);
    const fetchedRead = await agrees(updates((ops, { m }) => [m]), device);
    const fetchedValue = await agrees(updates((ops, { newMoment }) => [newMoment]), device);
    for (const [name, planned] of Object.entries({ lateReader, fetchedRead, fetchedValue })) {
        assert.ok(planned >= plain + bytes, `${name}: ${planned} bytes planned, ${plain} without`);
    }
    // A view of the old value, read after the update.
    await agrees(updates((ops, { m }) => [ops.reduceSum(ops.reshape(m, [COUNT / 2, 2]), [0])]), device);
    // A store that does not hold its values in the device's memory: the step reads a copy of each
    // variable, and its new values go through buffers of the plan, got at the first run.
    await agrees(updates(), device, (graph) => new VariableStore(graph));
    device.destroy();
});

test("in-place updates on several threads, and on a store of a pass's own variables", async () => {
    const device = await wasm.createDevice({ "resource": "in-place-threads", "options": { "threads": 3 } });
    // The threads share every job, however small.
    splitEveryJob(device.pool);
    const step = updates();
    await agrees(step, device);
    await agrees(step, device, (graph) => new MemoryVariableStore(graph, device).withOwn(["moment"]));
    // The workers take part in the unit that reads and writes the same memory.
    const executable = new Executable(step.graph, { "fetches": step.fetches, "assigns": step.assigns }, { "backend": "wasm", device });
    const store = new MemoryVariableStore(step.graph, device);
    const expected = new VariableStore(step.graph);
    untilWorkersCompute(device, (round) => {
        executable.run({ "variables": store }).forEach((tensor) => tensor.dispose());
        run(step.graph, { "fetches": step.fetches, "assigns": step.assigns, "variables": expected }).forEach((tensor) => tensor.dispose());
        assertSameValues(store.get("weights").data, expected.get("weights").data, `run ${round}`);
    }, "an update in place");
    executable.dispose();
    store.dispose();
    device.destroy();
});
