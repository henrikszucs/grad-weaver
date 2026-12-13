// Shared test helpers. Those for models, which the GPU cases use in a browser too, are in
// models.js.

import assert from "node:assert/strict";
import { leaveToWorkers } from "../../src/backend/cpu/threads/run.js";
import { getDefaultBackend } from "../../src/backend/registry.js";
import { createBuilder } from "../../src/core/graph/builder.js";
import { Graph } from "../../src/core/graph/graph.js";
import { Executable } from "../../src/core/runtime/executable/index.js";
import { run } from "../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../src/core/tensor/index.js";

export { sizeOf } from "../../src/core/graph/shape.js";

// The CPU backend that the tests run on: "js", or "wasm" under `npm run test:wasm`
// (tests/helpers/on-wasm.js). { name, module }: create a device with CPU.module.createDevice().
export const CPU = getDefaultBackend();

// The kernel that runs a fused group of float32 and bool values on the tests' CPU backend: the
// generated code of "wasm" (backend/wasm/emit.js) or of "js". "wasm" runs a group of other
// values as "js"'s, "js.generated".
export const GENERATED = `${CPU.name}.generated`;

// The kernel that runs a product, a convolution, attention, normalization or a reduction of
// float32 or float64 values (matmul, dense, matmulTransposed where it reads its transposes in
// place, conv2d, conv2dBias, conv2dTranspose, conv2dKernelGradient, attention, attentionGrad;
// variance, normalize, normalizeGrad, reduceSum, reduceMean, reduceMax, reduceMaxGrad, in the
// forms the "wasm" kernels take) on the tests' CPU backend.
export function cpuKernel(op) {
    if (op.startsWith("attention")) {
        return `${CPU.name}.${op}.heads`;
    }
    if (CPU.name === "wasm") {
        return `wasm.${op}.simd`;
    }
    return ["variance", "normalize", "normalizeGrad", "reduceMaxGrad"].includes(op) ? `js.${op}.groups` : `js.${op}.rows`;
}

// A new graph with its op builder.
export function newGraph() {
    const graph = new Graph();
    return { graph, "ops": createBuilder(graph) };
}

// Runs a graph and resolves to plain data for each fetch: { shape, dtype, values }.
// Every tensor made for the run is disposed again.
export async function evaluate(graph, fetches, { feeds = {}, variables = null, assign = true } = {}) {
    const tensors = {};
    for (const [name, [values, shape, dtype]] of Object.entries(feeds)) {
        tensors[name] = new Tensor(values, shape, dtype ? { dtype } : {});
    }
    const store = variables ?? (graph.variables.size > 0 ? new VariableStore(graph) : null);
    const outputs = run(graph, { "feeds": tensors, fetches, "variables": store, assign });
    const results = [];
    for (const output of outputs) {
        results.push({ "shape": [...output.shape], "dtype": output.dtype, "values": Array.from(await output.data()) });
        output.dispose();
    }
    Object.values(tensors).forEach((tensor) => tensor.dispose());
    return results;
}

/**
 * Asserts that two arrays of numbers hold the same values, bit for bit, as the compiled steps
 * promise: -0 is not 0, and NaN is NaN whatever its bits, which JavaScript does not define (an
 * x86 CPU makes Infinity - Infinity a NaN with its sign bit set). assert.deepEqual compares typed
 * arrays by their bytes since Node 26, which tells such NaNs apart.
 */
export function assertSameValues(actual, expected, label) {
    assert.equal(actual.length, expected.length, `${label}: ${actual.length} values, not ${expected.length}`);
    for (let index = 0; index < expected.length; index++) {
        if (!Object.is(actual[index], expected[index])) {
            assert.fail(`${label}: [${index}] is ${Object.is(actual[index], -0) ? "-0" : actual[index]}, not ${Object.is(expected[index], -0) ? "-0" : expected[index]}`);
        }
    }
}

/**
 * Runs a step with the interpreter and as compiled, twice (the second run reuses what the first
 * prepared), and asserts that every result and variable is the same, bit for bit. `step` is
 * { fetches, assigns }; `feeds` maps names to [values, shape, dtype]; `options` go to the
 * Executable ({ backend, device, ... }). Returns the compiled results of the first run as plain
 * arrays.
 */
export function compareWithInterpreter(graph, step, feeds, options) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, dtype ? { dtype } : {})]));
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, step, options);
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

/**
 * Runs `once(round)` until the workers of a device's threads have computed some of what it runs,
 * at most 50 times, and once more with every chunk left to the workers (leaveToWorkers()) if
 * they took none, then asserts that they did: whether a worker takes a chunk before the calling
 * thread has taken them all depends on how busy the machine is (the test runner runs files side
 * by side, and the "wasm" kernels are quick). `what` names the work in the messages.
 */
export function untilWorkersCompute(device, once, what = "it") {
    const { jobs, workerChunks } = device.pool;
    for (let round = 0; round < 50 && device.pool.workerChunks === workerChunks; round++) {
        once(round);
    }
    // On a machine so busy that the calling thread took every chunk each time, once more with
    // the chunks left to the workers.
    if (device.pool.workerChunks === workerChunks) {
        leaveToWorkers(device.pool);
        try {
            once(50);
        } finally {
            leaveToWorkers(device.pool, false);
        }
    }
    assert.ok(device.pool.jobs > jobs, `the threads ran ${what}`);
    assert.ok(device.pool.workerChunks > workerChunks, `the workers computed some of ${what}`);
}

// Compares numbers with a tolerance that suits float32 results.
export function assertClose(actual, expected, tolerance = 1e-5) {
    assert.equal(actual.length, expected.length, `length: ${actual.length} != ${expected.length}`);
    actual.forEach((value, index) => {
        if (Number.isNaN(expected[index])) {
            assert.ok(Number.isNaN(value), `[${index}]: expected NaN, got ${value}`);
            return;
        }
        const allowed = tolerance * Math.max(1, Math.abs(expected[index]));
        assert.ok(Math.abs(value - expected[index]) <= allowed, `[${index}]: ${value} is not close to ${expected[index]}`);
    });
}
