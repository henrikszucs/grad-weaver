// Shared test helpers.

import assert from "node:assert/strict";
import { getDefaultBackend } from "../src/backend/registry.js";
import { createBuilder } from "../src/core/graph/builder.js";
import { Graph } from "../src/core/graph/graph.js";
import { run } from "../src/core/runtime/interpreter.js";
import { VariableStore } from "../src/core/runtime/variables/index.js";
import { Tensor } from "../src/core/tensor.js";

// The CPU backend that the tests run on: "js", or "wasm" under `npm run test:wasm`
// (tests/on-wasm.js). { name, module }: create a device with CPU.module.createDevice().
export const CPU = getDefaultBackend();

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
