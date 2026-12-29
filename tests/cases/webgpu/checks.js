// What the GPU cases share: two devices of the GPU, and the checks that compare results with
// the interpreter: integers and booleans exactly, floats within float32 precision (a GPU adds in
// another order, and its exp, log and division are accurate to a few units in the last place),
// narrow floats within a step of their own. Rounding to a narrow dtype must be exactly the
// host's. Like the cases, it imports only from src/ and uses nothing of Node.

import webgpu from "../../../src/backend/webgpu/index.js";
import { layoutOf } from "../../../src/backend/webgpu/dtypes.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { DeviceRefusedError } from "../../../src/errors.js";

// What `open()` resolves to, or { skipped } where it is refused a device (DeviceRefusedError,
// whose message says why): the cases treat a refused device as one that is not there.
export async function unlessRefused(open) {
    try {
        return await open();
    } catch (error) {
        if (error instanceof DeviceRefusedError) {
            return { "skipped": error.message };
        }
        throw error;
    }
}

// Two devices of the GPU, or { skipped } where there is none, or it is refused.
export async function openDevices() {
    if (!(await webgpu.isAvailable())) {
        // A browser without WebGPU (Playwright's WebKit on Linux), or with it and no adapter
        // (Firefox's on a machine without Vulkan).
        const browser = typeof window === "object" && typeof navigator === "object";
        return { "skipped": browser && !navigator.gpu ? "this browser has no WebGPU (navigator.gpu)" : "no WebGPU adapter here" };
    }
    return unlessRefused(async () => {
        const device = await webgpu.createDevice({ "resource": "test-gpu" });
        const plain = await webgpu.createDevice({ "resource": "test-gpu-32", "options": { "features": [] } }).catch((error) => {
            device.destroy();
            throw error;
        });
        return {
            device,
            plain,
            close() {
                device.destroy();
                plain.destroy();
            }
        };
    });
}

// --- Checks -----------------------------------------------------------------------------------

/** What a case throws where the device lacks what it needs (a limit, not a fault): see skipCase(). */
export class CaseSkipped extends Error {}

/**
 * Ends a case that cannot run on this device (a buffer larger than it holds, say) with `reason`:
 * the Vulkan runner (tests/vulkan/vulkan-node.js) skips it, strict runs too.
 */
export function skipCase(reason) {
    throw new CaseSkipped(reason);
}

/**
 * Ends a case of a shared group (one that "vulkan" and "cuda" run too) that is about "webgpu"
 * itself, `what` of it, where it runs on another backend: it skips there, with that reason.
 */
export function webgpuOnly(what) {
    if (gpuBackend.name !== "webgpu") {
        skipCase(`about "webgpu" itself (${what}), not "${gpuBackend.name}"`);
    }
}

export function check(condition, message) {
    if (!condition) {
        throw new Error(message);
    }
}

// Equal for numbers means Object.is: NaN equals NaN, and -0 is not 0.
export function same(actual, expected, label) {
    const equal = (a, b) => {
        if (typeof a === "number" || typeof b === "number") {
            return Object.is(a, b);
        }
        if (a === null || b === null || typeof a !== "object" || typeof b !== "object") {
            return a === b;
        }
        const keys = Object.keys(a);
        return keys.length === Object.keys(b).length && keys.every((key) => equal(a[key], b[key]));
    };
    check(equal(actual, expected), `${label}: ${JSON.stringify(actual)} is not ${JSON.stringify(expected)}`);
}

export async function rejects(promise, test, label) {
    try {
        await promise;
    } catch (error) {
        check(test(error), `${label}: wrong error: ${error?.message}`);
        return;
    }
    throw new Error(`${label}: did not fail`);
}

export function throws(action, test, label) {
    try {
        action();
    } catch (error) {
        check(test(error), `${label}: wrong error: ${error?.message}`);
        return;
    }
    throw new Error(`${label}: did not fail`);
}

// The tolerance of one step of a narrow float, relative (absolute below 1).
export function stepOf(dtype) {
    const found = layoutOf(dtype);
    return found?.rounding?.kind === "float" ? 1.01 * 2 ** -found.rounding.mantissaBits : 1e-5;
}

// True if `actual` agrees with `expected` for the dtype: exactly for integers and booleans,
// within `tolerance` (relative, or absolute below 1) for floats.
export function agree(actual, expected, dtype, tolerance, label) {
    check(actual.length === expected.length, `${label}: ${actual.length} values, not ${expected.length}`);
    const exact = getDType(dtype).kind !== "float";
    for (let i = 0; i < expected.length; i++) {
        const [a, e] = [actual[i], expected[i]];
        const close = (Number.isNaN(a) && Number.isNaN(e)) || a === e
            || (!exact && Math.abs(a - e) <= tolerance * Math.max(1, Math.abs(e)));
        check(close, `${label}[${i}]: ${a} is not ${exact ? "" : "close to "}${e}`);
    }
}

// Checks resized pixels of a GPU against the host's (fromPixels()'s `size`): within float32,
// integers within one, where the two round a value near a half differently.
export function closeEnough(actual, expected, dtype, label) {
    if (dtype === "float32") {
        agree(actual, expected, "float32", 1e-5, label);
        return;
    }
    check(actual.length === expected.length && actual.every((value, k) => Math.abs(value - expected[k]) <= 1), `${label}: ${actual} is not within one of ${expected}`);
}

export function newGraph() {
    const graph = new Graph();
    return { graph, "ops": createBuilder(graph) };
}

/**
 * Runs a step with the interpreter and on a device, twice (the second run reuses the plan), and
 * checks that results and variables agree. Returns the device's results as plain arrays.
 * - tolerance: for floats; a number, or a function of the dtype
 * - exact:     results must be bit for bit the interpreter's (for rounding)
 * - backend:   the device's backend (default: gpuBackend's, "webgpu" or the backend that runs the
 *              cases it shares; the WebGL cases share these checks and name theirs)
 */
export async function compare(device, graph, step, feeds = {}, { tolerance = 1e-6, exact = false, backend = gpuBackend.name, ...options } = {}) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, dtype ? { dtype } : {})]));
    const reference = new VariableStore(graph);
    const compiled = new DeviceVariableStore(graph, device);
    const executable = new Executable(graph, step, { backend, device, ...options });
    const allowed = (dtype) => (typeof tolerance === "function" ? tolerance(dtype) : tolerance);
    const results = [];
    try {
        for (let round = 0; round < 2; round++) {
            const expected = run(graph, { "feeds": tensors, "fetches": step.fetches ?? [], "variables": reference, "assign": step.assigns ?? [] });
            const actual = await executable.run({ "feeds": tensors, "variables": compiled });
            check(actual.length === expected.length, "number of results");
            actual.forEach((tensor, index) => {
                same(tensor.shape, expected[index].shape, `shape of fetch ${index}`);
                check(tensor.dtype === expected[index].dtype, `dtype of fetch ${index}: ${tensor.dtype}`);
                const label = `fetch ${index} (${tensor.dtype}), round ${round}`;
                if (exact) {
                    same(Array.from(tensor[VALUES]), Array.from(expected[index][VALUES]), label);
                } else {
                    agree(tensor[VALUES], expected[index][VALUES], tensor.dtype, allowed(tensor.dtype), label);
                }
            });
            for (const [name, variable] of graph.variables) {
                agree(await compiled.hostData(name), reference.get(name).data, variable.dtype, allowed(variable.dtype), `variable ${name}, round ${round}`);
            }
            results.push(actual.map((tensor) => Array.from(tensor[VALUES])));
            [...actual, ...expected].forEach((tensor) => tensor.dispose());
        }
    } finally {
        executable.dispose();
        compiled.dispose();
        Object.values(tensors).forEach((tensor) => tensor.dispose());
    }
    return results[0];
}

// The kernels a step chose, by unit.
export function kernelsOf(device, graph, step, batch = 2, kernels = {}, backend = gpuBackend.name) {
    const executable = new Executable(graph, step, { backend, device, kernels });
    try {
        return executable.plan(batch);
    } finally {
        executable.dispose();
    }
}

// --- Inputs for rounding ----------------------------------------------------------------------

// Attention and its gradients on sequences of [steps, positions, heads, keyDim, valueDim], with a mask of `mask`'s shape (or none) and the causal mask or not, into a new
// graph's fetches and feeds; `random` makes the values. With `dropout` ({ rate, seed, step }),
// attentionDropout and its gradient, a stream of their own for each case.
export function attentionGraph(random, cases, dropout = null) {
    const { graph, ops } = newGraph();
    const feeds = {};
    const fetches = [];
    const numbers = (count, scale) => Array.from({ "length": count }, () => random.normal() * scale);
    for (const [[steps, positions, heads, keyDim, valueDim], mask, causal] of cases) {
        const name = String(fetches.length);
        const input = (prefix, shape, dtype = "float32") => {
            const size = 2 * shape.slice(1).reduce((a, b) => a * b, 1);
            // Every position of the second sample hidden by a mask per position; else a third.
            feeds[prefix + name] = [dtype === "bool"
                ? Array.from({ "length": size }, (_, index) => (index >= size / 2 && shape[2] === 1 ? 0 : (random.below(3) === 0 ? 0 : 1)))
                : numbers(size, prefix === "g" ? 1 : 0.6), [2, ...shape.slice(1)], dtype];
            return ops.input(prefix + name, shape, dtype);
        };
        const q = input("q", [BATCH, steps, heads, keyDim]);
        const k = input("k", [BATCH, positions, heads, keyDim]);
        const v = input("v", [BATCH, positions, heads, valueDim]);
        const g = input("g", [BATCH, steps, heads, valueDim]);
        const allowed = mask === null ? ops.constant(1, [], "bool") : input("mask", mask, "bool");
        if (dropout === null) {
            const output = ops.attention(q, k, v, allowed, causal);
            fetches.push(output, ops.attentionGrad(q, k, v, allowed, output, g, causal));
            continue;
        }
        const step = ops.input(`step${name}`, [], "uint32");
        feeds[`step${name}`] = [[dropout.step], [], "uint32"];
        const { rate, seed } = dropout;
        const output = ops.attentionDropout(q, k, v, allowed, step, causal, rate, seed, `case ${name}`);
        fetches.push(output, ops.attentionDropoutGrad(q, k, v, allowed, step, output, g, causal, rate, seed, `case ${name}`));
    }
    return { graph, fetches, feeds };
}

// Float32 numbers that test rounding to a dtype: special values, numbers around its limits, ties
// (exactly halfway between two of its values) and their neighbours, and random numbers.
export function roundingInputs(dtype) {
    const random = new Random(5, `rounding ${dtype}`);
    const values = [0, -0, NaN, Infinity, -Infinity, 1, -1, 0.5, -0.5, 1.5, 2.5, -2.5, 3.5, 0.1, -0.1, 7, 100,
        300.7, -129.5, 65504, 65519.99, 65520, 70000, 3e9, -3e9, 1e10, 3.4e38, -3.4e38, 1e-3, 1e-5, 6e-8];
    for (let i = 0; i < 300; i++) {
        values.push(random.normal() * 2 ** (random.below(48) - 24));
    }
    const { rounding } = layoutOf(dtype);
    const halfway = [];
    if (rounding?.kind === "float") {
        const { mantissaBits, smallestPower, max } = rounding;
        const largestPower = Math.floor(Math.log2(max));
        // Powers below the smallest one stand for the subnormals.
        const lowest = smallestPower - 1;
        for (let i = 0; i < 200; i++) {
            const power = lowest + random.below(largestPower - lowest + 1);
            const units = random.below(2 ** (mantissaBits + 1));
            halfway.push((units + 0.5) * 2 ** (Math.max(power, smallestPower) - mantissaBits));
        }
        values.push(max, -max, max * (1 + 2 ** -(mantissaBits + 1)), rounding.smallest, rounding.smallest / 2, rounding.smallest * 1.5);
    } else if (rounding?.kind === "table") {
        rounding.levels.slice(1).forEach((level, index) => halfway.push((level + rounding.levels[index]) / 2));
        values.push(...rounding.levels, ...rounding.thresholds);
    } else {
        for (let i = 0; i < 100; i++) {
            halfway.push(random.below(2 ** 12) - 2 ** 11 + 0.5);
        }
    }
    for (const tie of halfway) {
        const [tie32] = Float32Array.of(tie);
        values.push(tie32, -tie32, tie32 * (1 + 2 ** -23), tie32 * (1 - 2 ** -23));
    }
    // A GPU may treat float32's own subnormal numbers as zero (WGSL allows it), so they are left
    // out. This only matters for bfloat16, whose subnormals are float32 subnormals.
    return Float32Array.from(values).filter((value) => value === 0 || !(Math.abs(value) < 2 ** -126));
}

// Arguments of sin and cos where gpu/trig.js reduces them: from 8192 to float32's largest, and
// some whose results are near 0 (a cosine of -1.6e-9).
export function largeArguments(seed) {
    const random = new Random(seed, "large arguments");
    const values = [8192, -8192.5, 65504, 1e5, 3.4028234663852886e38, -3.4028234663852886e38, 7.729178919452902e28, 349160439808, 16367173 * 2 ** 72];
    while (values.length < 256) {
        values.push((random.uniform() < 0.5 ? -1 : 1) * 2 ** (13 + random.uniform() * 114) * (1 + random.uniform()));
    }
    return Array.from(Float32Array.from(values));
}

// A number rounded to 11 significant bits, the precision of half floats (not their range): what
// a device that calculates at half precision gives (WebKit's WebGL 1), for the probe's cases.
export function toHalf(value) {
    if (!Number.isFinite(value) || value === 0) {
        return value;
    }
    const step = 2 ** (Math.floor(Math.log2(Math.abs(value))) - 10);
    return Math.round(value / step) * step;
}

export const NARROW = ["float16", "bfloat16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "float6_e3m2", "float16_e6m9_ieee",
    "int8", "uint8", "int16", "uint16", "int4", "uint4", "int13", "uint30"];

// The GPU backend that the cases run on: "webgpu", or another that runs those it shares with
// "webgpu" ("vulkan": tests/vulkan/vulkan-node.js sets it before it runs them).
export const gpuBackend = { "name": "webgpu" };

/**
 * The name of a kernel of that backend, `name` without its backend ("matmul.tiled"): the shared
 * kernels have one name per backend. Called as a case runs, since the runner names the backend
 * after the cases' modules have loaded.
 */
export const gpuKernel = (name) => `${gpuBackend.name}.${name}`;

// A list of cases, and add(name, run, marks), which adds one: { name, run(devices), ...marks }, the
// marks what a runner may look at (`ownResource`: the case opens a resource of its own).
export function caseList() {
    const cases = [];
    return { cases, "add": (name, run, marks = {}) => cases.push({ name, run, ...marks }) };
}
