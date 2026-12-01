// The test cases of the "webgpu" backend, written to run in Node (tests/webgpu.test.js, with the
// "webgpu" package) and in a browser (tests/browser.test.js, with Playwright) alike: they import
// only from src/ and use nothing of Node.
//
// Results are compared with the interpreter: integers and booleans exactly, floats within float32
// precision (a GPU adds in another order, and its exp, log and division are accurate to a few
// units in the last place), narrow floats within a step of their own. Rounding to a narrow dtype
// must be exactly the host's.
//
// Each case is { name, run(devices) }. `devices` is { device, plain }: two devices of the same
// GPU, the first with every optional feature (so float16 and fp8 are stored in 16 bits where
// the GPU has "shader-f16"), the second with none (everything in 32 bits).

import gw from "../src/index.js";
import webgpu from "../src/backend/webgpu/index.js";
import { layoutOf } from "../src/backend/webgpu/dtypes/index.js";
import { blockingOf } from "../src/backend/webgpu/shaders/tiled.js";
import { registerKernel } from "../src/backend/kernels.js";
import { getResource } from "../src/backend/registry.js";
import { summarize } from "../src/core/compiler/diagnostics.js";
import { getDType } from "../src/core/dtype/index.js";
import { BATCH } from "../src/core/graph/batch.js";
import { createBuilder } from "../src/core/graph/builder.js";
import { Graph } from "../src/core/graph/graph.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { defineReferenceKernel, getReferenceKernel } from "../src/ops/reference/index.js";
import { defineOp } from "../src/ops/registry.js";

const { Codebook } = gw.dtypes;

// Two devices of the GPU, or null where there is none.
export async function openDevices() {
    if (!(await webgpu.isAvailable())) {
        return null;
    }
    const device = await webgpu.createDevice({ "resource": "test-gpu" });
    const plain = await webgpu.createDevice({ "resource": "test-gpu-32", "options": { "features": [] } });
    return {
        device,
        plain,
        close() {
            device.destroy();
            plain.destroy();
        }
    };
}

// --- Checks -----------------------------------------------------------------------------------

function check(condition, message) {
    if (!condition) {
        throw new Error(message);
    }
}

// Equal for numbers means Object.is: NaN equals NaN, and -0 is not 0.
function same(actual, expected, label) {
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

async function rejects(promise, test, label) {
    try {
        await promise;
    } catch (error) {
        check(test(error), `${label}: wrong error: ${error?.message}`);
        return;
    }
    throw new Error(`${label}: did not fail`);
}

function throws(action, test, label) {
    try {
        action();
    } catch (error) {
        check(test(error), `${label}: wrong error: ${error?.message}`);
        return;
    }
    throw new Error(`${label}: did not fail`);
}

// The tolerance of one step of a narrow float, relative (absolute below 1).
function stepOf(dtype) {
    const found = layoutOf(dtype);
    return found?.rounding?.kind === "float" ? 1.01 * 2 ** -found.rounding.mantissaBits : 1e-5;
}

// True if `actual` agrees with `expected` for the dtype: exactly for integers and booleans,
// within `tolerance` (relative, or absolute below 1) for floats.
function agree(actual, expected, dtype, tolerance, label) {
    check(actual.length === expected.length, `${label}: ${actual.length} values, not ${expected.length}`);
    const exact = getDType(dtype).kind !== "float";
    for (let i = 0; i < expected.length; i++) {
        const [a, e] = [actual[i], expected[i]];
        const close = (Number.isNaN(a) && Number.isNaN(e)) || a === e
            || (!exact && Math.abs(a - e) <= tolerance * Math.max(1, Math.abs(e)));
        check(close, `${label}[${i}]: ${a} is not ${exact ? "" : "close to "}${e}`);
    }
}

function newGraph() {
    const graph = new Graph();
    return { graph, "ops": createBuilder(graph) };
}

/**
 * Runs a step with the interpreter and on a device, twice (the second run reuses the plan), and
 * checks that results and variables agree. Returns the device's results as plain arrays.
 * - tolerance: for floats; a number, or a function of the dtype
 * - exact:     results must be bit for bit the interpreter's (for rounding)
 */
async function compare(device, graph, step, feeds = {}, { tolerance = 1e-6, exact = false, ...options } = {}) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, dtype ? { dtype } : {})]));
    const reference = new VariableStore(graph);
    const compiled = new DeviceVariableStore(graph, device);
    const executable = new Executable(graph, step, { "backend": "webgpu", device, ...options });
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
function kernelsOf(device, graph, step, batch = 2, kernels = {}) {
    const executable = new Executable(graph, step, { "backend": "webgpu", device, kernels });
    try {
        return executable.plan(batch);
    } finally {
        executable.dispose();
    }
}

// --- Inputs for rounding ----------------------------------------------------------------------

// Float32 numbers that test rounding to a dtype: special values, numbers around its limits, ties
// (exactly halfway between two of its values) and their neighbours, and random numbers.
function roundingInputs(dtype) {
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

const NARROW = ["float16", "bfloat16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "float6_e3m2", "float16_e5m10_ieee",
    "int8", "uint8", "int16", "uint16", "int4", "uint4", "int13", "uint30"];

// --- Cases ------------------------------------------------------------------------------------

export const cases = [];
const add = (name, run) => cases.push({ name, run });

add("every element-wise op agrees with the reference, for every dtype the GPU calculates in", async ({ device }) => {
    const dtypes = ["float32", "int32", "uint32", "bool"];
    // No NaN or infinities: WGSL does not promise to keep them in arithmetic.
    const samples = [0, 1, -1, 0.5, -2.75, 3, 7, 127, 128, -129, 255, 256, 65535, 70000, -70000, 0.1, 1e-3, 2 ** 20];
    const divisors = samples.map((value) => (value === 0 ? 2 : value)).reverse();
    for (const left of dtypes) {
        for (const right of dtypes) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [samples.length], left);
            const b = ops.input("b", [samples.length], right);
            // Inputs for the ops that need positive or small values, to stay away from NaN and
            // overflow.
            const positive = ops.input("positive", [samples.length]);
            const small = ops.input("small", [samples.length]);
            const condition = ops.greater(a, b);
            const fetches = [
                ops.add(a, b), ops.sub(a, b), ops.mul(a, b), ops.div(a, ops.add(ops.abs(b), 1)), condition,
                ops.maximum(a, b), ops.minimum(a, b),
                ops.neg(a), ops.abs(a), ops.relu(a), ops.sqrt(positive), ops.exp(small), ops.log(positive), ops.tanh(a),
                ops.select(condition, a, b), ops.select(condition, 1, b),
                ...dtypes.map((dtype) => ops.cast(a, dtype)),
                // Chains, which become one kernel. Float chains agree within float32 precision
                // (the GPU rounds an integer operand to float32 before it calculates, the host
                // after), integer chains exactly.
                ops.mul(ops.add(ops.mul(a, b), a), 0.1),
                ops.div(ops.sub(a, b), 3),
                ops.cast(ops.mul(ops.sub(ops.cast(a, "int32"), ops.cast(b, "int32")), 3), "uint32"),
                ops.neg(ops.abs(ops.sub(ops.cast(a, "int32"), ops.cast(b, "uint32"))))
            ];
            const feeds = {
                "a": [samples, [samples.length], left],
                "b": [divisors, [samples.length], right],
                "positive": [samples.map((value) => Math.abs(value) + 0.25), [samples.length]],
                "small": [samples.map((value) => Math.max(-20, Math.min(20, value))), [samples.length]]
            };
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5 });
            await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, "fusion": false });
        }
    }
});

add("casts convert as typed arrays do, and integer arithmetic wraps exactly", async ({ device }) => {
    const { graph, ops } = newGraph();
    const floats = ops.input("floats", [10]);
    const ints = ops.input("ints", [4], "int32");
    const fetches = [
        ops.cast(floats, "int32"), ops.cast(floats, "uint32"), ops.cast(floats, "bool"),
        ops.mul(ints, ints), ops.add(ints, 2 ** 30), ops.neg(ops.cast(ints, "uint32")), ops.abs(ints)
    ];
    const results = await compare(device, graph, { fetches }, {
        // Beyond 2^32 a typed array still wraps; NaN and infinities become 0.
        "floats": [[-2.75, 2.75, 3e9, -70000.5, 0, 0.25, 1e10, NaN, Infinity, -3e9], [10]],
        "ints": [[70000, -(2 ** 31), 2 ** 30, -5], [4], "int32"]
    }, { "exact": true });
    same(results[0], Array.from(Int32Array.of(-2, 2, 3e9, -70000, 0, 0, 1e10, 0, 0, -3e9)), "to int32");
    same(results[1], Array.from(Uint32Array.of(-2, 2, 3e9, -70000, 0, 0, 1e10, 0, 0, -3e9)), "to uint32");
    same(results[2], [1, 1, 1, 1, 0, 1, 1, 1, 1, 1], "to bool");
    same(results[3], [Math.imul(70000, 70000), 0, 0, 25], "products");
});

add("maximum and minimum are Math.max and Math.min bit for bit: NaN, signed zeros, every dtype the GPU holds", async ({ device, plain }) => {
    // NaN wins; of +0 and -0, +0 is the larger and -0 the smaller, in either order.
    const left = [NaN, 1, NaN, -0, 0, -0, Infinity, -Infinity, 3.5, -2, 65504, 1e-3, 7, -7, 0.1, 300];
    const right = [1, NaN, NaN, 0, -0, -0, -Infinity, 5, 3.5, 2, -65504, 2e-3, -8, 8, -0.1, 299];
    const feeds = { "a": [[...left, ...right], [2, 16]], "b": [[...right, ...left], [2, 16]] };
    for (const target of [device, plain]) {
        const { graph, ops } = newGraph();
        // With the batch dimension, so that the work runs on the GPU.
        const a = ops.input("a", [BATCH, 16]);
        const b = ops.input("b", [BATCH, 16]);
        const fetches = [];
        for (const dtype of ["float32", "float16", "fp8_e4m3", "bfloat16", "int32", "uint32", "int8", "uint16", "int4", "bool"]) {
            fetches.push(ops.maximum(ops.cast(a, dtype), ops.cast(b, dtype)), ops.minimum(ops.cast(a, dtype), ops.cast(b, dtype)));
        }
        // Mixed: an integer and a float, a signed and an unsigned integer, a bool and a float.
        fetches.push(ops.maximum(ops.cast(a, "int32"), b), ops.minimum(ops.cast(a, "int8"), ops.cast(b, "uint8")), ops.minimum(ops.cast(a, "bool"), b));
        await compare(target, graph, { fetches }, feeds, { "exact": true });
        await compare(target, graph, { fetches }, feeds, { "exact": true, "fusion": false });
        const placed = kernelsOf(target, graph, { fetches }).nodes.filter((node) => /maximum|minimum/.test(node.op));
        check(placed.length > 0 && placed.every((node) => node.kernel.startsWith("webgpu.")), `on the GPU: ${placed.map((node) => node.kernel).join(", ")}`);
    }
});

add("tanh: 1 or -1 for large values, x itself for tiny ones, NaN kept, the rest within float32 precision", async ({ device, plain }) => {
    // Exactly the host's: beyond 15, NaN, and below 2^-12 (where float32's tanh is x, -0 too).
    const guarded = [Infinity, -Infinity, 1e30, -1e30, 89, -89, 50, -50, 15.5, -15.5, NaN, -0, 0, 1e-9, -1e-6, 2 ** -13];
    // A polynomial below 0.625, exp() above (where from about 9.01 on float32's tanh is 1 or -1).
    const middle = [9.5, -9.5, 14.9, -12, 5, -3, 1, -0.5, 0.25, 1e-3, -2e-4, 0.1, 0.624, -0.626, 0.75, -1];
    for (const target of [device, plain]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 16]);
        const exact = await compare(target, graph, { "fetches": [ops.tanh(x)] }, { "x": [guarded, [1, 16]] }, { "exact": true });
        same(exact[0].slice(0, 10), [1, -1, 1, -1, 1, -1, 1, -1, 1, -1], "large values");
        const tolerance = (dtype) => (dtype === "float16" ? stepOf(dtype) : 1e-6);
        await compare(target, graph, { "fetches": [ops.tanh(x), ops.tanh(ops.cast(x, "float16")), ops.tanh(ops.mul(x, 3))] }, { "x": [middle, [1, 16]] }, { tolerance });
        check(kernelsOf(target, graph, { "fetches": [ops.tanh(x)] }).nodes.every((node) => node.kernel.startsWith("webgpu.")), "tanh runs on the GPU");
    }
});

add("rounding to a narrow dtype on the GPU is exactly the host's", async ({ device, plain }) => {
    const levels = [
        new Codebook({ "levels": [-1, -0.25, 0, 0.5, 2] }).name,
        new Codebook({ "levels": [1, -0, -1, 0.75] }).name
    ];
    for (const target of [device, plain]) {
        for (const dtype of [...NARROW, ...levels]) {
            const inputs = roundingInputs(dtype);
            const { graph, ops } = newGraph();
            const x = ops.input("x", [inputs.length]);
            // A cast rounds on the GPU, and its result is read back exactly.
            const fetches = [ops.cast(x, dtype)];
            await compare(target, graph, { fetches }, { "x": [inputs, [inputs.length]] }, { "exact": true });
        }
    }
});

add("arithmetic on narrow dtypes agrees with the reference within a step of the dtype", async ({ device, plain }) => {
    const random = new Random(6, "narrow");
    const codebook = new Codebook({ "levels": [-2, -1, -0.5, 0, 0.5, 1, 2, 4] }).name;
    for (const target of [device, plain]) {
        for (const dtype of [...NARROW, codebook]) {
            const { graph, ops } = newGraph();
            const a = ops.input("a", [4, 6], dtype);
            const b = ops.input("b", [4, 6], dtype);
            const w = ops.input("w", [6, 3], dtype);
            const condition = ops.greater(a, b);
            const fetches = [
                ops.add(a, b), ops.sub(a, b), ops.mul(a, b), ops.div(a, ops.add(ops.abs(b), 1)), condition,
                ops.maximum(a, b), ops.minimum(a, b), ops.tanh(a),
                ops.neg(a), ops.abs(a), ops.relu(a), ops.sqrt(ops.abs(a)), ops.select(condition, a, b),
                ops.cast(a, "float32"), ops.cast(ops.cast(a, "float32"), dtype),
                ops.matmul(a, w), ops.reduceSum(a, [1]), ops.reduceSum(a), ops.reduceMean(a, [0]), ops.transpose(a)
            ];
            const values = (count) => Array.from({ "length": count }, () => (getDType(dtype).kind === "int" ? random.below(9) - 4 : random.normal() * 2));
            await compare(target, graph, { fetches }, {
                "a": [values(24), [4, 6], dtype],
                "b": [values(24), [4, 6], dtype],
                "w": [values(18), [6, 3], dtype]
            }, { "tolerance": stepOf });
        }
    }
});

add("narrow dtypes run widened on the GPU; float64 and packed-integer sums on the host", async ({ device, plain }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 64], "fp8_e4m3");
    const counts = ops.input("counts", [BATCH, 64], "int4");
    const scaled = ops.mul(ops.add(x, x), x);
    const fetches = [
        scaled,
        ops.matmul(ops.transpose(x), x),
        ops.add(counts, counts),                                // saturates: exact in i32
        ops.reduceSum(counts, [1]),                             // a sum of many may wrap in i32
        ops.reduceSum(ops.cast(scaled, "float64"), [1])         // float64
    ];
    const plan = kernelsOf(device, graph, { fetches }, 32);
    const kernel = (op, dtype) => plan.nodes.filter((node) => node.op === op && node.dtype === dtype).map((node) => node.kernel);
    same(kernel("fused(add, mul)", "fp8_e4m3"), ["webgpu.generated"], "fp8 arithmetic");
    // The product reads the transpose as it is (matmulTransposed).
    same(kernel("matmulTransposed", "fp8_e4m3"), ["webgpu.matmulTransposed.tiled"], "fp8 matmul");
    check(plan.nodes.find((node) => node.op === "matmulTransposed").computeDType === "float32", "fp8 matmul calculates in float32");
    same(kernel("fused(add)", "int4"), ["webgpu.generated"], "int4 sum of two");
    same(kernel("reduceSum", "int4"), ["js.reduceSum.rows"], "int4 sum of many");
    same(kernel("reduceSum", "float64"), ["js.reduceSum.rows"], "float64");

    // Where the GPU has "shader-f16", fp8 takes 16 bits instead of 32.
    if (device.target.f16) {
        const narrow = kernelsOf(device, graph, { "fetches": [scaled] }, 32).peakMemory;
        const wide = kernelsOf(plain, graph, { "fetches": [scaled] }, 32).peakMemory;
        check(narrow * 2 === wide, `peak memory with f16 ${narrow}, without ${wide}`);
    }

    const random = new Random(7, "where");
    for (const target of [device, plain]) {
        await compare(target, graph, { fetches }, {
            "x": [Array.from({ "length": 3 * 64 }, () => random.normal()), [3, 64], "fp8_e4m3"],
            "counts": [Array.from({ "length": 3 * 64 }, () => random.below(16) - 8), [3, 64], "int4"]
        }, { "tolerance": stepOf });
    }
});

add("broadcasting: scalars, rows, columns and the batch dimension", async ({ device }) => {
    const { graph, ops } = newGraph();
    const matrix = ops.input("matrix", [BATCH, 3]);
    const row = ops.input("row", [3]);
    const column = ops.input("column", [BATCH, 1]);
    const scalar = ops.input("scalar", []);
    const cube = ops.input("cube", [2, BATCH, 3]);
    const fetches = [ops.relu(ops.sub(ops.mul(ops.add(matrix, row), column), scalar)), ops.mul(cube, column), ops.add(cube, row)];
    for (const batch of [1, 2, 5]) {
        await compare(device, graph, { fetches }, {
            "matrix": [Array.from({ "length": batch * 3 }, (_, index) => index - 2), [batch, 3]],
            "row": [[10, 20, 30], [3]],
            "column": [Array.from({ "length": batch }, (_, index) => index + 1), [batch, 1]],
            "scalar": [[5], []],
            "cube": [Array.from({ "length": 2 * batch * 3 }, (_, index) => index * 0.5), [2, batch, 3]]
        });
    }
});

add("matmul: shapes that are not multiples of the tile, the batch dimension, and integers", async ({ device }) => {
    const random = new Random(3, "matmul");
    for (const [rows, inner, columns] of [[1, 1, 1], [3, 5, 2], [17, 33, 5], [64, 128, 64], [2, 300, 40], [40, 7, 1]]) {
        const { graph, ops } = newGraph();
        const a = ops.input("a", [rows, inner]);
        const b = ops.input("b", [inner, columns]);
        await compare(device, graph, { "fetches": [ops.matmul(a, b)] }, {
            "a": [Array.from({ "length": rows * inner }, () => random.normal()), [rows, inner]],
            "b": [Array.from({ "length": inner * columns }, () => random.normal()), [inner, columns]]
        }, { "tolerance": 1e-4 });
    }

    // Products and sums of 32-bit integers wrap, in any order, so the result is exact.
    const { graph, ops } = newGraph();
    const a = ops.input("a", [BATCH, 20], "int32");
    const b = ops.input("b", [20, 3], "int32");
    const weights = ops.input("weights", [BATCH, 2]);
    const product = ops.matmul(a, b);
    // The gradient form: the batch is the inner dimension.
    const gradient = ops.matmul(ops.transpose(weights), ops.cast(product, "float32"));
    await compare(device, graph, { "fetches": [product, gradient] }, {
        "a": [Array.from({ "length": 5 * 20 }, () => random.below(2 ** 30) - 2 ** 29), [5, 20], "int32"],
        "b": [Array.from({ "length": 20 * 3 }, () => random.below(2 ** 20)), [20, 3], "int32"],
        "weights": [Array.from({ "length": 5 * 2 }, () => random.normal() * 1e-9), [5, 2]]
    }, { "tolerance": 1e-4 });
});

add("matmul: a matrix applied to the last axis, batches of products, and a Dense layer on a sequence", async ({ device }) => {
    const random = new Random(31, "batched matmul");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    // More products than a grid dimension allows (65535) makes the grid loop over them.
    for (const [aShape, bShape] of [[[2, 17, 33], [33, 5]], [[3, 2, 17, 9], [3, 2, 9, 20]], [[70000, 1, 2], [70000, 2, 1]]]) {
        const { graph, ops } = newGraph();
        await compare(device, graph, { "fetches": [ops.matmul(ops.input("a", aShape), ops.input("b", bShape))] }, {
            "a": [numbers(count(aShape)), aShape],
            "b": [numbers(count(bShape)), bShape]
        }, { "tolerance": 1e-4 });
    }
    // With the batch dimension, and int32 products, which wrap exactly in every product.
    {
        const { graph, ops } = newGraph();
        const steps = ops.input("steps", [BATCH, 5, 7]);
        const queries = ops.input("queries", [BATCH, 4, 5, 7]);
        const keys = ops.input("keys", [BATCH, 4, 7, 6]);
        const ints = ops.input("ints", [BATCH, 3, 20], "int32");
        const fetches = [
            ops.matmul(steps, ops.input("matrix", [7, 3])),
            ops.matmul(queries, keys),
            ops.matmul(ints, ops.input("own", [BATCH, 20, 2], "int32"))
        ];
        await compare(device, graph, { fetches }, {
            "steps": [numbers(70), [2, 5, 7]],
            "matrix": [numbers(21), [7, 3]],
            "queries": [numbers(280), [2, 4, 5, 7]],
            "keys": [numbers(336), [2, 4, 7, 6]],
            "ints": [Array.from({ "length": 120 }, () => random.below(2 ** 30) - 2 ** 29), [2, 3, 20], "int32"],
            "own": [Array.from({ "length": 80 }, () => random.below(2 ** 20)), [2, 20, 2], "int32"]
        }, { "tolerance": 1e-4 });
    }
    // A Dense layer on a sequence: one kernel that adds the bias and applies relu.
    const { graph, ops } = newGraph();
    const x = ops.mul(ops.input("x", [BATCH, 3, 20]), 1.5);
    const fetches = [ops.relu(ops.add(ops.matmul(x, ops.input("kernel", [20, 5])), ops.input("bias", [5])))];
    await compare(device, graph, { fetches }, { "x": [numbers(120), [2, 3, 20]], "kernel": [numbers(100), [20, 5]], "bias": [numbers(5), [5]] }, { "tolerance": 1e-5 });
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    check(kernels.includes("webgpu.dense.tiled"), `a Dense layer on a sequence is one kernel: ${kernels.join(", ")}`);
});

add("products with long sums split into chunks: matmul, dense and quantizedMatmul, as the interpreter", async ({ device }) => {
    const random = new Random(35, "split");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const integers = (count, bits) => Array.from({ "length": count }, () => random.below(2 ** bits) - 2 ** (bits - 1));
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    const split = { "matmul": "webgpu.matmul.split", "dense": "webgpu.dense.split", "quantizedMatmul": "webgpu.quantizedMatmul.split" };
    // Chunks of 80 terms and a shorter last one, with partial tiles on both sides; a batch of
    // products; one chunk, which stores its results itself; an empty sum.
    for (const [aShape, bShape] of [[[17, 300], [300, 5]], [[70, 1000], [1000, 40]], [[3, 33, 200], [3, 200, 40]], [[3, 5], [5, 2]], [[4, 0], [0, 3]]]) {
        const { graph, ops } = newGraph();
        await compare(device, graph, { "fetches": [ops.matmul(ops.input("a", aShape), ops.input("b", bShape))] }, {
            "a": [numbers(count(aShape)), aShape],
            "b": [numbers(count(bShape)), bShape]
        }, { "tolerance": 1e-4, "kernels": split });
    }
    // int32 products, which wrap exactly in any order, and float16, summed in float32 and rounded once.
    {
        const { graph, ops } = newGraph();
        const x = ops.mul(ops.input("x", [BATCH, 300]), 1.5);
        const fetches = [
            ops.matmul(ops.input("ints", [BATCH, 300], "int32"), ops.input("intKernel", [300, 3], "int32")),
            ops.matmul(ops.cast(x, "float16"), ops.cast(ops.input("half", [300, 6]), "float16"))
        ];
        await compare(device, graph, { fetches }, {
            "x": [numbers(5 * 300), [5, 300]],
            "ints": [integers(5 * 300, 32), [5, 300], "int32"],
            "intKernel": [integers(300 * 3, 32), [300, 3], "int32"],
            "half": [numbers(300 * 6), [300, 6]]
        }, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4), "kernels": split });
    }
    // A Dense layer (matmul is not forced, which would keep it out of the rewrite to dense), and
    // products of codes.
    {
        const { graph, ops } = newGraph();
        const x = ops.mul(ops.input("x", [BATCH, 300]), 1.5);
        const fetches = [
            ops.relu(ops.add(ops.matmul(x, ops.input("kernel", [300, 40])), ops.input("bias", [40]))),
            ops.quantizedMatmul(ops.input("codes", [BATCH, 300], "int8"), ops.input("rows", [BATCH, 1]), ops.input("kernelCodes", [300, 19], "int4"), ops.input("columns", [19]))
        ];
        const kernels = { "dense": split.dense, "quantizedMatmul": split.quantizedMatmul };
        await compare(device, graph, { fetches }, {
            "x": [numbers(5 * 300), [5, 300]],
            "kernel": [numbers(300 * 40), [300, 40]],
            "bias": [numbers(40), [40]],
            "codes": [integers(5 * 300, 8), [5, 300], "int8"],
            "rows": [numbers(5), [5, 1]],
            "kernelCodes": [integers(300 * 19, 4), [300, 19], "int4"],
            "columns": [numbers(19), [19]]
        }, { "tolerance": 1e-4, kernels });
        const chosen = kernelsOf(device, graph, { fetches }, 5, kernels).nodes.map((node) => node.kernel);
        check(Object.values(kernels).every((name) => chosen.includes(name)), `the split kernels: ${chosen.join(", ")}`);
    }

    // Kernel selection splits a long sum of few tiles, and keeps a short one in one pass.
    for (const [inner, expected] of [[1024, "webgpu.matmul.split"], [128, "webgpu.matmul.tiled"]]) {
        const { graph: product, ops: build } = newGraph();
        const result = build.matmul(build.input("a", [64, inner]), build.input("b", [inner, 64]));
        const kernels = kernelsOf(device, product, { "fetches": [result] }).nodes.map((node) => node.kernel);
        check(kernels.includes(expected), `a sum of ${inner}: ${kernels.join(", ")}`);
    }

    // The partial sums of a split product take 8 MB at most, however wide the layer: here the
    // kernel gradient of 128 channels to 128, on images of 16 x 16 at batch 128 (once 36 MB).
    {
        const { graph: wide, ops: build } = newGraph();
        const images = [BATCH, 16, 16, 128];
        const fetches = [build.conv2dKernelGradient(build.mul(build.input("x", images), 1), build.mul(build.input("g", images), 1), [3, 3], [1, 1], "same")];
        const { peakMemory } = kernelsOf(device, wide, { fetches }, 128);
        const values = 4 * (2 * 128 * 16 * 16 * 128 + 3 * 3 * 128 * 128);
        check(peakMemory - values <= 2 ** 23, `${(peakMemory - values) / 2 ** 20} MB of partial sums`);
    }
});

add("a matmul of transposes reads them as they are on the GPU, with either kernel, as the interpreter", async ({ device }) => {
    const random = new Random(36, "transposed");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const { graph, ops } = newGraph();
    // Computed on the GPU, as in a model.
    const x = ops.mul(ops.input("x", [BATCH, 300]), 1);
    const g = ops.mul(ops.input("g", [BATCH, 33]), 1);
    const w = ops.mul(ops.input("w", [40, 300]), 1);
    const sequence = ops.mul(ops.input("sequence", [BATCH, 5, 300]), 1);
    const q = ops.mul(ops.input("q", [BATCH, 9, 2, 16]), 1);
    const k = ops.mul(ops.input("k", [BATCH, 11, 2, 16]), 1);
    const ints = ops.add(ops.input("ints", [BATCH, 300], "int32"), 0);
    const fetches = [
        ops.matmul(ops.transpose(x), g),                                            // a weight's gradient
        ops.matmul(x, ops.transpose(w)),                                            // an input's gradient
        ops.matmul(sequence, ops.transpose(w)),                                     // the same on a sequence
        ops.matmul(ops.transpose(q, [0, 2, 1, 3]), ops.transpose(k, [0, 2, 3, 1])),  // attention's scores
        ops.matmul(ops.transpose(ints), ints),                                      // int32 products wrap
        ops.matmul(ops.transpose(ops.cast(x, "float16")), ops.cast(g, "float16"))
    ];
    const feeds = {
        "x": [numbers(900), [3, 300]],
        "g": [numbers(99), [3, 33]],
        "w": [numbers(12000), [40, 300]],
        "sequence": [numbers(4500), [3, 5, 300]],
        "q": [numbers(864), [3, 9, 2, 16]],
        "k": [numbers(1056), [3, 11, 2, 16]],
        "ints": [Array.from({ "length": 900 }, () => random.below(2 ** 32) - 2 ** 31), [3, 300], "int32"]
    };
    // The kernel that kernel selection prefers, and each one forced; the split one in several
    // chunks where the sum has 300 terms.
    for (const kernels of [{}, { "matmulTransposed": "webgpu.matmulTransposed.tiled" }, { "matmulTransposed": "webgpu.matmulTransposed.split" }]) {
        await compare(device, graph, { fetches }, feeds, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4), kernels });
        const nodes = kernelsOf(device, graph, { fetches }, 3, kernels).nodes;
        check(!nodes.some((node) => node.op === "transpose"), `no transposes: ${nodes.map((node) => node.op).join(", ")}`);
        check(nodes.filter((node) => node.op === "matmulTransposed" && node.kernel.startsWith("webgpu.")).length === fetches.length, `the products: ${nodes.map((node) => node.kernel).join(", ")}`);
    }
});

add("reduceMaxGrad on the GPU: ties share, NaN and signed zeros count, small and large groups", async ({ device }) => {
    const random = new Random(37, "max gradient");
    const { graph, ops } = newGraph();
    const x = ops.mul(ops.input("x", [BATCH, 8, 6]), 1);
    const long = ops.mul(ops.input("long", [BATCH, 1000]), 1);
    const cases = [[ops.reshape(x, [BATCH, 4, 2, 3, 2]), [2, 4], false], [x, [2], true], [x, [1, 2], false], [long, [1], false]];
    const feeds = {};
    const fetches = cases.map(([value, axes, keepDims], index) => {
        const y = ops.reduceMax(value, axes, keepDims);
        const shape = y.shape.map((size) => (size === BATCH ? 2 : size));
        feeds[`g${index}`] = [Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => random.normal()), shape];
        return ops.reduceMaxGrad(value, y, ops.input(`g${index}`, y.shape), axes, keepDims);
    });
    // Values from a few, so that many tie, with NaN and both zeros among them.
    const few = [0, -0, 1, 2, 2, NaN, -1, 3];
    feeds.x = [Array.from({ "length": 96 }, () => few[random.below(few.length)]), [2, 8, 6]];
    feeds.long = [Array.from({ "length": 2000 }, () => (random.below(50) === 0 ? 9 : random.normal())), [2, 1000]];
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-6 });
    const kernels = kernelsOf(device, graph, { fetches }).nodes.filter((node) => node.op === "reduceMaxGrad").map((node) => node.kernel);
    same(kernels, new Array(4).fill("webgpu.reduceMaxGrad.groups"), "the kernels");
});

// Attention and its gradients on sequences of [steps, positions, heads, keyDim, valueDim], with a mask of `mask`'s shape (or none) and the causal mask or not, into a new
// graph's fetches and feeds; `random` makes the values.
function attentionGraph(random, cases) {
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
        const output = ops.attention(q, k, v, allowed, causal);
        fetches.push(output, ops.attentionGrad(q, k, v, allowed, output, g, causal));
    }
    return { graph, fetches, feeds };
}

const ATTENTION_KERNELS = { "attention": "webgpu.attention.rows", "attentionGrad": "webgpu.attentionGrad.rows" };

add("attention and its gradient on the GPU: masks, the causal mask, steps that see nothing, long sequences and wide heads", async ({ device }) => {
    const random = new Random(43, "attention");
    // More steps and positions than a workgroup's rows; sizes that are not multiples of 4; a mask
    // per position that hides everything from the second sample; a mask per step and position
    // with the causal mask, which leaves some steps nothing; a mask per head; fewer and more
    // positions than steps under the causal mask.
    const { graph, fetches, feeds } = attentionGraph(random, [
        [[70, 70, 2, 16, 16], null, true],
        [[5, 7, 3, 6, 5], [BATCH, 1, 1, 7], false],
        [[9, 9, 2, 3, 2], [BATCH, 1, 9, 9], true],
        [[4, 6, 3, 4, 4], [BATCH, 3, 4, 6], false],
        [[4, 70, 1, 8, 8], null, true],
        [[70, 5, 1, 8, 8], [BATCH, 1, 1, 5], true]
    ]);
    await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-4 });
    const kernels = new Set(kernelsOf(device, graph, { fetches }).nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel));
    same([...kernels].sort(), Object.values(ATTENTION_KERNELS).sort(), "the kernels");
    // Heads of 64, whose tiles hold fewer rows than a workgroup has, and a mask per position;
    // attention fuses them only on long sequences (fusesWell()), so their kernels are forced.
    const wide = attentionGraph(random, [[[80, 75, 1, 64, 60], [BATCH, 1, 1, 75], true]]);
    await compare(device, wide.graph, { "fetches": wide.fetches }, wide.feeds, { "tolerance": 1e-4, "kernels": ATTENTION_KERNELS });
});

add("reductions: any axes, kept dimensions, short and long sums", async ({ device }) => {
    const random = new Random(4, "reduce");
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4, 5, 6]);
    const long = ops.input("long", [3, 1000]);
    const ints = ops.input("ints", [1000], "int32");
    const flags = ops.input("flags", [7], "bool");
    const empty = ops.input("empty", [3, 0]);
    const fetches = [
        ops.reduceSum(x), ops.reduceSum(x, [0]), ops.reduceSum(x, [1]), ops.reduceSum(x, [2]), ops.reduceSum(x, [0, 2]),
        ops.reduceSum(x, [1], true), ops.reduceMean(x, [-1]), ops.reduceMean(x),
        ops.reduceSum(long, [1]), ops.reduceSum(long), ops.reduceMean(long, [1]), ops.reduceSum(long, [0]),
        ops.reduceSum(ints), ops.reduceMean(ints), ops.reduceSum(flags),
        // A mean of nothing is NaN.
        ops.reduceMean(empty, [1]), ops.reduceSum(empty, [1])
    ];
    await compare(device, graph, { fetches }, {
        "x": [Array.from({ "length": 120 }, () => random.normal()), [4, 5, 6]],
        "long": [Array.from({ "length": 3000 }, () => random.normal()), [3, 1000]],
        "ints": [Array.from({ "length": 1000 }, () => random.below(2 ** 31)), [1000], "int32"],
        "flags": [[1, 0, 1, 1, 0, 0, 1], [7], "bool"],
        "empty": [[], [3, 0]]
    }, { "tolerance": 1e-4 });
});

add("largest values: NaN, signed zeros, integers, narrow dtypes, long rows and empty axes, bit for bit", async ({ device, plain }) => {
    const random = new Random(9, "reduceMax");
    const xValues = Array.from({ "length": 120 }, () => random.normal());
    // NaN wins in every row it is in; of two zeros, +0 is the larger.
    xValues[7] = NaN;
    xValues.splice(30, 6, -0, -0, -0, -0, -0, -0);
    xValues.splice(36, 6, -0, 0, -0, -1, -2, -3);
    const longValues = Array.from({ "length": 3000 }, () => random.normal());
    longValues[1500] = NaN;
    for (let i = 2000; i < 3000; i++) {
        longValues[i] = -1 - random.uniform();
    }
    longValues[2400] = -0;
    longValues[2700] = 0;
    // On a device that stores in 16 bits and on one that stores everything in 32.
    for (const target of [device, plain]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [4, 5, 6]);
        const long = ops.input("long", [3, 1000]);
        const ints = ops.input("ints", [1000], "int32");
        const bytes = ops.input("bytes", [2, 50], "uint8");
        const small = ops.input("small", [2, 50], "int8");
        const flags = ops.input("flags", [2, 4], "bool");
        const empty = ops.input("empty", [3, 0]);
        const emptyInts = ops.input("emptyInts", [3, 0], "int8");
        const fetches = [
            ops.reduceMax(x), ops.reduceMax(x, [0]), ops.reduceMax(x, [1]), ops.reduceMax(x, [2]), ops.reduceMax(x, [0, 2], true),
            ops.reduceMax(long, [1]), ops.reduceMax(long), ops.reduceMax(long, [0]),
            ops.reduceMax(ints), ops.reduceMax(bytes, [1]), ops.reduceMax(small, [1]), ops.reduceMax(flags, [1]),
            ops.reduceMax(ops.cast(x, "float16"), [2]), ops.reduceMax(ops.cast(x, "fp8_e4m3"), [1]), ops.reduceMax(ops.cast(small, "int4"), [1]),
            // The largest of nothing: -Infinity, and the smallest int8.
            ops.reduceMax(empty, [1]), ops.reduceMax(emptyInts, [1])
        ];
        await compare(target, graph, { fetches }, {
            "x": [xValues, [4, 5, 6]],
            "long": [longValues, [3, 1000]],
            "ints": [Array.from({ "length": 1000 }, () => random.below(2 ** 32) - 2 ** 31), [1000], "int32"],
            "bytes": [Array.from({ "length": 100 }, () => random.below(256)), [2, 50], "uint8"],
            "small": [Array.from({ "length": 100 }, () => random.below(256) - 128), [2, 50], "int8"],
            "flags": [[0, 0, 1, 0, 0, 0, 0, 0], [2, 4], "bool"],
            "empty": [[], [3, 0]],
            "emptyInts": [[], [3, 0], "int8"]
        }, { "exact": true });
    }
});

add("convolutions: conv2d, its transpose and its kernel gradient, over strides, padding and dtypes", async ({ device, plain }) => {
    const random = new Random(12, "conv");
    const geometries = [
        // height, width, kernel height and width, channels in and out, strides, padding
        [7, 7, 3, 3, 2, 4, [1, 1], "valid"], [7, 7, 3, 3, 2, 4, [1, 1], "same"], [8, 9, 3, 2, 3, 2, [2, 2], "same"],
        [9, 8, 5, 5, 1, 3, [2, 3], "valid"], [6, 6, 2, 2, 4, 4, [2, 2], "valid"], [5, 6, 4, 4, 2, 1, [1, 2], "same"],
        // The kernel gradient's sum over 3 x 24 x 20 positions: two chunks of the tiled kernel.
        [24, 20, 3, 3, 3, 5, [1, 1], "same"],
        // Sums of 288 and of 360 terms: chunks of the split kernels, forward and transposed.
        [6, 6, 3, 3, 32, 8, [1, 1], "same"], [5, 5, 3, 3, 8, 40, [2, 2], "same"]
    ];
    // Every kernel, forced, and those that kernel selection prefers (with 32-bit storage).
    const tiled = { "conv2d": "webgpu.conv2d.tiled", "conv2dTranspose": "webgpu.conv2dTranspose.tiled", "conv2dKernelGradient": "webgpu.conv2dKernelGradient.tiled" };
    const direct = { "conv2d": "webgpu.conv2d.direct", "conv2dTranspose": "webgpu.conv2dTranspose.direct", "conv2dKernelGradient": "webgpu.conv2dKernelGradient.direct" };
    const split = { "conv2d": "webgpu.conv2d.split", "conv2dTranspose": "webgpu.conv2dTranspose.split" };
    for (const [target, kernels] of [[device, tiled], [device, direct], [device, split], [plain, {}]]) {
        for (const [height, width, kernelHeight, kernelWidth, inChannels, outChannels, strides, padding] of geometries) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [BATCH, height, width, inChannels]);
            const kernel = ops.input("kernel", [kernelHeight, kernelWidth, inChannels, outChannels]);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape);
            const ints = ops.input("ints", [BATCH, height, width, inChannels], "int32");
            const intKernel = ops.input("intKernel", [kernelHeight, kernelWidth, inChannels, outChannels], "int32");
            const fetches = [
                result,
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], strides, padding),
                // Narrow and integer dtypes: float16 is widened to f32, int32 wraps as on the host.
                ops.conv2d(ops.cast(x, "float16"), ops.cast(kernel, "float16"), strides, padding),
                ops.conv2d(ints, intKernel, strides, padding)
            ];
            const batch = 3;
            const resultSize = batch * result.shape.slice(1).reduce((a, b) => a * b, 1);
            await compare(target, graph, { fetches }, {
                "x": [Array.from({ "length": batch * height * width * inChannels }, () => random.normal()), [batch, height, width, inChannels]],
                "kernel": [Array.from({ "length": kernelHeight * kernelWidth * inChannels * outChannels }, () => random.normal()), [kernelHeight, kernelWidth, inChannels, outChannels]],
                "gradient": [Array.from({ "length": resultSize }, () => random.normal()), [batch, ...result.shape.slice(1)]],
                "ints": [Array.from({ "length": batch * height * width * inChannels }, () => random.below(2 ** 32) - 2 ** 31), [batch, height, width, inChannels], "int32"],
                "intKernel": [Array.from({ "length": kernelHeight * kernelWidth * inChannels * outChannels }, () => random.below(2001) - 1000), [kernelHeight, kernelWidth, inChannels, outChannels], "int32"]
            }, { "tolerance": (dtype) => (dtype === "float16" ? 1e-2 : 1e-4), kernels });
        }
    }
});

add("tiled products with blocks of several results per invocation: matmul, dense, quantizedMatmul, the convolutions", async ({ device }) => {
    // These products are too small for blocks on a real device, which keeps a small product in
    // single results, so that it makes enough workgroups. A device that asks for one workgroup
    // gives each product the largest blocks its sizes allow: 4 from 64 on, 2 from 32 on.
    same(blockingOf(100, 70, 1, device.target.parallelWorkgroups), { "rows": 1, "columns": 1 }, "blocks of 100 x 70 on the device");
    same(blockingOf(100, 70, 1, 1), { "rows": 4, "columns": 4 }, "blocks of 100 x 70");
    same(blockingOf(33, 40, 1, 1), { "rows": 2, "columns": 2 }, "blocks of 33 x 40");
    const blocky = await webgpu.createDevice({ "resource": "test-gpu-blocks" });
    blocky.target = Object.freeze({ ...blocky.target, "parallelWorkgroups": 1 });
    const random = new Random(34, "blocks");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const integers = (count, bits) => Array.from({ "length": count }, () => random.below(2 ** bits) - 2 ** (bits - 1));
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    try {
        // Partial tiles along both dimensions and the sum, and a batch of products.
        for (const [aShape, bShape] of [[[100, 50], [50, 70]], [[33, 17], [17, 40]], [[2, 300], [300, 40]], [[130, 20], [20, 3]], [[3, 70, 9], [3, 9, 40]]]) {
            const { graph, ops } = newGraph();
            await compare(blocky, graph, { "fetches": [ops.matmul(ops.input("a", aShape), ops.input("b", bShape))] }, {
                "a": [numbers(count(aShape)), aShape],
                "b": [numbers(count(bShape)), bShape]
            }, { "tolerance": 1e-4 });
        }
        // A Dense layer (the bias and relu applied as each result is stored), int32 products,
        // which wrap exactly, and products of codes, rescaled by row and column.
        {
            const { graph, ops } = newGraph();
            const x = ops.mul(ops.input("x", [BATCH, 20]), 1.5);
            const fetches = [
                ops.relu(ops.add(ops.matmul(x, ops.input("kernel", [20, 70])), ops.input("bias", [70]))),
                ops.matmul(ops.input("ints", [BATCH, 20], "int32"), ops.input("intKernel", [20, 33], "int32")),
                ops.quantizedMatmul(ops.input("codes", [BATCH, 20], "int8"), ops.input("rows", [BATCH, 1]), ops.input("kernelCodes", [20, 40], "int4"), ops.input("columns", [40]))
            ];
            await compare(blocky, graph, { fetches }, {
                "x": [numbers(70 * 20), [70, 20]],
                "kernel": [numbers(20 * 70), [20, 70]],
                "bias": [numbers(70), [70]],
                "ints": [integers(70 * 20, 32), [70, 20], "int32"],
                "intKernel": [integers(20 * 33, 32), [20, 33], "int32"],
                "codes": [integers(70 * 20, 8), [70, 20], "int8"],
                "rows": [numbers(70), [70, 1]],
                "kernelCodes": [integers(20 * 40, 4), [20, 40], "int4"],
                "columns": [numbers(40), [40]]
            }, { "tolerance": 1e-5 });
            const kernels = kernelsOf(blocky, graph, { fetches }, 70).nodes.map((node) => node.kernel);
            for (const name of ["webgpu.dense.tiled", "webgpu.matmul.tiled", "webgpu.quantizedMatmul.tiled"]) {
                check(kernels.includes(name), `${name}: ${kernels.join(", ")}`);
            }
        }
        // The convolutions, each with blocks of rows and of columns somewhere: the image read
        // along k (conv2d, its transpose) and along m (the kernel gradient), the kernel along n
        // (conv2d) and along k (the transpose). conv2d is tiled by preference: forced, it would stay
        // out of the rewrite to conv2dBias.
        const tiled = { "conv2dBias": "webgpu.conv2dBias.tiled", "conv2dTranspose": "webgpu.conv2dTranspose.tiled", "conv2dKernelGradient": "webgpu.conv2dKernelGradient.tiled" };
        for (const [height, width, size, inChannels, outChannels, strides, padding] of [[7, 7, 3, 4, 40, [1, 1], "same"], [6, 6, 3, 33, 5, [2, 2], "same"], [5, 5, 3, 8, 64, [1, 1], "valid"]]) {
            const { graph, ops } = newGraph();
            const x = ops.mul(ops.input("x", [BATCH, height, width, inChannels]), 1);
            const kernel = ops.input("kernel", [size, size, inChannels, outChannels]);
            const result = ops.conv2d(x, kernel, strides, padding);
            const gradient = ops.input("gradient", result.shape);
            const fetches = [
                result,
                ops.relu(ops.add(ops.conv2d(ops.mul(x, 0.5), kernel, strides, padding), ops.input("bias", [outChannels]))),
                ops.conv2dTranspose(gradient, kernel, [height, width], strides, padding),
                ops.conv2dKernelGradient(x, gradient, [size, size], strides, padding)
            ];
            await compare(blocky, graph, { fetches }, {
                "x": [numbers(3 * height * width * inChannels), [3, height, width, inChannels]],
                "kernel": [numbers(size * size * inChannels * outChannels), [size, size, inChannels, outChannels]],
                "bias": [numbers(outChannels), [outChannels]],
                "gradient": [numbers(3 * count(result.shape.slice(1))), [3, ...result.shape.slice(1)]]
            }, { "tolerance": 1e-4, "kernels": tiled });
            const kernels = kernelsOf(blocky, graph, { fetches }, 3, tiled).nodes.map((node) => node.kernel);
            check(["webgpu.conv2d.tiled", ...Object.values(tiled)].every((name) => kernels.includes(name)), `the tiled convolutions: ${kernels.join(", ")}`);
        }
    } finally {
        blocky.destroy();
    }
});

add("a convolutional network with pooling trains on the GPU as on the CPU", async () => {
    const random = new Random(13, "images");
    // Is the bright square in the top half or the bottom half of an 8 x 8 image?
    const samples = Array.from({ "length": 64 }, () => {
        const row = random.below(7);
        const column = random.below(7);
        const pixels = Array.from({ "length": 64 }, () => random.uniform() * 0.2);
        for (const [dy, dx] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
            pixels[(row + dy) * 8 + column + dx] = 1;
        }
        return { pixels, "label": row < 3 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const input = new gw.layers.Input({ "shape": [8, 8, 1] });
        const first = new gw.layers.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const pooled = new gw.layers.MaxPooling2D().connect(first);
        const second = new gw.layers.Conv2D({ "filters": 6, "kernelSize": 3, "strides": 1, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(pooled);
        const averaged = new gw.layers.GlobalAveragePooling2D().connect(second);
        const scores = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(averaged);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [scores],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "metrics": [new gw.metrics.CategoricalAccuracy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async ({ pixels, label }) => ({ "x": new Tensor(pixels, [8, 8, 1]), "y": new Tensor(label, [2]) }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 4 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
    });
    // The second layer's image has 4 channels: its gradient is computed directly.
    const kernels = new Set(trained.model.plan().nodes.map((node) => node.kernel));
    for (const name of ["webgpu.conv2dBias.tiled", "webgpu.conv2dTranspose.direct", "webgpu.conv2dKernelGradient.tiled", "webgpu.reduceMax.generated"]) {
        check(kernels.has(name), `${name} runs on the GPU`);
    }
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("softmax cross-entropy, binary cross-entropy and their metrics train on the GPU as on the CPU", async () => {
    const random = new Random(2, "classes");
    // The class is the largest of the first 4 inputs; the flag is whether the fifth is above 0.5.
    const samples = Array.from({ "length": 100 }, () => {
        const x = Array.from({ "length": 8 }, () => random.uniform());
        const best = x.slice(0, 4).indexOf(Math.max(...x.slice(0, 4)));
        return { x, "classes": [0, 1, 2, 3].map((index) => (index === best ? 1 : 0)), "flag": [x[4] > 0.5 ? 1 : 0] };
    });
    const train = async (resource) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(input);
        const scores = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 4 }) }).connect(hidden);
        const flag = new gw.layers.Dense({ "units": 1, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [scores, flag],
            "losses": [new gw.losses.SoftmaxCrossEntropy(), new gw.losses.BinaryCrossEntropy()],
            "metrics": [new gw.metrics.CategoricalAccuracy({ "output": 0 }), new gw.metrics.MeanAbsoluteError({ "output": 0 }), new gw.metrics.BinaryAccuracy({ "output": 1 })],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({
            "x": new Tensor(sample.x, [8]),
            "y": [new Tensor(sample.classes, [4]), new Tensor(sample.flag, [1])]
        }), { "batch": 20 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        const evaluation = await model.evaluate(dataset);
        return { model, history, evaluation };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const reference = await train(cpu);
    const trained = await train(gpu);
    // The losses agree within float32 precision. An accuracy may differ by a sample whose two
    // best scores are nearly equal; there are 100 samples.
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `losses of epoch ${index}`);
        agree(epoch.metrics.train.slice(1, 2), reference.history[index].metrics.train.slice(1, 2), "float64", 1e-4, `mean absolute error of epoch ${index}`);
        [0, 2].forEach((metric) => check(Math.abs(epoch.metrics.train[metric] - reference.history[index].metrics.train[metric]) <= 0.02, `accuracy ${metric} of epoch ${index}`));
    });
    agree(trained.evaluation.losses, reference.evaluation.losses, "float64", 1e-4, "evaluated losses");
    check(trained.model.plan().nodes.some((node) => node.kernel === "webgpu.reduceMax.generated"), "softmax's largest value is taken on the GPU");
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("gathering and joining: gather, scatterAdd, concat and slice, over dtypes and bad indices", async ({ device, plain }) => {
    const random = new Random(10, "gathering");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 4);
    for (const target of [device, plain]) {
        for (const dtype of ["float32", "int32", "uint8", "int8", "float16", "fp8_e4m3", "bool", "int4"]) {
            const { graph, ops } = newGraph();
            const table = ops.input("table", [6, 3], dtype);
            // Indices that name no row: negative, and not below the number of rows.
            const indices = ops.input("indices", [BATCH, 4], "int32");
            const small = ops.input("small", [BATCH, 4], "uint16");
            const values = ops.input("values", [BATCH, 4, 3], dtype);
            const x = ops.input("x", [BATCH, 5], dtype);
            const fetches = [
                ops.gather(table, indices),
                ops.gather(table, small),
                ops.scatterAdd(indices, values, 6),
                ops.scatterAdd(small, values, 6),
                ops.concat([x, ops.slice(x, 1, 1, 3), x], -1),
                ops.slice(x, 1, 2, 3)
            ];
            await compare(target, graph, { fetches }, {
                "table": [numbers(18), [6, 3], dtype],
                "indices": [[5, -1, 0, 6, 2, 2, 7, -3], [2, 4], "int32"],
                "small": [[0, 1, 5, 9, 3, 3, 3, 4], [2, 4], "uint16"],
                "values": [numbers(24), [2, 4, 3], dtype],
                "x": [numbers(10), [2, 5], dtype]
            }, { "tolerance": stepOf });
        }
    }
    // A concat of more inputs than a kernel can bind copies one input at a time.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    const many = Array.from({ "length": device.maxBindings + 3 }, (_, index) => ops.add(x, index));
    const results = await compare(device, graph, { "fetches": [ops.concat(many, 1)] }, { "x": [[1, 2, 3, 4], [2, 2]] }, { "exact": true });
    check(results[0].length === 4 * many.length, "every input is in the result");
    check(kernelsOf(device, graph, { "fetches": [ops.concat(many, 1)] }).nodes.some((node) => node.kernel === "webgpu.concat.copy"), "the concat runs on the GPU");
});

add("class numbers as targets, with padding, train on the GPU as on the CPU", async () => {
    const random = new Random(21, "class numbers");
    // Five positions per sample; the class of a position is that of its largest input, and the
    // last positions of some samples are padding (-1).
    const samples = Array.from({ "length": 64 }, () => {
        const x = Array.from({ "length": 20 }, () => random.normal());
        const length = 2 + random.below(4);
        const y = Array.from({ "length": 5 }, (_, position) => {
            const row = x.slice(position * 4, position * 4 + 4);
            return position < length ? row.indexOf(Math.max(...row)) : -1;
        });
        return { x, y };
    });
    const train = async (resource) => {
        const steps = new gw.layers.Input({ "shape": [5, 4] });
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(steps);
        const scores = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [steps],
            "outputs": [scores],
            "losses": [new gw.losses.SparseSoftmaxCrossEntropy({ "ignoreClass": -1 })],
            "metrics": [new gw.metrics.SparseCategoricalAccuracy({ "ignoreClass": -1 })],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new Tensor(sample.x, [5, 4]), "y": new Tensor(sample.y, [5], { "dtype": "int32" }) }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 5 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
        // Within a few answers: float32 on the GPU may tip a score that is close to another.
        agree(epoch.metrics.train, reference.history[index].metrics.train, "float64", 0.03, `accuracy of epoch ${index}`);
    });
    check(trained.history.at(-1).metrics.train[0] > trained.history[0].metrics.train[0], "the accuracy rises");
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("random numbers on the GPU are bit for bit the host's, for any step, seed and stream", async ({ device }) => {
    for (const [step, seed, stream] of [[0, 0, ""], [1, 7, "drop"], [2 ** 32 - 1, 2 ** 32 - 1, "/layer#12:random3"]]) {
        const { graph, ops } = newGraph();
        ops.input("x", [BATCH, 3]);
        const counter = ops.input("step", [], "uint32");
        const fetches = [ops.randomUniform(counter, [BATCH, 1001], seed, stream), ops.randomUniform(counter, [3, 7], seed, `${stream}!`)];
        await compare(device, graph, { fetches }, { "x": [new Array(15).fill(0), [5, 3]], "step": [[step], [], "uint32"] }, { "exact": true });
        check(kernelsOf(device, graph, { fetches }, 5).nodes.some((node) => node.kernel === "webgpu.randomUniform.philox"), "the numbers are drawn on the GPU");
    }
});

add("dropout, normalization, an embedding and a concatenation train on the GPU as on the CPU", async () => {
    const random = new Random(12, "tokens");
    const samples = Array.from({ "length": 60 }, () => {
        const tokens = Array.from({ "length": 4 }, () => random.below(9));
        const numbers = Array.from({ "length": 3 }, () => random.normal());
        return { tokens, numbers, "label": (tokens[0] + tokens[1]) % 2 === 0 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const tokens = new gw.layers.Input({ "shape": [4], "dtype": "int32" });
        const numbers = new gw.layers.Input({ "shape": [3] });
        const embedded = new gw.layers.Flatten().connect(new gw.layers.Embedding({ "inputDim": 8, "outputDim": 3, "embeddingsInitializer": new gw.initializers.RandomUniform({ "seed": 1 }) }).connect(tokens));
        const joined = new gw.layers.Concatenate().connect(embedded, numbers);
        const hidden = new gw.layers.Dense({ "units": 12, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(joined);
        const normal = new gw.layers.BatchNormalization().connect(hidden);
        const dropped = new gw.layers.Dropout({ "rate": 0.3 }).connect(normal);
        const scores = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(new gw.layers.LayerNormalization().connect(dropped));
        const model = await gw.model.create({
            "inputs": [tokens, numbers],
            "outputs": [scores],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({
            "x": [new Tensor(sample.tokens, [4], { "dtype": "int32" }), new Tensor(sample.numbers, [3])],
            "y": new Tensor(sample.label, [2])
        }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 4 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const reference = await train(cpu);
    const trained = await train(gpu);
    // The same values are dropped on both: otherwise the losses would differ far more.
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
    });
    const kernels = new Set(trained.model.plan().nodes.map((node) => node.kernel));
    for (const name of ["webgpu.randomUniform.philox", "webgpu.gather.rows", "webgpu.scatterAdd.direct", "webgpu.concat.copy", "webgpu.slice.copy"]) {
        check(kernels.has(name), `${name} runs on the GPU`);
    }
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// A small Transformer, its attention causal and with dropout, trains on the GPU as on the CPU.
// With `mask`, its attention takes a PaddingMask of the tokens too, which are padded with 0 in
// front: steps that may look at no position (padding, and every step of a sequence of padding
// alone) included. Without dropout, its attention is one op, also in training.
const smallTransformer = (mask, dropout = 0.2) => async () => {
    const random = new Random(13, "sequences");
    const samples = Array.from({ "length": 48 }, () => {
        const padding = mask ? 6 - random.below(7) : 0;
        return Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : (mask ? 1 + random.below(4) : random.below(5))));
    });
    const train = async (resource) => {
        const seeded = (seed) => new gw.initializers.GlorotUniform({ seed });
        const tokens = new gw.layers.Input({ "shape": [6], "dtype": "int32" });
        const embedded = new gw.layers.PositionEmbedding().connect(new gw.layers.Embedding({ "inputDim": 5, "outputDim": 8 }).connect(tokens));
        const sources = mask ? [embedded, new gw.layers.PaddingMask().connect(tokens)] : [embedded];
        const attended = new gw.layers.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true, mask, dropout, "kernelInitializer": seeded(1) }).connect(...sources);
        const block = new gw.layers.LayerNormalization().connect(new gw.layers.Add().connect(embedded, attended));
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": seeded(2) }).connect(block);
        const scores = new gw.layers.Dense({ "units": 5, "kernelInitializer": seeded(3) }).connect(new gw.layers.Add().connect(block, new gw.layers.Dense({ "units": 8 }).connect(hidden)));
        const model = await gw.model.create({
            "inputs": [tokens],
            "outputs": [scores],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        // Token t is to be predicted from token t - 2 (class 0 where that is padding).
        const dataset = new gw.data.Dataset(async (sequence) => ({
            "x": new Tensor(sequence, [6], { "dtype": "int32" }),
            "y": new Tensor(Array.from({ "length": 30 }, (_, index) => (index % 5 === (Math.floor(index / 5) < 2 ? 0 : sequence[Math.floor(index / 5) - 2]) ? 1 : 0)), [6, 5])
        }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 4 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
    });
    // The batched products of attention, its Dense projections as one kernel each, its softmax
    // and its dropout all run on the GPU.
    const nodes = trained.model.plan().nodes;
    const kernels = nodes.map((node) => node.kernel);
    // (Attention's products read its heads' transposes as they are: webgpu.matmulTransposed.)
    // Without dropout, attention and its gradient are kernels of their own.
    const expected = dropout > 0
        ? ["webgpu.matmul", "webgpu.dense.", "webgpu.softmax.", "webgpu.randomUniform."]
        : ["webgpu.dense.", "webgpu.attention.", "webgpu.attentionGrad."];
    for (const prefix of expected) {
        check(kernels.some((kernel) => kernel.startsWith(prefix)), `${prefix}* runs on the GPU: ${[...new Set(kernels)].join(", ")}`);
    }
    // So do the masks: the padding mask's "or" (maximum) and its "and" with the causal mask, which
    // the attention op applies itself.
    if (mask) {
        const generated = nodes.filter((node) => node.kernel === "webgpu.generated").map((node) => node.op);
        for (const op of dropout > 0 ? ["maximum", "minimum"] : ["maximum"]) {
            check(generated.some((group) => group.includes(op)), `${op} runs on the GPU: ${generated.join(", ")}`);
        }
    }
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
};

add("a small Transformer trains on the GPU as on the CPU", smallTransformer(false));
add("a small Transformer with a padding mask trains on the GPU as on the CPU", smallTransformer(true));
add("a small Transformer without dropout trains on the GPU as on the CPU, its attention one op", smallTransformer(false, 0));
add("a small Transformer with a padding mask and without dropout trains on the GPU as on the CPU", smallTransformer(true, 0));

add("composite ops agree with their decompositions on the GPU, and are lowered for dtypes their kernels do not take", async ({ device, plain }) => {
    const random = new Random(15, "composite");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal() * 3);
    const { graph, ops } = newGraph();
    // Channels of 8192 elements each (the chunked sums), and rows of 4 (one invocation each).
    const x = ops.input("x", [BATCH, 32, 32, 4]);
    const scale = ops.input("scale", [4]);
    const offset = ops.input("offset", [32, 4]);
    const g = ops.input("g", [BATCH, 32, 32, 4]);
    const statistics = (axes) => [ops.reduceMean(x, axes, true), ops.variance(x, axes, true)];
    const fetches = [
        ops.softmax(x), ops.logSoftmax(x, 1), ops.sigmoid(x),
        ops.variance(x, [0, 1, 2]), ops.variance(x, [3], true),
        ops.normalize(x, scale, offset, [0, 1, 2]),
        ops.normalize(x, scale, offset, [3], 1e-5),
        ops.normalize(x, offset, scale, [1, 2]),
        ops.normalizeGrad(x, scale, g, ...statistics([0, 1, 2]), [0, 1, 2]),
        ops.normalizeGrad(x, offset, g, ...statistics([2, 3]), [2, 3], 1e-2)
    ];
    const feeds = {
        "x": [numbers(8192), [2, 32, 32, 4]],
        "scale": [numbers(4), [4]],
        "offset": [numbers(128), [32, 4]],
        "g": [numbers(8192), [2, 32, 32, 4]]
    };
    await compare(device, graph, { fetches }, feeds, { "tolerance": 2e-4 });
    const kernels = new Set(kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel));
    for (const name of ["webgpu.softmax.rows", "webgpu.logSoftmax.rows", "webgpu.variance.groups", "webgpu.normalize.groups", "webgpu.normalizeGrad.groups"]) {
        check(kernels.has(name), `${name} runs on the GPU`);
    }
    // float16 has no kernels of its own here: the ops are lowered, and still run on the GPU.
    const half = newGraph();
    const h = half.ops.input("h", [BATCH, 8]);
    const narrowFetches = [half.ops.softmax(half.ops.cast(h, "float16")), half.ops.variance(half.ops.cast(h, "float16"), [0])];
    await compare(plain, half.graph, { "fetches": narrowFetches }, { "h": [numbers(16), [2, 8]] }, { "tolerance": stepOf("float16") * 4 });
    const lowered = kernelsOf(plain, half.graph, { "fetches": narrowFetches }).nodes;
    check(!lowered.some((node) => node.op === "softmax" || node.op === "variance"), "the float16 ops are lowered");
    check(lowered.some((node) => node.kernel === "webgpu.reduceMax.generated"), "their parts run on the GPU");
});

add("reductions of few long sums are split into chunks, with the same results", async ({ device }) => {
    const random = new Random(16, "split");
    const { graph, ops } = newGraph();
    // Values computed on the GPU, as in a model: reductions of fed inputs, which the host has
    // already, with small results, would run on the host.
    const x = ops.mul(ops.input("x", [BATCH, 64, 32, 3]), 2);
    const ints = ops.mul(ops.input("ints", [BATCH, 64, 32, 3], "int32"), 3);
    const bytes = ops.add(ops.input("bytes", [BATCH, 64, 32, 3], "uint8"), 1);
    const fetches = [
        ops.reduceSum(x, [0, 1, 2]), ops.reduceMean(x, [0, 1, 2], true), ops.reduceMax(x, [0, 1, 2]), ops.reduceSum(x),
        ops.reduceSum(ints, [0, 1, 2]), ops.reduceMax(ints, [0, 1, 2]), ops.reduceSum(bytes, [0, 1, 2]), ops.reduceMax(bytes)
    ];
    const count = 3 * 64 * 32 * 3;
    const values = Array.from({ "length": count }, () => random.normal());
    // One NaN in the second channel: the largest there is NaN, as Math.max finds it.
    values[1] = NaN;
    const intValues = Array.from({ "length": count }, () => random.below(2 ** 31) * (random.below(2) === 0 ? 1 : -1));
    await compare(device, graph, { fetches }, {
        "x": [values, [3, 64, 32, 3]],
        "ints": [intValues, [3, 64, 32, 3], "int32"],
        "bytes": [intValues.map((value) => Math.abs(value) % 256), [3, 64, 32, 3], "uint8"]
    }, { "tolerance": 1e-4 });
    const kernels = kernelsOf(device, graph, { fetches }, 3).nodes.map((node) => node.kernel);
    check(kernels.filter((name) => name.endsWith(".split")).length === fetches.length, `every reduction is split: ${kernels.join(", ")}`);
});

add("a split reduction of nothing gives what the other kernels give: 0, NaN and the smallest value", async ({ device }) => {
    const { graph, ops } = newGraph();
    // Computed on the GPU, as in a model; the reduced axis has no elements.
    const x = ops.mul(ops.input("x", [BATCH, 0, 3]), 2);
    const fetches = [ops.reduceSum(x, [1]), ops.reduceMean(x, [1]), ops.reduceMax(x, [1])];
    const kernels = { "reduceSum": "webgpu.reduceSum.split", "reduceMean": "webgpu.reduceMean.split", "reduceMax": "webgpu.reduceMax.split" };
    const results = await compare(device, graph, { fetches }, { "x": [[], [2, 0, 3]] }, { "exact": true, kernels });
    same(results, [new Array(6).fill(0), new Array(6).fill(NaN), new Array(6).fill(-Infinity)], "the results");
    const executable = new Executable(graph, { fetches }, { "backend": "webgpu", device, kernels });
    try {
        const chosen = executable.plan(2).nodes.map((node) => node.kernel).filter((name) => name.endsWith(".split"));
        same(chosen.sort(), Object.values(kernels).sort(), "the kernels");
    } finally {
        executable.dispose();
    }
});

add("forcing a kernel that does not exist names the kernels of the GPU and of its host", async ({ device }) => {
    const { graph, ops } = newGraph();
    const product = ops.matmul(ops.input("a", [BATCH, 3]), ops.input("b", [3, 2]));
    throws(() => new Executable(graph, { "fetches": [product] }, { "backend": "webgpu", device, "kernels": { "matmul": "nope" } }),
        (error) => error instanceof gw.errors.CompileError
            && /Kernel "nope" cannot run op "matmul" on backend "webgpu", nor on the host \("js"\)\. Kernels that can: /.test(error.message)
            && error.message.includes("webgpu.matmul.tiled") && error.message.includes("js.matmul.reference"),
        "the message");
});

add("a layer's ops run as one kernel on the GPU (rewrite rules), as the ops they replace", async ({ device }) => {
    const random = new Random(18, "layers");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    // A Conv2D layer's op runs with the kernel that kernel selection prefers, and with the other.
    for (const [conv, forced] of [[false, null], [true, null], [true, "webgpu.conv2dBias.direct"], [true, "webgpu.conv2dBias.split"]]) {
        for (const relu of [false, true]) {
            const kernels = forced ? { "conv2dBias": forced } : {};
            const { graph, ops } = newGraph();
            // Computed on the GPU, as in a model.
            const x = ops.mul(ops.input("x", conv ? [BATCH, 6, 6, 3] : [BATCH, 20]), 1.5);
            const kernel = ops.input("kernel", conv ? [3, 3, 3, 5] : [20, 5]);
            const bias = ops.input("bias", [5]);
            const sum = ops.add(conv ? ops.conv2d(x, kernel, [2, 2], "same") : ops.matmul(x, kernel), bias);
            const fetches = [relu ? ops.relu(sum) : sum];
            await compare(device, graph, { fetches }, {
                "x": conv ? [numbers(216), [2, 6, 6, 3]] : [numbers(40), [2, 20]],
                "kernel": conv ? [numbers(135), [3, 3, 3, 5]] : [numbers(100), [20, 5]],
                "bias": [numbers(5), [5]]
            }, { "tolerance": 1e-5, kernels });
            const chosen = kernelsOf(device, graph, { fetches }, 2, kernels).nodes.map((node) => node.kernel);
            const fused = forced ?? (conv ? "webgpu.conv2dBias.tiled" : "webgpu.dense.tiled");
            check(chosen.includes(fused) && !chosen.some((name) => name.startsWith("webgpu.add")), `${fused}: ${chosen.join(", ")}`);
        }
    }
});

add("quantization: codes, values and products of codes on the GPU, as on the host", async ({ device, plain }) => {
    const random = new Random(19, "quantize");
    const count = 2 * 64;
    // Ties of every scale below (multiples of 1/16), their neighbours, values that saturate, NaN,
    // infinities and random numbers.
    const values = [0, -0, NaN, Infinity, -Infinity, 1e6, -1e6, 0.0625, -0.0625, 0.1875, 2.5, -3.5, 1.25];
    while (values.length < count) {
        const tie = (random.below(400) - 200 + 0.5) / 8;
        values.push(tie, Math.fround(tie * (1 + 2 ** -22)), random.normal() * 20);
    }
    values.length = count;
    // With powers of two as scales, the GPU divides exactly, so its codes are the host's.
    const powers = Array.from({ "length": 64 }, (_, index) => 2 ** ((index % 7) - 3));
    for (const [target, label] of [[device, "device"], [plain, "32-bit"]]) {
        const { graph, ops } = newGraph();
        // Computed on the GPU, as in a model.
        const x = ops.mul(ops.input("x", [BATCH, 64]), 1);
        const x16 = ops.cast(x, "float16");
        const channels = ops.reshape(x, [BATCH, 16, 4]);
        const fetches = [
            ops.quantize(x, ops.constant(0.25, []), "int8"),
            ops.quantize(x, ops.constant(powers, [64]), "int8"),
            ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "int4"),
            ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "uint8"),
            ops.quantize(x, ops.constant(0.5, [], "float16"), "int16"),
            // float16 operands: the quotient is rounded to float16 first, as on the host.
            ops.quantize(x16, ops.constant(0.25, [], "float16"), "int8"),
            ops.quantize(x16, ops.constant(0.25, []), "int32"),
            ops.dequantize(ops.quantize(x, ops.constant(0.25, []), "int8"), ops.constant(-0.375, [])),
            ops.dequantize(ops.quantize(channels, ops.constant([0.125, 0.5, 2, 4], [4]), "int4"), ops.constant([1, 0.5, 2, 3], [4]))
        ];
        const feeds = { "x": [values, [2, 64]] };
        await compare(target, graph, { fetches }, feeds, { "exact": true });
        await compare(target, graph, { fetches }, feeds, { "exact": true, "fusion": false });
        const kernels = kernelsOf(target, graph, { fetches }).nodes;
        check(!kernels.some((node) => node.op.includes("quantize") && !node.kernel.startsWith("webgpu.")), `${label}: quantize runs on the GPU`);
    }

    // Any other scale: WGSL divides to within 2.5 units in the last place, so a quotient next to a
    // halfway point may round to the next code.
    {
        const { graph, ops } = newGraph();
        const scales = Array.from({ "length": 64 }, () => 0.01 + random.below(1000) / 997);
        const codes = ops.quantize(ops.mul(ops.input("x", [BATCH, 64]), 1), ops.constant(scales, [64]), "int8");
        const feeds = { "x": new Tensor(values, [2, 64]) };
        const executable = new Executable(graph, { "fetches": [codes] }, { "backend": "webgpu", device });
        try {
            const [expected] = run(graph, { feeds, "fetches": [codes] });
            const [actual] = await executable.run({ feeds });
            let different = 0;
            expected[VALUES].forEach((code, index) => {
                check(Math.abs(actual[VALUES][index] - code) <= 1, `code ${index}: ${actual[VALUES][index]} is not within 1 of ${code}`);
                different += actual[VALUES][index] === code ? 0 : 1;
            });
            check(different <= count / 16, `${different} codes differ`);
            [expected, actual].forEach((tensor) => tensor.dispose());
        } finally {
            executable.dispose();
            feeds.x.dispose();
        }
    }

    // Products of codes: summed in int32, exactly (and wrapping as int32 does), then rescaled.
    {
        const { graph, ops } = newGraph();
        const a = ops.input("a", [BATCH, 37], "int8");
        const b = ops.input("b", [37, 19], "int4");
        const wideA = ops.input("wideA", [BATCH, 37], "int32");
        const wideB = ops.input("wideB", [37, 19], "int32");
        const rows = ops.input("rows", [BATCH, 1]);
        const columns = ops.input("columns", [19]);
        const fetches = [
            ops.quantizedMatmul(a, rows, b, columns),
            ops.quantizedMatmul(a, ops.constant(0.5, []), b, ops.constant(-0.125, [])),
            ops.quantizedMatmul(wideA, ops.constant(1, []), wideB, columns)
        ];
        const codes = (length, bits) => Array.from({ "length": length }, () => random.below(2 ** bits) - 2 ** (bits - 1));
        await compare(device, graph, { fetches }, {
            "a": [codes(2 * 37, 8), [2, 37], "int8"],
            "b": [codes(37 * 19, 4), [37, 19], "int4"],
            "wideA": [codes(2 * 37, 32), [2, 37], "int32"],
            "wideB": [codes(37 * 19, 32), [37, 19], "int32"],
            "rows": [[0.01, 3.5], [2, 1]],
            "columns": [Array.from({ "length": 19 }, () => random.normal()), [19]]
        }, { "exact": true });
        const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
        check(kernels.filter((name) => name === "webgpu.quantizedMatmul.tiled").length === fetches.length, `quantizedMatmul runs on the GPU: ${kernels.join(", ")}`);
    }
});

// An op that only the host has a kernel for, for the fallback policy.
defineOp({ "name": "testHalve", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "grad": (ops, inputs, outputs, [g]) => [ops.mul(g, 0.5)] });
defineReferenceKernel("testHalve", ([x], attrs, output) => {
    const result = output.data ?? new (getDType(output.dtype).array)(x.data.length);
    for (let i = 0; i < x.data.length; i++) {
        result[i] = x.data[i] / 2;
    }
    return result;
});
registerKernel({ "op": "testHalve", "backend": "js", "name": "js.testHalve.test", "create": (node) => ({ "run": (inputs, output) => getReferenceKernel("testHalve")(inputs, node.attrs, output) }) });

add("an op the GPU has no kernel for is a compile error, unless compile.fallback hands it to the host", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const fetches = [ops.mul(ops.testHalve(ops.mul(x, 3)), 2)];
    throws(
        () => new Executable(graph, { fetches }, { "backend": "webgpu", device }),
        (error) => error instanceof gw.errors.CompileError && /Backend "webgpu" has no kernel for: testHalve\. To run it on the CPU instead, set compile\.fallback to "resource:<id>"/.test(error.message),
        "without a fallback"
    );
    const results = await compare(device, graph, { fetches }, { "x": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]] }, { "fallback": "cpu", "exact": true });
    same(results[0], [3, 6, 9, 12, 15, 18, 21, 24], "the host halves between work on the GPU");
    const executable = new Executable(graph, { fetches }, { "backend": "webgpu", device, "fallback": "cpu" });
    check(executable.plan(2).nodes.some((node) => node.kernel === "js.testHalve.test"), "testHalve runs on the host");
    check(executable.notes.some((note) => note.code === "op-on-host" && note.op === "testHalve"), "diagnostics tell");
    executable.dispose();
});

// An op that only the host has a kernel for, which asks for scratch memory.
defineOp({ "name": "testScratch", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x });
defineReferenceKernel("testScratch", ([x], attrs, output) => Float32Array.from(x.data, (value) => value * 2));
registerKernel({
    "op": "testScratch", "backend": "js", "name": "js.testScratch.scratch", "cost": () => 0.01,
    "create": () => ({
        "scratch": 16,
        "run": ([x], output, scratch) => {
            if (!(scratch instanceof Uint8Array) || scratch.length < 16) {
                throw new Error("the kernel got no scratch memory");
            }
            return Float32Array.from(x.data, (value) => value * 2);
        }
    })
});

add("a host kernel in a step on the GPU gets the scratch memory it asks for", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const fetches = [ops.mul(ops.testScratch(ops.mul(x, 3)), 2)];
    const results = await compare(device, graph, { fetches }, { "x": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]] }, { "fallback": "cpu", "exact": true });
    same(results[0], [12, 24, 36, 48, 60, 72, 84, 96], "the host doubles with its scratch memory between work on the GPU");
});

add("transpose and broadcastTo", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2, 3, 4]);
    const column = ops.input("column", [3, 1], "int32");
    const fetches = [
        ops.transpose(x), ops.transpose(x, [1, 0, 2]), ops.transpose(x, [0, 2, 1]),
        ops.broadcastTo(column, [2, 3, 4]), ops.broadcastTo(column, [3, 5])
    ];
    await compare(device, graph, { fetches }, {
        "x": [Array.from({ "length": 24 }, (_, index) => index), [2, 3, 4]],
        "column": [[-1, 0, 7], [3, 1], "int32"]
    });
});

add("random element-wise graphs: the GPU agrees with the interpreter", async ({ device }) => {
    const random = new Random(11, "fuzz");
    const unary = ["neg", "abs", "relu", "tanh"];
    const binary = ["add", "sub", "mul", "maximum", "minimum"];
    for (let trial = 0; trial < 30; trial++) {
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
                pool.push(ops.reduceSum(pick(), [-1], true));
            } else {
                pool.push(ops[binary[random.below(binary.length)]](pick(), random.below(3) === 0 ? random.below(5) - 2 : pick()));
            }
        }
        await compare(device, graph, { "fetches": pool.slice(-4) }, {
            "a": [Array.from({ "length": 12 }, () => random.normal()), [3, 4]],
            "b": [Array.from({ "length": 4 }, () => random.normal()), [4]],
            "c": [[-2, 0, 3], [3, 1], "int32"]
        }, { "tolerance": 1e-4 });
    }
});

add("a group with more inputs than a kernel can bind is split", async ({ device }) => {
    const { graph, ops } = newGraph();
    const count = device.maxBindings + 4;
    // With the batch dimension, so that the work is not small enough to stay on the host.
    const inputs = Array.from({ "length": count }, (_, index) => ops.input(`x${index}`, [BATCH, 3]));
    const total = inputs.reduce((sum, input) => ops.add(sum, input));
    const fused = kernelsOf(device, graph, { "fetches": [total] }).nodes.filter((node) => node.op.startsWith("fused"));
    check(fused.length >= 2, `${fused.length} fused units`);
    check(fused.every((node) => node.kernel === "webgpu.generated"), "fused units on the GPU");
    const feeds = Object.fromEntries(inputs.map((_, index) => [`x${index}`, [[index, -index, 0.5], [1, 3]]]));
    same(await compare(device, graph, { "fetches": [total] }, feeds), [[(count * (count - 1)) / 2, -(count * (count - 1)) / 2, count / 2]], "sum");
});

add("the device reports invalid work, and allocations it cannot make", async ({ device }) => {
    // A kernel with a bug in its source is reported when its work is sent, not ignored, and its
    // pipeline, which does not compile, where it is used.
    const broken = device.pipeline("@compute @workgroup_size(1) fn main() { let x: u32 = 1.5; }");
    await rejects(device.submit(), (error) => /WebGPU reported an error on resource "test-gpu"/.test(error.message), "invalid shader");
    await device.compiled();
    throws(() => device.dispatch(broken, null, [1, 1, 1]), (error) => /WebGPU reported an error on resource "test-gpu"/.test(error.message), "a pipeline that did not compile");
    throws(() => device.allocate(2 ** 50), (error) => error instanceof gw.errors.OutOfMemoryError && error.resource === "test-gpu", "huge allocation");
    // The device still works.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2]);
    same(await compare(device, graph, { "fetches": [ops.mul(x, 2)] }, { "x": [[1, 2], [1, 2]] }), [[2, 4]], "afterwards");
});

add("float64 runs on the host, exactly as the reference, between work on the GPU", async ({ device }) => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const wide = ops.cast(ops.mul(x, 3), "float64");                       // on the host
    const back = ops.mul(ops.cast(ops.exp(wide), "float32"), x);          // on the GPU again
    const fetches = [wide, back, ops.reduceSum(ops.cast(back, "float64"))];
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    check(kernels.some((kernel) => kernel.startsWith("js.")), kernels.join(", "));
    check(kernels.some((kernel) => kernel.startsWith("webgpu.")), kernels.join(", "));
    await compare(device, graph, { fetches }, { "x": [[1.5, -2, 4, 0.25, 7, -10], [2, 3]] });
});

add("variables on the GPU: reads see the start of the step, and swaps work", async ({ device }) => {
    const { graph, ops } = newGraph();
    const a = graph.addVariable("a", [40], { "initialValue": Array.from({ "length": 40 }, (_, index) => index) });
    const b = graph.addVariable("b", [40], { "initialValue": Array.from({ "length": 40 }, (_, index) => -index) });
    const small = graph.addVariable("small", [2], { "initialValue": [1, 2] });
    const counter = graph.addVariable("counter", [], { "dtype": "int32" });
    const narrow = graph.addVariable("narrow", [40], { "dtype": "fp8_e5m2", "initialValue": Array.from({ "length": 40 }, (_, index) => index / 4) });
    ops.assign(a, ops.read(b));
    ops.assign(b, ops.add(ops.read(a), 10));
    ops.assign(small, ops.mul(ops.read(small), ops.reduceSum(ops.read(a))));
    ops.assign(counter, ops.add(ops.read(counter), 1));
    // fp8 times a float32 scalar is float32; the cast rounds it back on the GPU.
    ops.assign(narrow, ops.cast(ops.mul(ops.read(narrow), 1.5), "fp8_e5m2"));
    const assigns = graph.nodes.filter((node) => node.op === "assign");
    await compare(device, graph, { "fetches": [ops.read(a), ops.read(b), ops.read(small), ops.read(counter), ops.read(narrow)], assigns });
});

add("assignments are made in place where nothing reads the old value after them, as the interpreter", async ({ device }) => {
    const values = (length, scale) => Array.from({ "length": length }, (_, index) => (index - length / 2) * scale);
    {
        const { graph, ops } = newGraph();
        const w = graph.addVariable("w", [64], { "initialValue": values(64, 0.5) });
        const m = graph.addVariable("m", [64], { "initialValue": values(64, -0.25) });
        const fresh = graph.addVariable("fresh", [64]);
        const late = graph.addVariable("late", [64], { "initialValue": values(64, 2) });
        const viewed = graph.addVariable("viewed", [8, 8], { "initialValue": values(64, 1) });
        const g = ops.input("g", [64]);
        // An optimizer's update: reads the variables it assigns, element by element (in place,
        // reading the old values through the bindings it writes).
        const moment = ops.add(ops.mul(ops.read(m), 0.9), ops.mul(g, 0.1));
        ops.assign(m, moment);
        ops.assign(w, ops.sub(ops.read(w), ops.mul(moment, 0.5)));
        // A new value that does not read the variable.
        ops.assign(fresh, ops.add(g, 1));
        // Read after its update (not in place: the read sees the value at the start of the step).
        ops.assign(late, ops.mul(ops.read(late), 3));
        const later = ops.reduceSum(ops.read(late));
        // Read through a view after its update.
        ops.assign(viewed, ops.add(ops.read(viewed), 1));
        const view = ops.mul(ops.reshape(ops.read(viewed), [64]), g);
        const assigns = graph.nodes.filter((node) => node.op === "assign");
        await compare(device, graph, { "fetches": [later, view], assigns }, { "g": [values(64, 0.125), [64]] });
    }
    // The new value of a variable of 1 MB takes no memory of the plan.
    {
        const { graph, ops } = newGraph();
        const big = graph.addVariable("big", [262144]);
        ops.assign(big, ops.add(ops.mul(ops.read(big), 0.5), 1));
        const assigns = graph.nodes.filter((node) => node.op === "assign");
        const { peakMemory } = kernelsOf(device, graph, { assigns });
        check(peakMemory < 262144 * 4, `the plan holds ${peakMemory} bytes`);
    }
});

// The README model with fixed seeds and made-up data, trained on a resource.
async function trainReadme(resource, { epochs = 3, onBatchEnd } = {}) {
    const input = new gw.layers.Flatten({ "shape": [128] });
    const dense = new gw.layers.Dense({ "units": 128, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 7 }) });
    const output = new gw.layers.Dense({ "units": 10, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 8 }) });
    dense.connect(input);
    output.connect(dense);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.PSNR()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
        "resources": [resource]
    });
    const random = new Random(1, "data");
    const samples = Array.from({ "length": 100 }, () => {
        const x = Array.from({ "length": 128 }, () => random.uniform());
        return { x, "y": Array.from({ "length": 10 }, (_, j) => x.slice(j * 12, j * 12 + 12).reduce((sum, value) => sum + value, 0) / 12) };
    });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new Tensor(x, [128]), "y": new Tensor(y, [10]) }), { "batch": 32 });
    dataset.add(...samples);
    const callback = onBatchEnd && ((batch) => onBatchEnd(batch, model, dataset));
    const history = await model.fit(dataset, { epochs, "callbacks": { "onBatchEnd": callback } });
    const evaluation = await model.evaluate(dataset);
    const probe = new Tensor(samples.slice(0, 3).flatMap((sample) => sample.x), [3, 128]);
    const predicted = await model.predict(probe);
    const prediction = Array.from(await predicted.data());
    predicted.dispose();
    probe.dispose();
    return { model, history, evaluation, prediction };
}

add("the README model trains on the GPU as on the CPU, waiting for the GPU once per step", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const reference = await trainReadme(cpu);

    // Count how often a step sends work and waits for it.
    const gpuDevice = getResource(gpu).device;
    let submits = 0;
    gpuDevice.submit = function submit() {
        submits++;
        return Object.getPrototypeOf(this).submit.call(this);
    };
    const batches = [];
    const trained = await trainReadme(gpu, { "onBatchEnd": () => batches.push(submits) });
    delete gpuDevice.submit;

    // Each training step waits once: at its end, for the loss. The metrics are on the host.
    batches.forEach((count, index) => check(count === index + 1, `submits after batch ${index}: ${count}`));
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-5, `loss of epoch ${index}`);
        agree(epoch.metrics.train, reference.history[index].metrics.train, "float64", 1e-5, `PSNR of epoch ${index}`);
    });
    agree(trained.evaluation.losses, reference.evaluation.losses, "float64", 1e-5, "evaluated loss");
    agree(trained.evaluation.metrics, reference.evaluation.metrics, "float64", 1e-5, "evaluated PSNR");
    agree(trained.prediction, reference.prediction, "float32", 1e-4, "prediction");
    check(gw.memory().bytes[gpu] > 0, "the model holds GPU memory");
    // The layers' products, and those of their gradients, which read transposes as they are.
    const products = trained.model.plan().nodes.map((node) => node.kernel);
    check(products.includes("webgpu.dense.tiled") && products.includes("webgpu.matmulTransposed.tiled"), `products on the GPU: ${products.join(", ")}`);

    await reference.model.dispose();
    await trained.model.dispose();
    // Everything the model had on the GPU is freed.
    check(gw.memory().bytes[gpu] === undefined, "GPU memory after dispose");
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("calls during training on the GPU change nothing: steps take turns on the device", async () => {
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const plainRun = await trainReadme(gpu);
    // An evaluation that is not awaited goes on while training does, and a prediction runs
    // between two steps. Neither trains, so training must come out exactly the same.
    const pending = [];
    const busy = await trainReadme(gpu, {
        "onBatchEnd": async (batch, model, dataset) => {
            pending.push(model.evaluate(dataset));
            const probe = new Tensor(new Float32Array(2 * 128).fill(0.5), [2, 128]);
            (await model.predict(probe)).dispose();
            probe.dispose();
        }
    });
    const evaluations = await Promise.all(pending);
    check(evaluations.length === 12, `${evaluations.length} evaluations`);
    check(evaluations.every((evaluation) => Number.isFinite(evaluation.losses[0]) && Number.isFinite(evaluation.metrics[0])), "finite evaluations");
    same(busy.history, plainRun.history, "history");
    same(busy.prediction, plainRun.prediction, "prediction");
    await plainRun.model.dispose();
    await busy.model.dispose();
    check(gw.memory().bytes[gpu] === undefined, "GPU memory after dispose");
    await gw.backend.removeResource(gpu);
});

// A Dense layer whose weights are of another dtype, calculated in it.
class NarrowDense extends gw.layers.Layer {
    constructor(options) {
        super(options);
        this.dtype = options.dtype;
    }

    build([shape]) {
        this.weights = this.addVariable("weights", [shape.at(-1), 4], { "dtype": this.dtype, "initializer": new gw.initializers.HeNormal({ "seed": 5 }) });
    }

    call([x], ops) {
        return ops.cast(ops.matmul(ops.cast(x, this.dtype), ops.read(this.weights)), "float32");
    }
}

// Trains a small model with a NarrowDense layer on "js" and on "webgpu"; returns both losses,
// both evaluations with the declared and with the master weights, and the GPU model's plan.
async function trainNarrow(dtype) {
    const losses = [];
    const evaluations = [];
    let plan = null;
    for (const backend of ["js", "webgpu"]) {
        const resource = await gw.backend.addResource({ backend });
        const input = new gw.layers.Input({ "shape": [6] });
        const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(input);
        const narrow = new NarrowDense({ "name": "narrow", dtype }).connect(hidden);
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 9 }) }).connect(narrow);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (index) => ({
            "x": new Tensor(Array.from({ "length": 6 }, (_, j) => Math.sin(index + j)), [6]),
            "y": new Tensor([Math.cos(index), index % 2], [2])
        }), { "batch": 8 });
        dataset.add(...Array.from({ "length": 24 }, (_, index) => index));
        const history = await model.fit(dataset, { "epochs": 3 });
        losses.push(history.map((epoch) => epoch.losses.train[0]));
        evaluations.push({
            "declared": (await model.evaluate(dataset)).losses[0],
            "master": (await model.evaluate(dataset, { "weights": "master" })).losses[0]
        });
        if (backend === "webgpu") {
            plan = model.plan();
        }
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
    return { "cpu": losses[0], "gpu": losses[1], "evaluations": { "cpu": evaluations[0], "gpu": evaluations[1] }, plan };
}

add("a float16 layer trains on the GPU, widened", async () => {
    const { cpu, gpu, plan } = await trainNarrow("float16");
    check(plan.nodes.some((node) => node.op === "matmul" && node.dtype === "float16" && node.kernel === "webgpu.matmul.tiled"), "float16 matmul on the GPU");
    // A float32 difference on the GPU can move a float16 value by a step.
    agree(gpu, cpu, "float64", 1e-2, "losses");
});

add("an fp8 layer trains on the GPU with float32 master weights, which evaluate() can measure", async () => {
    const { cpu, gpu, evaluations, plan } = await trainNarrow("fp8_e4m3");
    // The optimizer updates the float32 master on the GPU; the forward pass rounds it to fp8.
    check(plan.nodes.some((node) => node.op === "matmul" && node.dtype === "fp8_e4m3" && node.kernel === "webgpu.matmul.tiled"), "fp8 matmul on the GPU");
    check(!plan.nodes.some((node) => node.layer === "optimizer" && node.dtype === "fp8_e4m3"), "the optimizer works in float32");
    // A float32 difference on the GPU can move a master across an fp8 tie, so the losses agree
    // within a few percent; the masters themselves are float32 and agree closely.
    agree(gpu, cpu, "float64", 5e-2, "losses");
    agree([evaluations.gpu.declared], [evaluations.cpu.declared], "float64", 5e-2, "declared weights");
    agree([evaluations.gpu.master], [evaluations.cpu.master], "float64", 5e-2, "master weights");
    check(evaluations.gpu.master !== evaluations.gpu.declared, "the masters are not the fp8 weights");
});

add("a float64 layer trains, with that part on the host", async () => {
    const { cpu, gpu, plan } = await trainNarrow("float64");
    check(plan.nodes.some((node) => node.op === "matmul" && node.dtype === "float64" && node.kernel.startsWith("js.")), "float64 matmul on the host");
    agree(gpu, cpu, "float64", 1e-4, "losses");
});

add("diagnostics tell which dtypes run widened on the GPU, and what runs on the host", async ({ device }) => {
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const modelWith = async (dtype) => {
        const input = new gw.layers.Input({ "shape": [6] });
        let last = new gw.layers.Dense({ "units": 8, "name": "hidden" }).connect(input);
        if (dtype) {
            last = new NarrowDense({ "name": "narrow", dtype }).connect(last);
        }
        return gw.model.create({
            "inputs": [input],
            "outputs": [new gw.layers.Dense({ "units": 2 }).connect(last)],
            "losses": [new gw.losses.MeanSquaredError({ "name": "mse" })],
            "metrics": [new gw.metrics.PSNR({ "name": "psnr" })],
            "optimizer": new gw.optimizers.Adam(),
            "resources": [gpu]
        });
    };
    const summary = (model) => model.diagnostics().map(({ level, code, dtype, computeDType, storageDType }) => [level, code, dtype, computeDType, storageDType].filter(Boolean).join(" "));

    // The built-in loss, metric and optimizer keep small sums in float64, on the host: an info.
    const plain = await modelWith(null);
    same(summary(plain), ["info dtype-on-host float64"], "plain model");
    same(plain.diagnostics()[0].layers, ["loss:mse", "metric:psnr", "optimizer"], "where the float64 comes from");
    await plain.dispose();

    // fp8 runs on the GPU, calculated in float32 and stored in 16 bits where it can be.
    const fp8 = await modelWith("fp8_e4m3");
    const stored = device.target.f16 ? "float16" : "float32";
    same(summary(fp8), [`warning dtype-widened fp8_e4m3 float32 ${stored}`, "info dtype-on-host float64", "info master-weights fp8_e4m3"], "fp8 model");
    check(fp8.diagnostics()[0].message.includes("The results are fp8_e4m3's; the speed is float32's."), fp8.diagnostics()[0].message);
    await fp8.dispose();

    // A float64 layer of the user's own runs on the host: a warning.
    const wide = await modelWith("float64");
    same(summary(wide), ["warning dtype-on-host float64"], "float64 model");
    check(wide.diagnostics()[0].layers.includes("narrow"), "the layer is named");
    await wide.dispose();
    await gw.backend.removeResource(gpu);

    // A sum of saturating integers could wrap on the GPU, so it runs on the host.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 8], "int4");
    const executable = new Executable(graph, { "fetches": [ops.reduceSum(x, [1]), ops.add(x, x)] }, { "backend": "webgpu", device, "resource": "test-gpu" });
    const notes = summarize(executable.notes, "test-gpu");
    executable.dispose();
    // The sum is calculated in float64 on the host, the doubling in int32 on the GPU. (Nodes of a
    // bare graph come from no layer, so moving them is only an info.)
    same(notes.map(({ level, code, dtype, computeDType, ops: noted }) => [level, code, dtype, computeDType ?? null, noted]), [
        ["warning", "dtype-widened", "int4", "float64", ["reduceSum"]],
        ["warning", "dtype-widened", "int4", "int32", ["add"]],
        ["info", "op-on-host", "int4", null, ["reduceSum"]]
    ], "int4 sum");
});

// Collects what export() writes into one Uint8Array.
async function exportBytes(model, options) {
    const chunks = [];
    await model.export((chunk) => {
        chunks.push(chunk);
    }, options);
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return bytes;
}

add("a model trained on the GPU saves, resumes exactly from a checkpoint, and loads on the CPU", async () => {
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const input = new gw.layers.Input({ "shape": [6] });
    const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(input);
    const narrow = new NarrowDense({ "name": "narrow", "dtype": "fp8_e4m3" }).connect(hidden);
    const whole = await gw.model.create({
        "inputs": [input],
        "outputs": [narrow],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
        "resources": [gpu]
    });
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new Tensor(Array.from({ "length": 6 }, (_, j) => Math.sin(index + j)), [6]),
        "y": new Tensor([Math.cos(index), Math.sin(index), index % 2, 0.5], [4])
    }), { "batch": 8, "shuffle": true, "seed": 3 });
    dataset.add(...Array.from({ "length": 24 }, (_, index) => index));
    let checkpoint = null;
    const history = await whole.fit(dataset, {
        "epochs": 4,
        "callbacks": {
            "onEpochEnd": async (epoch) => {
                if (epoch === 1) {
                    // Read back from the GPU: weights, fp8 masters and Adam's state.
                    checkpoint = await exportBytes(whole, { "optimizer": true });
                }
            }
        }
    });
    const resumed = await gw.model.load(checkpoint, { "resources": [gpu] });
    same(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2), "the epochs after the checkpoint");

    const probe = new Tensor(Array.from({ "length": 12 }, (_, index) => Math.cos(index)), [2, 6]);
    const predict = async (model) => {
        const output = await model.predict(probe);
        const values = Array.from(await output.data());
        output.dispose();
        return values;
    };
    const final = await exportBytes(whole);
    const onCpu = await gw.model.load(final, { "resources": [cpu] });
    // The same fp8 weights; the GPU's float32 sums can move a result across an fp8 tie.
    agree(await predict(onCpu), await predict(whole), "float32", 0.15, "predictions on the CPU");
    // Quantized, read back from the GPU: the same codes on either side.
    const quantized = await exportBytes(whole, { "quantize": "int8" });
    const quantizedOnGpu = await gw.model.load(quantized, { "resources": [gpu] });
    const quantizedOnCpu = await gw.model.load(quantized, { "resources": [cpu] });
    agree(await predict(quantizedOnGpu), await predict(quantizedOnCpu), "float32", 0.15, "quantized predictions");
    probe.dispose();
    for (const model of [whole, resumed, onCpu, quantizedOnGpu, quantizedOnCpu]) {
        await model.dispose();
    }
    await gw.backend.removeResource(gpu);
    await gw.backend.removeResource(cpu);
});

add("on the GPU the next batch loads while a step runs, and a pass that ends early frees it", async () => {
    const before = gw.memory();
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const random = new Random(41, "ahead");
    const samples = Array.from({ "length": 40 }, () => Array.from({ "length": 8 }, () => random.uniform()));
    // A model, and a dataset of 5 batches of 8 whose loader counts its calls and fails for the
    // sample `failing`.
    const setup = async (resource, failing = -1) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [resource] });
        const counter = { "loaded": 0 };
        const dataset = new gw.data.Dataset(async (index) => {
            counter.loaded++;
            if (index === failing) {
                throw new Error("no such sample");
            }
            return { "x": new Tensor(samples[index], [8]), "y": new Tensor([0, 1], [2]) };
        }, { "batch": 8 });
        dataset.add(...samples.map((_, index) => index));
        return { model, dataset, counter };
    };
    try {
        // When batch i ends, the GPU has had loading of batch i + 1 started; "js", whose steps run
        // on the thread that loads, loads it when it is due.
        for (const [resource, early] of [[gpu, true], [cpu, false]]) {
            const { model, dataset, counter } = await setup(resource);
            const extra = [];
            await model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": (batch) => extra.push(counter.loaded - (batch + 1) * 8) } });
            const expected = early ? extra.slice(0, -1).every((count) => count > 0) && extra.at(-1) === 0 : extra.every((count) => count === 0);
            check(expected, `${resource}: samples loaded beyond the batches that ended: ${extra.join(", ")}`);
            await model.dispose();
        }
        // A loader that fails while a step runs: fit() fails with its error when its batch is due.
        {
            const { model, dataset } = await setup(gpu, 20);
            let ended = 0;
            await rejects(model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": () => ended++ } }), (error) => error.message.includes("no such sample"), "fit with a failing loader");
            check(ended === 2, `${ended} batches ended before the one that failed`);
            await model.dispose();
        }
        // A fit stopped from a callback, and one whose resource goes: the batch loaded ahead is freed.
        {
            const { model, dataset } = await setup(gpu);
            await model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": () => model.dispose() } });
        }
        {
            const doomed = await gw.backend.addResource({ "backend": "webgpu" });
            const { model, dataset } = await setup(doomed);
            await rejects(model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": () => gw.backend.removeResource(doomed) } }),
                (error) => error instanceof gw.errors.ResourceLostError, "fit on a removed resource");
            await model.dispose();
        }
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
    const after = gw.memory();
    check(after.tensors === before.tensors && after.bytes.host === before.bytes.host, `${after.tensors - before.tensors} tensors left behind`);
});

add("without a callback after every batch, steps follow each other on the GPU, with the same results", async () => {
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    // Counts the steps in flight: sent to the device, their results not read back yet.
    const device = getResource(gpu).device;
    const submit = device.submit.bind(device);
    let inFlight = 0;
    let most = 0;
    device.submit = async () => {
        inFlight++;
        most = Math.max(most, inFlight);
        try {
            return await submit();
        } finally {
            inFlight--;
        }
    };
    const random = new Random(42, "overlap");
    const samples = Array.from({ "length": 64 }, () => Array.from({ "length": 16 }, () => random.uniform()));
    // A model trained on the first `batches` batches of `samples`; batch `bad` has data that does
    // not fit the model. Resolves to { history, error, inFlight, predicted }.
    const train = async ({ callbacks = {}, narrow = null, batches = 8, epochs = 2, bad = -1 } = {}) => {
        const input = new gw.layers.Input({ "shape": [16] });
        let last = new gw.layers.Dense({ "units": 32, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        if (narrow) {
            last = new NarrowDense({ "name": "narrow", "dtype": narrow }).connect(last);
        }
        const output = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(last);
        // A metric sums each batch into a float64 variable on the host, after the step's turn.
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [gpu] });
        const dataset = new gw.data.Dataset(async (index) => ({
            "x": new Tensor(Math.floor(index / 8) === bad ? [...samples[index], 0] : samples[index], [Math.floor(index / 8) === bad ? 17 : 16]),
            "y": new Tensor(samples[index].slice(0, 4), [4])
        }), { "batch": 8 });
        dataset.add(...samples.slice(0, batches * 8).map((_, index) => index));
        most = 0;
        let history = null;
        let error = null;
        try {
            history = await model.fit(dataset, { epochs, callbacks });
        } catch (failure) {
            error = failure;
        }
        const steps = most;
        const probe = new Tensor(samples.slice(0, 4).flat(), [4, 16]);
        const predicted = await model.predict(probe);
        const values = Array.from(await predicted.data());
        predicted.dispose();
        probe.dispose();
        await model.dispose();
        return { history, error, "inFlight": steps, "predicted": values };
    };
    try {
        // Two steps in flight without a callback, one with: the same losses, metrics and weights.
        const following = await train();
        const waiting = await train({ "callbacks": { "onBatchEnd": () => {} } });
        check(following.inFlight === 2 && waiting.inFlight === 1, `steps in flight: ${following.inFlight} and ${waiting.inFlight}`);
        same(following.history, waiting.history, "losses");
        same(following.predicted, waiting.predicted, "predictions");
        // A step that sends work to the device twice (a float64 layer between two of the GPU)
        // keeps its turn until its results are read back.
        const twice = await train({ "narrow": "float64" });
        check(twice.inFlight === 1, `steps in flight with a float64 layer: ${twice.inFlight}`);
        // A batch whose data does not fit stops fit() there, before a later batch trains: the
        // weights are those of the batches before it.
        const stopped = await train({ "bad": 3 });
        check(stopped.error?.message.includes("Model input"), `the fit's error: ${stopped.error?.message}`);
        same(stopped.predicted, (await train({ "batches": 3, "epochs": 1 })).predicted, "predictions after the batches before the bad one");
    } finally {
        await gw.backend.removeResource(gpu);
    }
});

add("removing the GPU resource during fit() stops it with ResourceLostError", async () => {
    const gpu = await gw.backend.addResource({ "backend": "webgpu" });
    let removed = false;
    await rejects(trainReadme(gpu, {
        "onBatchEnd": async () => {
            if (!removed) {
                removed = true;
                await gw.backend.removeResource(gpu);
            }
        }
    }), (error) => error instanceof gw.errors.ResourceLostError && error.resource === gpu, "fit");
    check(gw.memory().bytes[gpu] === undefined, "GPU memory after removal");
});
