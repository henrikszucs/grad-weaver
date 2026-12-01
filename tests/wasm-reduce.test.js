// The "wasm" backend's reduction kernels (src/backend/wasm/kernels/reduce.js): reduceSum,
// reduceMean, reduceMax and reduceMaxGrad (max pooling's gradient) in WebAssembly SIMD, bit for
// bit the interpreter's results (and so the "js" kernels'), in float32 and float64, in the forms
// the layers make (pooling windows, bias gradients, global pooling, rows) with channels left over
// a block, ties for the largest, NaN, infinities, -0 and empty groups, on one thread and on three.
// Forms they do not take run on the "js" kernels.

import assert from "node:assert/strict";
import { test } from "node:test";
import wasm from "../src/backend/wasm/index.js";
import { windowsOf } from "../src/backend/wasm/kernels/reduce.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { assertSameValues, newGraph } from "./helpers.js";

const random = new Random(31, "wasm-reduce");
const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);
const special = [NaN, Infinity, -Infinity, -0, 0];

// Values with ties (small whole numbers) and, where asked, special values among them.
function numbers(count, specials) {
    return Array.from({ "length": count }, () => {
        const kind = random.below(10);
        if (specials && kind === 0) {
            return special[random.below(special.length)];
        }
        return kind < 4 ? random.below(3) - 1 : random.normal() * 3;
    });
}

const OPS = ["reduceSum", "reduceMean", "reduceMax", "reduceMaxGrad"];

/**
 * The four ops on x of `shape` over `axes`, compared with the interpreter; returns their kernels,
 * sorted.
 */
function compare(device, { dtype, shape, axes, specials = true }) {
    const { graph, ops } = newGraph();
    const x = ops.input("x", shape, dtype);
    const largest = ops.reduceMax(x, axes);
    const gradient = ops.input("gradient", largest.shape, dtype);
    const fetches = [ops.reduceSum(x, axes), ops.reduceMean(x, axes, true), largest, ops.reduceMaxGrad(x, largest, gradient, axes)];
    const feeds = {
        "x": new Tensor(numbers(sizeOf(shape), specials), shape, { dtype }),
        "gradient": new Tensor(numbers(sizeOf(largest.shape), specials), largest.shape, { dtype })
    };
    const expected = run(graph, { feeds, fetches });
    const executable = new Executable(graph, { fetches }, { "backend": "wasm", device });
    const actual = executable.run({ feeds });
    expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `${dtype} [${shape}] over [${axes}], ${OPS[index]}`));
    const kernels = executable.plan().nodes.filter((node) => OPS.includes(node.op)).map((node) => node.kernel).sort();
    [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    return kernels;
}

const FORMS = [
    // Max pooling's windows, [batch, height / 2, 2, width / 2, 2, channels]: channels in blocks
    // of 16, 4 and 1 (or 8, 2 and 1), and windows of 3 by 1.
    { "shape": [3, 4, 2, 5, 2, 7], "axes": [2, 4] },
    { "shape": [2, 3, 2, 2, 2, 37], "axes": [2, 4] },
    { "shape": [2, 2, 3, 3, 1, 16], "axes": [2, 4] },
    // Bias gradients: the leading axes.
    { "shape": [9, 37], "axes": [0] },
    { "shape": [2, 5, 3, 20], "axes": [0, 1, 2] },
    // Global pooling; reduced blocks on both sides of a kept one.
    { "shape": [3, 4, 5, 6], "axes": [1, 2] },
    { "shape": [3, 4, 5, 6], "axes": [0, 2] },
    // Rows: the last axes, one channel.
    { "shape": [5, 7], "axes": [1] },
    { "shape": [3, 4, 9], "axes": [1, 2] },
    { "shape": [4, 5], "axes": null },
    // Axes of size 1 do not count; empty groups; no groups.
    { "shape": [5, 1, 6], "axes": [1] },
    { "shape": [3, 0], "axes": [1] },
    { "shape": [0, 5], "axes": [0] },
    { "shape": [0, 5], "axes": [1] }
];

for (const threads of [1, 3]) {
    test(`reductions on ${threads} thread${threads === 1 ? "" : "s"}: every form, bit for bit`, async () => {
        const device = await wasm.createDevice({ "resource": `wasm-reduce-${threads}`, "options": { threads } });
        for (const dtype of ["float32", "float64"]) {
            for (const form of FORMS) {
                for (const specials of [true, false]) {
                    const kernels = compare(device, { dtype, ...form, specials });
                    assert.deepEqual(kernels, OPS.map((op) => `wasm.${op}.simd`).sort(), `${dtype} [${form.shape}] over [${form.axes}]`);
                }
            }
        }
        device.destroy();
    });
}

test("reductions in forms the kernels do not take run on the \"js\" kernels", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-reduce-other", "options": {} });
    const js = OPS.map((op) => (op === "reduceMaxGrad" ? "js.reduceMaxGrad.groups" : `js.${op}.rows`)).sort();
    // Three reduced blocks; three kept blocks before the channels.
    for (const form of [{ "shape": [2, 3, 2, 3, 2, 3], "axes": [0, 2, 4] }, { "shape": [2, 3, 2, 3, 2, 3, 2], "axes": [1, 3, 5] }]) {
        for (const dtype of ["float32", "float64"]) {
            assert.deepEqual(compare(device, { dtype, ...form }), js);
        }
    }
    // float16 (whose reduceMaxGrad has no kernel: it is its decomposition).
    const kernels = compare(device, { "dtype": "float16", "shape": [2, 4, 3], "axes": [1] });
    assert.ok(kernels.every((kernel) => kernel.startsWith("js.")), kernels.join(", "));
    device.destroy();
});

test("reductions' forms: channels, kept and reduced blocks", () => {
    const block = (size, stride) => ({ size, stride });
    assert.deepEqual(windowsOf([3, 4, 2, 5, 2, 7], [2, 4]), {
        "lanes": 7, "k1": block(3 * 4, 2 * 5 * 2 * 7), "k2": block(5, 2 * 7), "r1": block(2, 5 * 2 * 7), "r2": block(2, 7), "outer": 60, "count": 4
    });
    assert.deepEqual(windowsOf([9, 37], [0]), { "lanes": 37, "k1": block(1, 0), "k2": block(1, 0), "r1": block(9, 37), "r2": block(1, 0), "outer": 1, "count": 9 });
    assert.deepEqual(windowsOf([5, 7], [1]), { "lanes": 1, "k1": block(5, 7), "k2": block(1, 0), "r1": block(7, 1), "r2": block(1, 0), "outer": 5, "count": 7 });
    assert.equal(windowsOf([2, 3, 2, 3, 2, 3], [0, 2, 4]), null);
});

test("reductions on several threads: the workers computing chunks, with channels left over", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-reduce-workers", "options": { "threads": 3 } });
    for (const form of [{ "dtype": "float32", "shape": [16, 16, 2, 16, 2, 37], "axes": [2, 4] }, { "dtype": "float64", "shape": [4096, 69], "axes": [0] }]) {
        // Enough work for the threads (THREAD_WORK), and again until the workers took part.
        const { workerChunks } = device.pool;
        for (let round = 0; round < 50 && device.pool.workerChunks === workerChunks; round++) {
            compare(device, form);
        }
        assert.ok(device.pool.workerChunks > workerChunks, `the workers computed some of [${form.shape}]`);
    }
    device.destroy();
});
