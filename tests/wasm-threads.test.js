// The "wasm" backend's kernels on several threads: the device shares its memory and modules with
// its pool's workers, and its products and convolutions are jobs whose units the threads share,
// each result element computed by one thread in the reference's order. So the results are the
// interpreter's bit for bit, for any number of threads, also where a chunk of a batch of products
// starts in the middle of one (a block of 4 rows must not run into the next product).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import { THREAD_WORK } from "../src/backend/js/threads/run.js";
import wasm from "../src/backend/wasm/index.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { assertSameValues, newGraph } from "./helpers.js";

// Three threads: an odd number, so that the units do not split evenly.
const device = await wasm.createDevice({ "resource": "wasm-threads", "options": { "threads": 3 } });
const random = new Random(17, "wasm-threads");
const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);

// Values with NaN now and then, and infinities at the ends, which skipped taps must not reach.
const numbers = (count) => Array.from({ "length": count }, (_, index) => {
    if (index === 0 || index === count - 1) {
        return index === 0 ? Infinity : -Infinity;
    }
    return random.below(40) === 0 ? NaN : random.normal();
});

// Runs one fetch with the interpreter and on the device, checks it bit for bit, that its kernel
// is `kernel`, and that the workers computed some of it. Whether a worker takes a chunk before the
// calling thread has taken them all depends on how busy the machine is (the test runner runs
// files side by side), so the step runs again, up to 50 times, until one has.
function check(graph, fetch, feeds, kernel) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, shape]) => [name, new Tensor(numbers(sizeOf(shape)), shape)]));
    const [expected] = run(graph, { "feeds": tensors, "fetches": [fetch] });
    const executable = new Executable(graph, { "fetches": [fetch] }, { "backend": "wasm", device });
    const { jobs, workerChunks } = device.pool;
    for (let round = 0; round < 50 && device.pool.workerChunks === workerChunks; round++) {
        const [actual] = executable.run({ "feeds": tensors });
        assertSameValues(actual[VALUES], expected[VALUES], `${kernel}, run ${round}`);
        actual.dispose();
    }
    assert.ok(executable.plan().nodes.some((node) => node.kernel === kernel), `${kernel}: ${executable.plan().nodes.map((node) => node.kernel).join(", ")}`);
    assert.ok(device.pool.jobs > jobs, `${kernel}: the threads ran`);
    assert.ok(device.pool.workerChunks > workerChunks, `${kernel}: the workers computed some of it`);
    [expected, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    executable.dispose();
}

test("products on several threads: matrices, transposes read in place, dense, and a batch whose chunks split its products", () => {
    // 130 rows (not a multiple of 4) by 41 columns (5 blocks of 8 and one left over), 300 terms.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [130, 300]);
    const w = ops.input("w", [300, 41]);
    const xt = ops.input("xt", [300, 130]);
    const wt = ops.input("wt", [41, 300]);
    const bias = ops.input("bias", [41]);
    assert.ok(130 * 300 * 41 >= THREAD_WORK);
    check(graph, ops.matmul(x, w), { "x": [130, 300], "w": [300, 41] }, "wasm.matmul.simd");
    check(graph, ops.matmul(ops.transpose(xt), w), { "xt": [300, 130], "w": [300, 41] }, "wasm.matmulTransposed.simd");
    check(graph, ops.matmul(x, ops.transpose(wt)), { "x": [130, 300], "wt": [41, 300] }, "wasm.matmulTransposed.simd");
    check(graph, ops.relu(ops.add(ops.matmul(x, w), bias)), { "x": [130, 300], "w": [300, 41], "bias": [41] }, "wasm.dense.simd");
    // Three products of 45 rows: chunks of 12 rows start at row 36 of the first, row 3 of the second, ...
    const batch = newGraph();
    const a = batch.ops.input("a", [3, 45, 97]);
    const b = batch.ops.input("b", [3, 97, 83]);
    assert.ok(3 * 45 * 97 * 83 >= THREAD_WORK);
    check(batch.graph, batch.ops.matmul(a, b), { "a": [3, 45, 97], "b": [3, 97, 83] }, "wasm.matmul.simd");
});

test("convolutions and their gradients on several threads, with strides and borders", () => {
    for (const [strides, padding] of [[[1, 1], "same"], [[2, 1], "valid"]]) {
        const { graph, ops } = newGraph();
        // At least THREAD_WORK multiply-adds for each op, with the strides too.
        const x = ops.input("x", [6, 25, 23, 9]);
        const kernel = ops.input("kernel", [3, 3, 9, 13]);
        const bias = ops.input("bias", [13]);
        const outShape = ops.conv2d(x, kernel, strides, padding).shape;
        const gradient = ops.input("gradient", outShape);
        assert.ok(sizeOf(outShape) * 3 * 3 * 9 >= THREAD_WORK);
        const feeds = { "x": [6, 25, 23, 9], "kernel": [3, 3, 9, 13], "bias": [13], "gradient": outShape };
        const only = (...names) => Object.fromEntries(names.map((name) => [name, feeds[name]]));
        check(graph, ops.conv2d(x, kernel, strides, padding), only("x", "kernel"), "wasm.conv2d.simd");
        check(graph, ops.relu(ops.add(ops.conv2d(x, kernel, strides, padding), bias)), only("x", "kernel", "bias"), "wasm.conv2dBias.simd");
        check(graph, ops.conv2dTranspose(gradient, kernel, [25, 23], strides, padding), only("gradient", "kernel"), "wasm.conv2dTranspose.simd");
        check(graph, ops.conv2dKernelGradient(x, gradient, [3, 3], strides, padding), only("x", "gradient"), "wasm.conv2dKernelGradient.simd");
    }
});

test("a network trains on \"wasm\" on 1, 2 and 3 threads exactly as on \"js\"", async () => {
    const train = async (backend, threads) => {
        const resource = await gw.backend.addResource({ backend, "options": { threads } });
        const input = new gw.layers.Input({ "shape": [16, 16, 3] });
        const conv = new gw.layers.Conv2D({ "filters": 16, "kernelSize": 3, "padding": "same", "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const pooled = new gw.layers.MaxPooling2D().connect(conv);
        const hidden = new gw.layers.Dense({ "units": 64, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(new gw.layers.Flatten().connect(pooled));
        const output = new gw.layers.Dense({ "units": 3, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input], "outputs": [output], "resources": [resource],
            "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam()
        });
        const dataset = new gw.data.Dataset(async (i) => ({
            "x": new gw.data.Tensor(Array.from({ "length": 768 }, (_, j) => Math.sin(i * 0.37 + j)), [16, 16, 3]),
            "y": new gw.data.Tensor([0, 1, 2].map((j) => (i % 3 === j ? 1 : 0)), [3])
        }), { "batch": 30 });
        dataset.add(...Array.from({ "length": 70 }, (_, i) => i));
        const logs = await model.fit(dataset, { "epochs": 2 });
        model.dispose();
        await gw.backend.removeResource(resource);
        return logs.map((log) => log.losses.train[0]);
    };
    const expected = await train("js", 1);
    for (const threads of [1, 2, 3]) {
        assert.deepEqual(await train("wasm", threads), expected, `${threads} threads`);
    }
});

test("removing a device with threads ends its workers and forgets its instances", async () => {
    const other = await wasm.createDevice({ "resource": "wasm-threads-short", "options": { "threads": 2 } });
    const { graph, ops } = newGraph();
    const fetch = ops.matmul(ops.input("a", [128, 128]), ops.input("b", [128, 128]));
    const executable = new Executable(graph, { "fetches": [fetch] }, { "backend": "wasm", "device": other });
    using a = new Tensor(numbers(128 * 128), [128, 128]);
    using b = new Tensor(numbers(128 * 128), [128, 128]);
    // The workers have instances of the product's module once one has computed a chunk. On its
    // first job a worker also gets the module and instantiates it, and the calling thread can
    // finish the product first (more so on a busy machine), so the step runs again until one has.
    assert.ok(128 * 128 * 128 >= THREAD_WORK);
    for (let round = 0; round < 50 && other.pool.workerChunks === 0; round++) {
        executable.run({ "feeds": { a, b } }).forEach((tensor) => tensor.dispose());
    }
    assert.ok(other.pool.jobs > 0, "the threads ran");
    assert.ok(other.pool.workerChunks > 0, "the workers computed some of it");
    executable.dispose();
    other.destroy();
    assert.equal(other.alive, false);
    assert.equal(other.pool, null);
    assert.throws(() => other.instanceKey(null), gw.errors.ResourceLostError);
});
