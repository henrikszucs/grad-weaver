// The "wasm" backend's kernels on several threads: the device shares its memory and modules with
// its pool's workers, and its products and convolutions are jobs whose units the threads share,
// each result element computed by one thread in the reference's order. So the results are the
// interpreter's bit for bit, for any number of threads, also where a chunk of a batch of products
// starts in the middle of one (a block of 4 rows must not run into the next product), and where
// the products are of transposes.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { THREAD_WORK } from "../../../src/backend/cpu/threads/run.js";
import wasm from "../../../src/backend/wasm/index.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, newGraph, sizeOf, untilWorkersCompute } from "../../helpers/helpers.js";

// Three threads: an odd number, so that the units do not split evenly.
const device = await wasm.createDevice({ "resource": "wasm-threads", "options": { "threads": 3 } });
const random = new Random(17, "wasm-threads");

// Values with NaN now and then, and infinities at the ends, which skipped taps must not reach.
const numbers = (count) => Array.from({ "length": count }, (_, index) => {
    if (index === 0 || index === count - 1) {
        return index === 0 ? Infinity : -Infinity;
    }
    return random.below(40) === 0 ? NaN : random.normal();
});

// Runs one fetch with the interpreter and on the device, checks it bit for bit, that its kernel
// is `kernel`, and that the workers computed some of it (see untilWorkersCompute()).
function check(graph, fetch, feeds, kernel) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, shape]) => [name, new Tensor(numbers(sizeOf(shape)), shape)]));
    const [expected] = run(graph, { "feeds": tensors, "fetches": [fetch] });
    const executable = new Executable(graph, { "fetches": [fetch] }, { "backend": "wasm", device });
    untilWorkersCompute(device, (round) => {
        const [actual] = executable.run({ "feeds": tensors });
        assertSameValues(actual[VALUES], expected[VALUES], `${kernel}, run ${round}`);
        actual.dispose();
    }, kernel);
    assert.ok(executable.plan().nodes.some((node) => node.kernel === kernel), `${kernel}: ${executable.plan().nodes.map((node) => node.kernel).join(", ")}`);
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

// A product of fewer rows than the threads have work for ran on one thread: its units are runs of
// columns now (cpu/products.js), with the same results.
test("products of few rows on several threads, split by runs of columns: matrices, transposes, dense, a batch", () => {
    // 1 to 3 rows by 517 columns (runs of 8 and some left over), 2100 terms.
    assert.ok(2100 * 517 >= THREAD_WORK);
    const { graph, ops } = newGraph();
    const one = ops.input("one", [1, 2100]);
    const three = ops.input("three", [3, 2100]);
    const b = ops.input("b", [2100, 517]);
    const wt = ops.input("wt", [517, 2100]);
    const bias = ops.input("bias", [517]);
    check(graph, ops.matmul(one, b), { "one": [1, 2100], "b": [2100, 517] }, "wasm.matmul.simd");
    check(graph, ops.matmul(three, ops.transpose(wt)), { "three": [3, 2100], "wt": [517, 2100] }, "wasm.matmulTransposed.simd");
    check(graph, ops.relu(ops.add(ops.matmul(one, b), bias)), { "one": [1, 2100], "b": [2100, 517], "bias": [517] }, "wasm.dense.simd");
    const batch = newGraph();
    check(batch.graph, batch.ops.matmul(batch.ops.input("p", [2, 1, 2100]), batch.ops.input("q", [2, 2100, 517])), { "p": [2, 1, 2100], "q": [2, 2100, 517] }, "wasm.matmul.simd");
});

// A batch of products of transposes (kernels/transposed-products.js): each product starts at an
// address of its own, and a chunk of rows may start in the middle of one.
test("batches of products of transposes on several threads: attention's, split by rows and by runs of columns", () => {
    // Three samples of 2 heads: 6 products of 45 rows; and a decoding step's: 1 row for each of 5 heads.
    for (const [batch, steps, positions, heads, size] of [[3, 45, 83, 2, 97], [1, 1, 517, 5, 420]]) {
        assert.ok(batch * heads * steps * positions * size >= THREAD_WORK);
        const { graph, ops } = newGraph();
        const q = ops.input("q", [batch, steps, heads, size]);
        const k = ops.input("k", [batch, positions, heads, size]);
        const weights = ops.input("weights", [batch, heads, steps, positions]);
        check(graph, ops.matmul(ops.transpose(q, [0, 2, 1, 3]), ops.transpose(k, [0, 2, 3, 1])), { "q": q.shape, "k": k.shape }, "wasm.matmulTransposed.simd");
        check(graph, ops.matmul(weights, ops.transpose(k, [0, 2, 1, 3])), { "weights": weights.shape, "k": k.shape }, "wasm.matmulTransposed.simd");
    }
});

test("convolutions and their gradients on several threads, with strides and borders", () => {
    // Dilated and padded too: [strides, padding, dilations, groups, pads].
    for (const settings of [[[1, 1], "same"], [[2, 1], "valid"], [[1, 1], "valid", [2, 3], 1, [2, 2, 1, 5]]]) {
        const { graph, ops } = newGraph();
        // At least THREAD_WORK multiply-adds for each op, with the strides too.
        const x = ops.input("x", [6, 25, 23, 9]);
        const kernel = ops.input("kernel", [3, 3, 9, 13]);
        const bias = ops.input("bias", [13]);
        const outShape = ops.conv2d(x, kernel, ...settings).shape;
        const gradient = ops.input("gradient", outShape);
        assert.ok(sizeOf(outShape) * 3 * 3 * 9 >= THREAD_WORK);
        const feeds = { "x": [6, 25, 23, 9], "kernel": [3, 3, 9, 13], "bias": [13], "gradient": outShape };
        const only = (...names) => Object.fromEntries(names.map((name) => [name, feeds[name]]));
        check(graph, ops.conv2d(x, kernel, ...settings), only("x", "kernel"), "wasm.conv2d.simd");
        check(graph, ops.relu(ops.add(ops.conv2d(x, kernel, ...settings), bias)), only("x", "kernel", "bias"), "wasm.conv2dBias.simd");
        check(graph, ops.conv2dTranspose(gradient, kernel, [25, 23], ...settings), only("gradient", "kernel"), "wasm.conv2dTranspose.simd");
        check(graph, ops.conv2dKernelGradient(x, gradient, [3, 3], ...settings), only("x", "gradient"), "wasm.conv2dKernelGradient.simd");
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
    untilWorkersCompute(other, () => executable.run({ "feeds": { a, b } }).forEach((tensor) => tensor.dispose()));
    executable.dispose();
    other.destroy();
    assert.equal(other.alive, false);
    assert.equal(other.pool, null);
    assert.throws(() => other.instanceKey(null), gw.errors.ResourceLostError);
});
