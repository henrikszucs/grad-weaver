// The CPU backend on several threads: the option that sets their number; results bit for bit
// those of the interpreter (every result element is computed by one thread, in the reference's
// order) for the work that the threads share: products, convolutions, reductions, max pooling,
// normalization, attention and fused element-wise work; training the same on any number of
// threads; and a worker's failure reaching the calling thread.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import "../../../src/backend/js/index.js";
import { defineJob } from "../../../src/backend/cpu/threads/jobs.js";
import { THREAD_WORK } from "../../../src/backend/cpu/threads/run.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, CPU, GENERATED, newGraph, sizeOf, untilWorkersCompute } from "../../helpers/helpers.js";

const { Dataset } = gw.data;
const { Input, Conv2D, Flatten, Dense } = gw.layers;
const { HeNormal } = gw.initializers;

// Three threads: an odd number, so that the units do not split evenly.
const device = await CPU.module.createDevice({ "resource": "threads-test", "options": { "threads": 3 } });

// Runs the fetches with the interpreter and on the device, and checks every result bit for bit,
// and that the device's workers computed some of them (see untilWorkersCompute()).
function runBoth(graph, fetches, feeds) {
    const tensors = Object.fromEntries(Object.entries(feeds).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, { dtype })]));
    const expected = run(graph, { "feeds": tensors, fetches });
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    untilWorkersCompute(device, (round) => {
        const actual = executable.run({ "feeds": tensors });
        actual.forEach((tensor, index) => assertSameValues(tensor[VALUES], expected[index][VALUES], `fetch ${index}, run ${round}`));
        actual.forEach((tensor) => tensor.dispose());
    });
    [...expected, ...Object.values(tensors)].forEach((tensor) => tensor.dispose());
    executable.dispose();
}

const random = new Random(15, "threads");
// NaN now and then, and infinities at the ends, which skipped taps must not reach.
const numbers = (count) => Array.from({ "length": count }, (_, index) => {
    if (index === 0 || index === count - 1) {
        return index === 0 ? Infinity : -Infinity;
    }
    return random.below(25) === 0 ? NaN : random.normal() * 10;
});

test("the threads option: a whole number of at least 1, which listResources() shows", async () => {
    const id = await gw.backend.addResource({ "backend": "js", "options": { "threads": 2 } });
    assert.equal(gw.backend.listResources().find((resource) => resource.id === id).threads, 2);
    await gw.backend.removeResource(id);
    const single = await gw.backend.addResource({ "backend": "js" });
    assert.equal(gw.backend.listResources().find((resource) => resource.id === single).threads, 1);
    await gw.backend.removeResource(single);
    for (const threads of [0, -2, 1.5, "4", Infinity]) {
        await assert.rejects(gw.backend.addResource({ "backend": "js", "options": { threads } }), /"threads" option of the "js" backend must be a whole number of at least 1/);
    }
});

test("products on several threads are bit for bit the interpreter's", () => {
    // Each product is above the work that threads take; rows and columns leave blocks over.
    assert.ok(66 * 130 * 125 >= THREAD_WORK && 4 * 33 * 64 * 125 >= THREAD_WORK);
    for (const dtype of ["float32", "float64"]) {
        const { graph, ops } = newGraph();
        const a = ops.input("a", [66, 130], dtype);
        const b = ops.input("b", [130, 125], dtype);
        const w = ops.input("w", [125, 130], dtype);
        const g = ops.input("g", [66, 125], dtype);
        const bias = ops.input("bias", [125], dtype);
        const p = ops.input("p", [4, 33, 64], dtype);
        const q = ops.input("q", [4, 64, 125], dtype);
        const sequence = ops.input("sequence", [3, 22, 130], dtype);
        const fetches = [
            ops.matmul(a, b),
            ops.matmul(a, ops.transpose(w)),            // the right operand transposed
            ops.matmul(ops.transpose(a), g),            // the left operand transposed
            ops.relu(ops.add(ops.matmul(a, b), bias)),  // a Dense layer
            ops.matmul(p, q),                           // a batch of products
            ops.matmul(sequence, ops.transpose(w))      // a sequence's rows
        ];
        const feeds = { a, b, w, g, bias, p, q, sequence };
        runBoth(graph, fetches, Object.fromEntries(Object.entries(feeds).map(([name, value]) => [name, [numbers(sizeOf(value.shape)), value.shape, dtype]])));
    }
});

// A product of fewer rows than the threads have work for (a prediction of one sample) ran on one
// thread; its units are runs of columns now (cpu/products.js), each element still summed by one
// call in order, so the results stay the interpreter's.
test("products of few rows on several threads, split by runs of columns, are bit for bit the interpreter's", () => {
    // 1 to 3 rows by 517 columns (runs of 8 and some left over), above the work threads take.
    assert.ok(2100 * 517 >= THREAD_WORK);
    for (const dtype of ["float32", "float64"]) {
        const { graph, ops } = newGraph();
        const one = ops.input("one", [1, 2100], dtype);
        const three = ops.input("three", [3, 2100], dtype);
        const b = ops.input("b", [2100, 517], dtype);
        const w = ops.input("w", [517, 2100], dtype);
        const bias = ops.input("bias", [517], dtype);
        const p = ops.input("p", [2, 1, 2100], dtype);
        const q = ops.input("q", [2, 2100, 517], dtype);
        const fetches = [
            ops.matmul(one, b),
            ops.matmul(three, ops.transpose(w)),        // the right operand transposed
            ops.relu(ops.add(ops.matmul(one, b), bias)), // a Dense layer: the bias of each run's columns
            ops.matmul(p, q)                            // a batch of products of one row
        ];
        const feeds = { one, three, b, w, bias, p, q };
        runBoth(graph, fetches, Object.fromEntries(Object.entries(feeds).map(([name, value]) => [name, [numbers(sizeOf(value.shape)), value.shape, dtype]])));
    }
});

test("convolutions on several threads are bit for bit the interpreter's: borders, strides, both paddings, dilations and pads", () => {
    for (const dtype of ["float32", "float64"]) {
        for (const [batch, height, width, kernelHeight, kernelWidth, inChannels, outChannels, ...settings] of [
            [4, 16, 17, 3, 3, 8, 16, [1, 1], "same"], [16, 16, 15, 3, 2, 12, 16, [2, 2], "same"], [6, 17, 16, 5, 5, 8, 12, [1, 2], "valid"],
            [4, 16, 17, 3, 3, 8, 16, [1, 1], "valid", [2, 3], 1, [3, 1, 2, 4]]
        ]) {
            const { graph, ops } = newGraph();
            const xShape = [batch, height, width, inChannels];
            const kernelShape = [kernelHeight, kernelWidth, inChannels, outChannels];
            const x = ops.input("x", xShape, dtype);
            const kernel = ops.input("kernel", kernelShape, dtype);
            const result = ops.conv2d(x, kernel, ...settings);
            // Every op below has more work than threads take.
            assert.ok(sizeOf(result.shape) * kernelHeight * kernelWidth * inChannels >= THREAD_WORK);
            const gradient = ops.input("gradient", result.shape, dtype);
            const fetches = [
                result,
                ops.relu(ops.add(ops.conv2d(x, kernel, ...settings), ops.input("bias", [outChannels], dtype))),
                ops.conv2dTranspose(gradient, kernel, [height, width], ...settings),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], ...settings)
            ];
            runBoth(graph, fetches, {
                "x": [numbers(sizeOf(xShape)), xShape, dtype],
                "kernel": [numbers(sizeOf(kernelShape)), kernelShape, dtype],
                "bias": [numbers(outChannels), [outChannels], dtype],
                "gradient": [numbers(sizeOf(result.shape)), result.shape, dtype]
            });
        }
    }
});

test("depthwise and grouped convolutions on several threads are bit for bit the interpreter's", () => {
    // [batch, height, width, kernel height and width, in and out channels, strides, padding,
    // dilations, groups, pads]: depthwise of one output a channel, and of two (wider than a block
    // of the kernel gradient's units); groups of 4 channels, dilated and padded.
    for (const dtype of ["float32", "float64"]) {
        for (const [batch, height, width, kernelHeight, kernelWidth, inChannels, outChannels, ...settings] of [
            [8, 32, 32, 3, 3, 64, 64, [1, 1], "same", [1, 1], 64, null],
            [8, 33, 30, 3, 3, 32, 64, [2, 2], "same", [1, 1], 32, null],
            [4, 24, 24, 3, 3, 16, 32, [1, 1], "valid", [2, 2], 4, [1, 0, 2, 1]]
        ]) {
            const { graph, ops } = newGraph();
            const groups = settings[3];
            const xShape = [batch, height, width, inChannels];
            const kernelShape = [kernelHeight, kernelWidth, inChannels / groups, outChannels];
            const x = ops.input("x", xShape, dtype);
            const kernel = ops.input("kernel", kernelShape, dtype);
            const result = ops.conv2d(x, kernel, ...settings);
            // Every op below has more work than threads take.
            assert.ok(sizeOf(result.shape) * kernelHeight * kernelWidth * (inChannels / groups) >= THREAD_WORK);
            const gradient = ops.input("gradient", result.shape, dtype);
            const fetches = [
                result,
                ops.relu(ops.add(ops.conv2d(x, kernel, ...settings), ops.input("bias", [outChannels], dtype))),
                ops.conv2dTranspose(gradient, kernel, [height, width], ...settings),
                ops.conv2dKernelGradient(x, gradient, [kernelHeight, kernelWidth], ...settings)
            ];
            runBoth(graph, fetches, {
                "x": [numbers(sizeOf(xShape)), xShape, dtype],
                "kernel": [numbers(sizeOf(kernelShape)), kernelShape, dtype],
                "bias": [numbers(outChannels), [outChannels], dtype],
                "gradient": [numbers(sizeOf(result.shape)), result.shape, dtype]
            });
        }
    }
});

test("convolutions of volumes on several threads are bit for bit the interpreter's", () => {
    // Each depth tap's 2-D op has more work than threads take: its depths are images in the batch.
    for (const dtype of ["float32", "float64"]) {
        const settings = [[2, 1, 1], "same", [1, 1, 2], 2, null];
        const { graph, ops } = newGraph();
        const xShape = [2, 8, 16, 16, 16];
        const kernelShape = [3, 3, 3, 8, 16];
        const x = ops.input("x", xShape, dtype);
        const kernel = ops.input("kernel", kernelShape, dtype);
        const result = ops.conv3d(x, kernel, ...settings);
        const gradient = ops.input("gradient", result.shape, dtype);
        const fetches = [result, ops.conv3dTranspose(gradient, kernel, xShape.slice(1, 4), ...settings), ops.conv3dKernelGradient(x, gradient, kernelShape.slice(0, 3), ...settings)];
        runBoth(graph, fetches, {
            "x": [numbers(sizeOf(xShape)), xShape, dtype],
            "kernel": [numbers(sizeOf(kernelShape)), kernelShape, dtype],
            "gradient": [numbers(sizeOf(result.shape)), result.shape, dtype]
        });
    }
});

test("pooling on several threads is bit for bit the interpreter's", () => {
    // Windows that overlap, with padding: 2^18 elements, enough work for the threads.
    for (const dtype of ["float32", "int32"]) {
        const { graph, ops } = newGraph();
        const xShape = [16, 32, 32, 16];
        const x = ops.input("x", xShape, dtype);
        const fetches = [ops.maxPool(x, [3, 3], [2, 2], "same"), ops.avgPool(x, [3, 3], [2, 2], "same"), ops.avgPool(x, [2, 2])];
        runBoth(graph, fetches, { "x": [numbers(sizeOf(xShape)).map((value) => (dtype === "int32" ? Math.round(value * 100) : value)), xShape, dtype] });
    }
});

test("resampling on several threads is bit for bit the interpreter's", () => {
    // Images of 2^17 elements scaled along each axis, up and down, and transposed.
    const { graph, ops } = newGraph();
    const xShape = [8, 32, 64, 8];
    const x = ops.input("x", xShape);
    const fetches = [ops.resize(x, [17, 128], "lanczos3"), ops.resample(x, 2, 24, "area"), ops.resample(x, 1, 64, "cubic", true, true), ops.resample(x, 2, 7, "nearest")];
    runBoth(graph, fetches, { "x": [numbers(sizeOf(xShape)), xShape, "float32"] });
});

test("a model trains the same on one thread and on four", async () => {
    const samples = Array.from({ "length": 64 }, () => ({
        "x": Array.from({ "length": 16 * 16 * 3 }, () => random.normal()),
        "y": random.below(10)
    }));
    const train = async (threads) => {
        const resource = await gw.backend.addResource({ "backend": "js", "options": { threads } });
        const input = new Input({ "shape": [16, 16, 3] });
        const conv = new Conv2D({ "filters": 16, "kernelSize": 3, "padding": "same", "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
        const hidden = new Dense({ "units": 32, "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(new Flatten().connect(conv));
        const output = new Dense({ "units": 10, "kernelInitializer": new HeNormal({ "seed": 3 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new Dataset(async ({ x, y }) => ({
            "x": new Tensor(x, [16, 16, 3]),
            "y": new Tensor(Array.from({ "length": 10 }, (_, k) => (k === y ? 1 : 0)), [10])
        }), { "batch": 32 });
        dataset.add(...samples);
        const logs = await model.fit(dataset, { "epochs": 2 });
        using probe = new Tensor(samples.slice(0, 8).flatMap((sample) => sample.x), [8, 16, 16, 3]);
        const prediction = await model.predict(probe);
        const values = await prediction.data();
        prediction.dispose();
        model.dispose();
        await gw.backend.removeResource(resource);
        return { "losses": logs.map((log) => log.losses.train), values };
    };
    const one = await train(1);
    const four = await train(4);
    assert.deepEqual(four.losses, one.losses);
    assertSameValues(four.values, one.values, "predictions");
});

test("reductions, max pooling and normalization on several threads are bit for bit the interpreter's", () => {
    // Values that tie often, with NaN and signed zeros among them, for the largest of each window.
    const ties = (count) => Array.from({ "length": count }, () => [3, 3, 1, -0, 0, 2, NaN, 5][random.below(8)]);
    for (const dtype of ["float32", "float64"]) {
        const { graph, ops } = newGraph();
        // 2^18 elements: enough work for the threads in every kernel below.
        const x = ops.input("x", [64, 64, 64], dtype);
        const g = ops.input("g", [64, 64, 64], dtype);
        const scale = ops.input("scale", [64], dtype);
        const offset = ops.input("offset", [64, 64], dtype);
        const windows = ops.input("windows", [64, 8, 2, 8, 2, 16], dtype);
        const counts = ops.input("counts", [64, 64, 64], "int32");
        const pooled = ops.reduceMax(windows, [2, 4]);
        const statistics = [ops.reduceMean(x, [2], true), ops.variance(x, [2], true)];
        const fetches = [
            ops.reduceSum(x, [0, 1]),                              // the leading axes: columns
            ops.reduceSum(x, [0]),
            ops.reduceMean(x, [2]),                                // later axes: slices
            ops.reduceMax(x, [1]),
            ops.reduceSum(counts, [0, 1]),                         // int32, which wraps
            ops.reduceSum(counts, [2]),
            pooled,                                                // max pooling's windows
            ops.reduceMaxGrad(windows, pooled, ops.mul(pooled, 0.5), [2, 4]),
            ...statistics,                                         // layer normalization
            ops.normalize(x, scale, offset, [2], 1e-5),
            ops.normalizeGrad(x, scale, g, ...statistics, [2], 1e-3),
            ops.variance(x, [0])                                   // over the first axis: one thread
        ];
        runBoth(graph, fetches, {
            "x": [numbers(2 ** 18), [64, 64, 64], dtype],
            "g": [numbers(2 ** 18), [64, 64, 64], dtype],
            "scale": [numbers(64), [64], dtype],
            "offset": [numbers(4096), [64, 64], dtype],
            "windows": [ties(2 ** 18), [64, 8, 2, 8, 2, 16], dtype],
            "counts": [Array.from({ "length": 2 ** 18 }, () => random.below(2 ** 32) - 2 ** 31), [64, 64, 64], "int32"]
        });
    }
});

test("attention and its gradient on several threads are bit for bit the interpreter's", () => {
    for (const dtype of ["float32", "float64"]) {
        for (const causal of [false, true]) {
            const { graph, ops } = newGraph();
            // 8 samples of 4 heads, 32 steps and positions, 16 numbers a head: 2^20 multiply-adds.
            const shape = [8, 32, 4, 16];
            const [q, k, v, g] = ["q", "k", "v", "g"].map((name) => ops.input(name, shape, dtype));
            // A padding mask that hides the last positions of some samples.
            const allowed = ops.input("mask", [8, 1, 1, 32], "bool");
            const output = ops.attention(q, k, v, allowed, causal);
            const fetches = [output, ops.attentionGrad(q, k, v, allowed, output, g, causal)];
            const mask = Array.from({ "length": 8 * 32 }, (_, index) => (index % 32 < 32 - (Math.floor(index / 32) % 3) * 5 ? 1 : 0));
            runBoth(graph, fetches, {
                ...Object.fromEntries(["q", "k", "v", "g"].map((name) => [name, [Array.from({ "length": 8 * 32 * 4 * 16 }, () => random.normal()), shape, dtype]])),
                "mask": [mask, [8, 1, 1, 32], "bool"]
            });
        }
    }
});

test("fused element-wise work on several threads is bit for bit the interpreter's: broadcasts, scalars, two results", () => {
    // [1024, 256] elements by 8 ops: more than THREAD_WORK, in one group with a broadcast bias (an
    // index map), a scalar, tanh and exp (the engine's own, on every thread) and two results. The
    // group reads what the step computed (a transpose, a sum), which is on shared memory on every
    // CPU backend: "js" keeps what it is fed elsewhere, which its threads would have to copy.
    const { graph, ops } = newGraph();
    const x = ops.transpose(ops.input("x", [256, 1024]));
    const bias = ops.reduceSum(ops.input("biases", [2, 256]), [0]);
    const scale = ops.input("scale", []);
    const shifted = ops.add(ops.mul(x, scale), bias);
    const activated = ops.tanh(shifted);
    const fetches = [activated, ops.select(ops.greater(shifted, 0), ops.exp(ops.neg(activated)), ops.mul(activated, 0.5))];
    assert.ok(256 * 1024 * 8 >= THREAD_WORK);
    runBoth(graph, fetches, {
        "x": [numbers(256 * 1024), [256, 1024], "float32"],
        "biases": [numbers(512), [2, 256], "float32"],
        "scale": [[0.75], [], "float32"]
    });
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    assert.ok(executable.plan().nodes.some((node) => node.kernel === GENERATED && node.op.includes("tanh")));
    executable.dispose();
});

test("a worker's failure reaches the calling thread with its message", () => {
    // A kind of job that only this thread knows: every worker fails as it looks it up. Its chunks
    // take this thread a while, so that the workers come to the job before it is done (a job
    // does not wait for a worker that has not come to it), and after the failure it takes no more.
    const busy = () => {
        for (const until = Date.now() + 20; Date.now() < until;);
    };
    defineJob("test.callingThreadOnly", { "units": () => 64, "work": () => 1, "run": busy });
    assert.throws(() => device.pool.run("test.callingThreadOnly", {}, new Float32Array(1)),
        (error) => error.message.startsWith(`A thread of the "${CPU.name}" backend failed in a test.callingThreadOnly job: TypeError`));
});
