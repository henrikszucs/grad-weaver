// Steps on a CPU device whose threads are waited for asynchronously (src/backend/cpu/threads/pool.js),
// as a browser page's main thread waits for them: the workers compute every job that is shared,
// the calling thread is free meanwhile, and a step returns a Promise. Node.js may block, so these
// tests make the pools wait asynchronously with setWaiting(). They run on the tests' CPU backend
// ("js", or "wasm" under npm run test:wasm).

import assert from "node:assert/strict";
import { execFile as execFileCallback } from "node:child_process";
import { test } from "node:test";
import { promisify } from "node:util";
import gw from "../../../src/index.js";
import { setWaiting } from "../../../src/backend/cpu/threads/start.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues, CPU, newGraph, sizeOf } from "../../helpers/helpers.js";

const execFile = promisify(execFileCallback);
const random = new Random(37, "threads-async");
const numbers = (count) => Array.from({ "length": count }, (_, index) => (index === 5 ? NaN : random.normal()));

// A device of three computing threads whose pool waits asynchronously.
async function asynchronousDevice(resource) {
    setWaiting("async");
    try {
        return await CPU.module.createDevice({ resource, "options": { "threads": 3 } });
    } finally {
        setWaiting(null);
    }
}

// Work of every kind that the threads share, each above the threads' threshold: a product, a
// convolution, a Dense layer's fused add, layer normalization, max pooling, attention.
function sharedWork() {
    const { graph, ops } = newGraph();
    const shapes = {
        "a": [256, 300], "b": [300, 160], "x": [4, 16, 16, 8], "kernel": [3, 3, 8, 16],
        "rows": [64, 64, 64], "scale": [64], "windows": [16, 16, 2, 16, 2, 32],
        "q": [4, 64, 4, 16], "k": [4, 64, 4, 16], "v": [4, 64, 4, 16], "w": [64, 4096]
    };
    const inputs = Object.fromEntries(Object.entries(shapes).map(([name, shape]) => [name, ops.input(name, shape)]));
    const product = ops.matmul(inputs.a, inputs.b);
    const fetches = [
        product,
        ops.conv2d(inputs.x, inputs.kernel, [1, 1], "same"),
        ops.add(ops.matmul(ops.slice(product, 1, 0, 64), inputs.w), 1),
        ops.normalize(inputs.rows, inputs.scale, inputs.scale, [2]),
        ops.reduceMax(inputs.windows, [2, 4]),
        ops.attention(inputs.q, inputs.k, inputs.v, null, true)
    ];
    const feeds = Object.fromEntries(Object.entries(shapes).map(([name, shape]) => [name, new Tensor(numbers(sizeOf(shape)), shape)]));
    return { graph, fetches, feeds };
}

test("a step returns a Promise, its results bit for bit the interpreter's, and the calling thread is free meanwhile", async () => {
    const device = await asynchronousDevice("async-steps");
    assert.equal(device.asynchronous, true);
    // As many computing threads as asked for, all of them workers.
    assert.equal(device.threads, 3);
    assert.equal(device.slots, 4);
    const { graph, fetches, feeds } = sharedWork();
    const expected = run(graph, { feeds, fetches });
    const executable = new Executable(graph, { fetches }, { "backend": CPU.name, device });
    const events = [];
    setImmediate(() => events.push("other work"));
    const running = executable.run({ feeds });
    assert.ok(running instanceof Promise);
    const actual = await running;
    events.push("step done");
    // Other work ran while the workers computed.
    assert.deepEqual(events, ["other work", "step done"]);
    expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `fetch ${index}`));
    assert.ok(device.pool.jobs >= fetches.length, "the threads ran");
    [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    device.destroy();
});

test("runs that overlap take turns, and each gets its own results", async () => {
    const device = await asynchronousDevice("async-turns");
    const { graph, ops } = newGraph();
    const fetch = ops.matmul(ops.input("a", [256, 300]), ops.input("b", [300, 160]));
    const executable = new Executable(graph, { "fetches": [fetch] }, { "backend": CPU.name, device });
    const feeds = [0, 1, 2].map(() => ({ "a": new Tensor(numbers(256 * 300), [256, 300]), "b": new Tensor(numbers(300 * 160), [300, 160]) }));
    // Three runs of one plan, none awaited before the next starts.
    const results = await Promise.all(feeds.map((fed) => executable.run({ "feeds": fed })));
    feeds.forEach((fed, index) => {
        const [expected] = run(graph, { "feeds": fed, "fetches": [fetch] });
        assertSameValues(results[index][0][VALUES], expected[VALUES], `run ${index}`);
        expected.dispose();
    });
    [...results.flat(), ...feeds.flatMap(Object.values)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    device.destroy();
});

test("removing the device while a step waits for its threads fails the step with ResourceLostError", async () => {
    const device = await asynchronousDevice("async-removed");
    const { graph, ops } = newGraph();
    const fetch = ops.matmul(ops.input("a", [512, 512]), ops.input("b", [512, 512]));
    const executable = new Executable(graph, { "fetches": [fetch] }, { "backend": CPU.name, device });
    using a = new Tensor(numbers(512 * 512), [512, 512]);
    using b = new Tensor(numbers(512 * 512), [512, 512]);
    // Prepared once, so that the next run goes straight to its product.
    (await executable.run({ "feeds": { a, b } })).forEach((tensor) => tensor.dispose());
    const { jobs } = device.pool;
    const running = executable.run({ "feeds": { a, b } });
    // Its turn comes after a Promise resolves; the device is removed once the product is posted.
    for (let tick = 0; tick < 100 && device.pool.jobs === jobs; tick++) {
        await Promise.resolve();
    }
    assert.ok(device.pool.jobs > jobs, "the product was posted to the threads");
    device.destroy();
    await assert.rejects(running, gw.errors.ResourceLostError);
});

test("a model trains on asynchronous threads exactly as on one thread", async () => {
    const samples = Array.from({ "length": 64 }, () => ({ "x": numbers(16 * 16 * 3), "y": random.below(10) }));
    const train = async (threads, waiting) => {
        setWaiting(waiting);
        let resource;
        try {
            resource = await gw.backend.addResource({ "backend": CPU.name, "options": { threads } });
        } finally {
            setWaiting(null);
        }
        const { Input, Conv2D, MaxPooling2D, LayerNormalization, Flatten, Dense } = gw.layers;
        const { HeNormal } = gw.initializers;
        const input = new Input({ "shape": [16, 16, 3] });
        const conv = new Conv2D({ "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
        const pooled = new LayerNormalization().connect(new MaxPooling2D().connect(conv));
        const hidden = new Dense({ "units": 64, "activation": "relu", "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(new Flatten().connect(pooled));
        const output = new Dense({ "units": 10, "kernelInitializer": new HeNormal({ "seed": 3 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input], "outputs": [output], "resources": [resource],
            "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
        });
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({
            "x": new Tensor(x, [16, 16, 3]),
            "y": new Tensor(Array.from({ "length": 10 }, (_, k) => (k === y ? 1 : 0)), [10])
        }), { "batch": 32 });
        dataset.add(...samples);
        const logs = await model.fit(dataset, { "epochs": 2 });
        model.dispose();
        await gw.backend.removeResource(resource);
        return logs.map((log) => log.losses.train);
    };
    const one = await train(1, null);
    assert.deepEqual(await train(3, "async"), one);
});

test("a Node.js process stays alive while a step waits for its threads", async () => {
    // Workers that are idle do not keep a process alive, and a pending Atomics.waitAsync does not
    // either: the pool holds its workers while it waits. Without that, this process would end
    // before it printed the result.
    const source = new URL("../../../src/", import.meta.url).href;
    const script = `
        import { setWaiting } from "${source}backend/cpu/threads/start.js";
        import backend from "${source}backend/${CPU.name}/index.js";
        import { Executable } from "${source}core/runtime/executable/index.js";
        import { createBuilder } from "${source}core/graph/builder.js";
        import { Graph } from "${source}core/graph/graph.js";
        import { Tensor, VALUES } from "${source}core/tensor/index.js";
        setWaiting("async");
        const device = await backend.createDevice({ "resource": "alive", "options": { "threads": 2 } });
        const graph = new Graph();
        const ops = createBuilder(graph);
        const fetch = ops.matmul(ops.input("a", [512, 512]), ops.input("b", [512, 512]));
        const executable = new Executable(graph, { "fetches": [fetch] }, { "backend": "${CPU.name}", device });
        const ones = new Tensor(new Float32Array(512 * 512).fill(1), [512, 512]);
        executable.run({ "feeds": { "a": ones, "b": ones } }).then(([result]) => console.log(result[VALUES][0]));`;
    const { stdout } = await execFile(process.execPath, ["--input-type=module", "-e", script], { "timeout": 60000 });
    assert.equal(stdout.trim(), "512");
});
