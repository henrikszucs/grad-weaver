// GPU cases: what runs where and how the device behaves. Ops without a GPU kernel and the
// fallback to the host, host kernels with scratch memory, errors the device reports, float64
// on the host, variables and assignments, choosing a GPU (the device option), and computing on the
// application's own GPUDevice.

import gw from "../../src/index.js";
import { registerKernel } from "../../src/backend/kernels.js";
import webgpu from "../../src/backend/webgpu/index.js";
import { MAP_MODE_READ, USAGE_COPY_DST, USAGE_MAP_READ } from "../../src/backend/webgpu/device/buffers.js";
import { findGPU, nameOf } from "../../src/backend/webgpu/gpu.js";
import { getDType } from "../../src/core/dtype/index.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { Executable } from "../../src/core/runtime/executable/index.js";
import { defineReferenceKernel, getReferenceKernel } from "../../src/ops/reference/index.js";
import { defineOp } from "../../src/ops/registry.js";
import { caseList, check, same, rejects, throws, newGraph, compare, kernelsOf } from "./checks.js";
import { arrayDataset, waveSamples } from "../models.js";

export const { cases, add } = caseList();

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

// The losses of a Dense network and of a small convolutional one, trained on a resource;
// `between()` runs after each batch.
async function lossesOn(resource, between = () => {}) {
    const samples = waveSamples(32);
    const losses = [];
    for (const conv of [false, true]) {
        const input = new gw.layers.Input({ "shape": conv ? [2, 2, 2] : [8] });
        let last = conv
            ? new gw.layers.Flatten().connect(new gw.layers.Conv2D({ "filters": 4, "kernelSize": 2, "padding": "same", "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(input))
            : new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        last = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(last);
        const model = await gw.model.create({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [resource] });
        const dataset = conv
            ? new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [2, 2, 2]), "y": new gw.data.Tensor(y, [2]) }), { "batch": 8 })
            : arrayDataset([], { "batch": 8 });
        dataset.add(...samples);
        const logs = await model.fit(dataset, { "epochs": 3, "callbacks": { "onBatchEnd": () => between() } });
        losses.push(...logs.map((log) => log.losses.train[0]));
        await model.dispose();
    }
    return losses;
}

add("listDevices() names every GPU, and the device option chooses one by index or name, which trains as the CPU does", async () => {
    const listed = await gw.backend.listDevices("webgpu");
    check(listed.length >= 1 && listed.every((gpu, index) => gpu.index === index && gpu.name !== "" && ["high-performance", "low-power"].includes(gpu.powerPreference)), `the GPUs: ${JSON.stringify(listed)}`);
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const expected = await lossesOn(cpu);
    await gw.backend.removeResource(cpu);
    for (const gpu of listed) {
        // By index, and by its name in capitals: a name is compared without case.
        for (const device of [gpu.index, gpu.name.toUpperCase()]) {
            const resource = await gw.backend.addResource({ "backend": "webgpu", device });
            try {
                const { "device": name } = gw.backend.listResources().find((each) => each.id === resource);
                check(name === gpu.name, `device ${JSON.stringify(device)} runs on "${name}", not "${gpu.name}"`);
                if (device === gpu.index) {
                    const losses = await lossesOn(resource);
                    check(losses.every((loss, index) => Math.abs(loss - expected[index]) <= 1e-4 * Math.max(1, Math.abs(expected[index]))), `on "${gpu.name}": ${losses} against the CPU's ${expected}`);
                }
            } finally {
                await gw.backend.removeResource(resource);
            }
        }
    }
    await rejects(gw.backend.addResource({ "backend": "webgpu", "device": listed.length }), (error) => /has no GPU \d+\. Its GPUs/.test(error.message), "an index out of the list");
    await rejects(gw.backend.addResource({ "backend": "webgpu", "device": "no such gpu here" }), (error) => /has no GPU named "no such gpu here"/.test(error.message), "a name of no GPU");
});

// A GPUDevice of the application's, with WebGPU's default limits, and the errors it reports
// outside its error scopes.
async function applicationDevice() {
    const adapter = await (await findGPU()).requestAdapter();
    const device = await adapter.requestDevice();
    const uncaptured = [];
    device.addEventListener("uncapturederror", (event) => uncaptured.push(event.error));
    return { device, uncaptured };
}

// An invalid call of the application's: a buffer of no usage.
const invalidBuffer = (device) => device.createBuffer({ "size": 4, "usage": 0 });

add("a model trains on the application's own GPUDevice, with WebGPU's default limits, as on the CPU, and the device stays open", async () => {
    const { device } = await applicationDevice();
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const expected = await lossesOn(cpu);
    await gw.backend.removeResource(cpu);
    const resource = await gw.backend.addResource({ "backend": "webgpu", device });
    try {
        const info = gw.backend.listResources().find((each) => each.id === resource);
        check(info.device === (device.adapterInfo ? nameOf(device.adapterInfo) : "GPU"), `the GPU is the device's: ${info.device}`);
        // Between the steps the application makes an error in a scope of its own, which catches it.
        const caught = [];
        const losses = await lossesOn(resource, async () => {
            device.pushErrorScope("validation");
            invalidBuffer(device);
            caught.push(await device.popErrorScope());
        });
        check(losses.every((loss, index) => Math.abs(loss - expected[index]) <= 1e-4 * Math.max(1, Math.abs(expected[index]))), `${losses} against the CPU's ${expected}`);
        check(caught.length > 0 && caught.every((error) => error !== null), "the application's scopes catch its errors");
    } finally {
        await gw.backend.removeResource(resource);
    }
    // The device still computes for the application.
    const values = new Float32Array([1, 2, 3, 4]);
    const buffer = device.createBuffer({ "size": 16, "usage": USAGE_MAP_READ | USAGE_COPY_DST });
    device.queue.writeBuffer(buffer, 0, values);
    await buffer.mapAsync(MAP_MODE_READ);
    same(new Float32Array(buffer.getMappedRange()), [1, 2, 3, 4], "a buffer the application writes and reads after the resource is removed");
    buffer.unmap();
    device.destroy();
});

add("on the application's GPUDevice, its errors are its own and the resource's are the resource's", async () => {
    const { device, uncaptured } = await applicationDevice();
    const gpu = await webgpu.createDevice({ "resource": "test-application-device", device });
    try {
        // The resource's work is checked at its submit; an error the application makes in between
        // is not the resource's.
        const buffer = gpu.allocate(16);
        invalidBuffer(device);
        gpu.write(buffer, new Float32Array([1, 2, 3, 4]), "float32");
        const read = gpu.read(buffer, "float32", 4);
        invalidBuffer(device);
        await gpu.submit();
        same(await read, [1, 2, 3, 4], "the values");
        // The resource reports its own errors.
        gpu.pipeline("this is not WGSL");
        await rejects(gpu.submit(), (error) => /WebGPU reported an error on resource "test-application-device"/.test(error.message), "a shader of the resource that is not valid WGSL");
        await device.queue.onSubmittedWorkDone();
        for (let wait = 0; wait < 50 && uncaptured.length < 2; wait++) {
            await new Promise((resolve) => setTimeout(resolve, 10));
        }
        check(uncaptured.length === 2, `the application's errors reach its own listener: ${uncaptured.length}`);
    } finally {
        gpu.destroy();
    }
    check(await Promise.race([device.lost.then(() => false), new Promise((resolve) => setTimeout(() => resolve(true), 10))]), "the device is not destroyed with the resource");
    device.destroy();
});

add("the device option of \"webgpu\" takes a GPUDevice, and \"auto\" no device of the application's", async () => {
    await rejects(gw.backend.addResource({ "backend": "webgpu", "device": {} }), (error) => error instanceof TypeError && /or the application's GPUDevice/.test(error.message), "an object of no kind");
    const { device } = await applicationDevice();
    await rejects(gw.backend.addResource({ "backend": "auto", device }), (error) => error instanceof TypeError && /decides the backend: name it/.test(error.message), "\"auto\"");
    device.destroy();
});
