// GPU cases: what runs where and how the device behaves. Ops without a GPU kernel and the
// fallback to the host, host kernels with scratch memory, errors the device reports, float64
// on the host, variables and assignments, packed int8 and int4 weights, and choosing a GPU (the
// device option). Computing on the application's own GPUDevice is in application-device.js.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/registry.js";
import { registerKernel } from "../../../src/backend/kernels.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { defineReferenceKernel, getReferenceKernel } from "../../../src/ops/reference/index.js";
import { defineOp } from "../../../src/ops/registry.js";
import { caseList, check, same, rejects, throws, newGraph, compare, kernelsOf, agree, gpuBackend, gpuKernel, skipCase, webgpuOnly } from "./checks.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";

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
        () => new Executable(graph, { fetches }, { "backend": gpuBackend.name, device }),
        (error) => error instanceof gw.errors.CompileError && error.message.includes(`Backend "${gpuBackend.name}" has no kernel for: testHalve. To run it on another resource instead, set compile.fallback to "resource:<id>"`),
        "without a fallback"
    );
    const results = await compare(device, graph, { fetches }, { "x": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]] }, { "fallback": { "resource": "cpu", "backend": "js" }, "exact": true });
    same(results[0], [3, 6, 9, 12, 15, 18, 21, 24], "the host halves between work on the GPU");
    const executable = new Executable(graph, { fetches }, { "backend": gpuBackend.name, device, "fallback": { "resource": "cpu", "backend": "js" } });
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
    const results = await compare(device, graph, { fetches }, { "x": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]] }, { "fallback": { "resource": "cpu", "backend": "js" }, "exact": true });
    same(results[0], [12, 24, 36, 48, 60, 72, 84, 96], "the host doubles with its scratch memory between work on the GPU");
});

add("the device reports invalid work, and allocations it cannot make", async ({ device }) => {
    webgpuOnly("WGSL that does not compile, as WebGPU reports it; the other backends' devices have cases of their own");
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

add("float64 runs on the host, exactly as the reference, between work on the GPU", async (devices) => {
    // On a device that holds float64 ("vulkan" with the feature, "cuda") it runs on the GPU: the
    // device opened without it, where there is one.
    const device = [devices.device, devices.plain].find((each) => each !== undefined && each.target.float64 !== true);
    if (device === undefined) {
        skipCase(`every device of "${gpuBackend.name}" here holds float64`);
    }
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3]);
    const wide = ops.cast(ops.mul(x, 3), "float64");                       // on the host
    const back = ops.mul(ops.cast(ops.exp(wide), "float32"), x);          // on the GPU again
    const fetches = [wide, back, ops.reduceSum(ops.cast(back, "float64"))];
    const kernels = kernelsOf(device, graph, { fetches }).nodes.map((node) => node.kernel);
    check(kernels.some((kernel) => kernel.startsWith("js.")), kernels.join(", "));
    check(kernels.some((kernel) => kernel.startsWith(gpuKernel(""))), kernels.join(", "));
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
export async function lossesOn(resource, between = () => {}) {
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
    const listed = await gw.backend.listDevices(gpuBackend.name);
    check(listed.length >= 1 && listed.every((gpu, index) => gpu.index === index && gpu.name !== "" && ["high-performance", "low-power"].includes(gpu.powerPreference)), `the GPUs: ${JSON.stringify(listed)}`);
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const expected = await lossesOn(cpu);
    await gw.backend.removeResource(cpu);
    for (const gpu of listed) {
        // By index, and by its name in capitals: a name is compared without case.
        for (const device of [gpu.index, gpu.name.toUpperCase()]) {
            const resource = await gw.backend.addResource({ "backend": gpuBackend.name, device });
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
    await rejects(gw.backend.addResource({ "backend": gpuBackend.name, "device": listed.length }), (error) => /has no GPU \d+\. Its GPUs/.test(error.message), "an index out of the list");
    await rejects(gw.backend.addResource({ "backend": gpuBackend.name, "device": "no such gpu here" }), (error) => /has no GPU named "no such gpu here"/.test(error.message), "a name of no GPU");
});

// A tool may time each dispatch (the device's `timing`: tests/bench/kernels/webgpu-profile.mjs): each then
// has a compute pass of its own, which the timing gives its timestamp writes, and the plan tells
// the timing which step of its description each dispatch belongs to. Results stay the same.
add("a timing of the dispatches gets a pass a dispatch, labelled with its step, and changes no result", async ({ device }) => {
    webgpuOnly("its timing of dispatches by compute passes, which the other backends time their own ways");
    const labels = [];
    let resolved = 0;
    device.timing = {
        "label": null,
        writes() {
            labels.push(this.label);
            return undefined;
        },
        resolve() {
            resolved += 1;
        }
    };
    try {
        const { graph, ops } = newGraph();
        const x = ops.input("x", [BATCH, 3]);
        const w = ops.constant(new Float32Array([1, -2, 0.5, 3, 0.25, -1]), [3, 2]);
        const y = ops.relu(ops.matmul(x, w));
        await compare(device, graph, { "fetches": [y, ops.reduceSum(y)] }, { "x": [[1.5, -2, 4, 0.25, 7, -10], [2, 3]] });
        check(labels.length >= 4, `${labels.length} passes timed in two runs`);
        check(labels.every((label) => label !== null && typeof label.kernel === "string" && label.kernel.startsWith(gpuKernel(""))), JSON.stringify(labels));
        check(labels.some((label) => label.op === "matmul"), labels.map((label) => label.op).join(", "));
        check(resolved >= 2, `the timing resolved ${resolved} submits`);
    } finally {
        device.timing = null;
    }
});

// Step 10 of the distribution plan (src/backend/webgpu/device/packed.js): int8 and int4 weights that
// are not trained (a quantized file's codes) take 8 and 4 bits on the GPU, not 32, unpacked for each
// step; the weights on the GPU take at most 1.1 times the file, and predict as on the CPU; the
// dequantize that reads them unpacks them as it loads them, so a prediction makes no full-width copy.
add("int8 and int4 weights that are not trained are packed on the GPU: no more memory than the file, and the CPU's predictions", async () => {
    const [gpu, cpu] = [await gw.backend.addResource({ "backend": gpuBackend.name }), await gw.backend.addResource({ "backend": "js" })];
    try {
        const input = new gw.layers.Input({ "shape": [64] });
        const hidden = new gw.layers.Dense({ "units": 512, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 4 }) }).connect(input);
        const source = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(hidden)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD(), "resources": [cpu] });
        const x = new gw.data.Tensor(Float32Array.from({ "length": 3 * 64 }, (_, index) => Math.sin(index * 0.7)), [3, 64]);
        for (const quantize of ["int8", "int4"]) {
            const file = await exportBytes(source, { quantize });
            const before = gw.memory().bytes[gpu] ?? 0;
            const onGpu = await gw.model.import(file, { "resources": [gpu] });
            const held = (gw.memory().bytes[gpu] ?? 0) - before;
            // On "vulkan" and "cuda" too (step 10 of the hardening plan): unpacked, int4 took 5.4 times its file there.
            check(held <= 1.1 * file.length, `${quantize}: ${held} bytes on the GPU for a file of ${file.length}`);
            const onCpu = await gw.model.import(file, { "resources": [cpu] });
            // The dequantize that reads the codes unpacks them as it loads them: no unpack pass
            // (backend/gpu/packed.js, a device's `packed`).
            const { packed } = getResource(gpu).device;
            const unpack = packed.unpack.bind(packed);
            let unpacked = 0;
            packed.unpack = (...args) => {
                unpacked++;
                return unpack(...args);
            };
            const [a, b] = [await onGpu.predict(x), await onCpu.predict(x)];
            packed.unpack = unpack;
            check(unpacked === 0, `${quantize}: ${unpacked} unpack passes in a prediction`);
            agree([...await a.data()], [...await b.data()], "float32", 1e-5, `${quantize} predictions`);
            // The weights read back as they were.
            const [weightsGpu, weightsCpu] = [await onGpu.getWeights(), await onCpu.getWeights()];
            for (const name of Object.keys(weightsCpu)) {
                same([...await weightsGpu[name].data()], [...await weightsCpu[name].data()], `${quantize} ${name}`);
            }
            [a, b, ...Object.values(weightsGpu), ...Object.values(weightsCpu)].forEach((tensor) => tensor.dispose());
            await Promise.all([onGpu.dispose(), onCpu.dispose()]);
        }
        x.dispose();
        await source.dispose();
    } finally {
        await Promise.all([gw.backend.removeResource(gpu), gw.backend.removeResource(cpu)]);
    }
});

// A packed variable that a unit of the step cannot read packed (fetched, gathered, a product's
// operand through a cast) is given to the step unpacked, by the device's unpack kernel
// (backend/gpu/packed.js); no case ran that kernel until step 10 of the hardening plan brought it to
// "vulkan" and "cuda". int4 is packed on every GPU backend, int8 where the device holds it wider.
add("packed variables a step cannot read packed are unpacked for it, as the interpreter has them", async ({ device }) => {
    const { graph, ops } = newGraph();
    const values = Array.from({ "length": 6 * 8 }, (_, k) => ((k * 5) % 16) - 8);
    const codes = graph.addVariable("codes", [6, 8], { "dtype": "int4", "trainable": false, "initialValue": values });
    const bytes = graph.addVariable("bytes", [6, 8], { "dtype": "int8", "trainable": false, "initialValue": values.map((value) => value * 13) });
    const rows = ops.input("rows", [BATCH], "int32");
    const x = ops.input("x", [BATCH, 6]);
    const fetches = [ops.read(codes), ops.gather(ops.read(codes), rows), ops.gather(ops.read(bytes), rows), ops.matmul(x, ops.cast(ops.read(codes), "float32"))];
    check(device.packed.bitsOf(codes) === 4, "int4 is packed");
    const unpack = device.packed.unpack.bind(device.packed);
    let unpacked = 0;
    device.packed.unpack = (...args) => {
        unpacked++;
        return unpack(...args);
    };
    try {
        await compare(device, graph, { fetches }, { "rows": [[2, 0, 5], [3], "int32"], "x": [[1, -2, 0.5, 3, 0, -1, 2, 2, -0.25, 1, 4, -3, 0, 1, 1, 1, -1, 0.5], [3, 6]] });
    } finally {
        device.packed.unpack = unpack;
    }
    check(unpacked > 0, "the unpack kernel ran");
});
