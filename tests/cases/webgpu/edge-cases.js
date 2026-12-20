// GPU cases: fixed bugs of the "webgpu" backend, each kept by a case, and a value that no buffer of
// a GPU holds; those of its device and of WebGPU itself skip on the other backends that run the
// group (webgpuOnly()), the rest run there too.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { findGPU } from "../../../src/backend/webgpu/adapters.js";
import { USAGE_MAP_READ } from "../../../src/backend/webgpu/device/buffers.js";
import { WebGpuDevice } from "../../../src/backend/webgpu/device/index.js";
import { layoutOf } from "../../../src/backend/webgpu/dtypes.js";
import { tableRounding } from "../../../src/backend/webgpu/wgsl/rounding.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { inTurn } from "../../../src/core/runtime/turns.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { caseList, check, gpuBackend, newGraph, rejects, same, throws, webgpuOnly } from "./checks.js";
import { checkpointResumes } from "../../helpers/file-models.js";

export const { cases, add } = caseList();

// Runs `work`, then checks that it left no unhandled rejection (in Node and in a browser).
async function leavesNoneUnhandled(work) {
    const unhandled = [];
    const onRejection = (reason) => unhandled.push(reason);
    const onEvent = (event) => {
        unhandled.push(event.reason);
        event.preventDefault();
    };
    globalThis.process?.on?.("unhandledRejection", onRejection);
    globalThis.addEventListener?.("unhandledrejection", onEvent);
    try {
        await work();
        // Long enough for an unhandled rejection to be reported.
        await new Promise((resolve) => setTimeout(resolve, 50));
        check(unhandled.length === 0, `unhandled rejections: ${unhandled.map((reason) => reason?.message ?? reason).join("; ")}`);
    } finally {
        globalThis.process?.off?.("unhandledRejection", onRejection);
        globalThis.removeEventListener?.("unhandledrejection", onEvent);
    }
}

// A step's reads are rejected with its submit's error where the submit fails; a step that stops
// at the failed submit never awaited them, and they were unhandled rejections: Node ended the
// test process with an error after its tests had passed (now and then, where a resource was
// removed during a step). The device marks them handled. `submit(target)` is the submit of the
// device as the step sees it, which removes the device: before the submit (the reads are still
// queued, and the device fails them) or during it (the submit has taken them, and fails them).
async function stepOnRemovedDevice(name, submit) {
    const real = await webgpu.createDevice({ "resource": name });
    const device = new Proxy(real, {
        get(target, key) {
            if (key === "submit") {
                return () => submit(target);
            }
            const value = Reflect.get(target, key, target);
            return typeof value === "function" ? value.bind(target) : value;
        }
    });
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const executable = new Executable(graph, { "fetches": [ops.mul(x, 2), ops.add(x, 1)] }, { "backend": "webgpu", device, "resource": name });
    const tensor = new gw.data.Tensor(new Float32Array(8), [2, 4]);
    try {
        await leavesNoneUnhandled(() => rejects(executable.run({ "feeds": { "x": tensor }, "variables": new DeviceVariableStore(graph, device) }),
            (error) => error instanceof gw.errors.ResourceLostError, "the step"));
    } finally {
        real.destroy();
        tensor.dispose();
        executable.dispose();
    }
}

add("a step whose submit fails leaves none of its reads an unhandled rejection", async () => {
    webgpuOnly("its device made and destroyed by the case; step 5 of the hardening plan takes lost devices to every backend");
    await stepOnRemovedDevice("edge-reads", (target) => {
        target.destroy();
        return target.submit();
    });
});

add("a step whose device is removed during its submit leaves none of its reads an unhandled rejection", async () => {
    webgpuOnly("its device made and destroyed by the case; step 5 of the hardening plan takes lost devices to every backend");
    await stepOnRemovedDevice("edge-reads-sent", (target) => {
        const sent = target.submit();
        target.destroy();
        return sent;
    });
});

// The application's GPUDevice with its buffers counted: `live` are those made and not destroyed.
async function countedDevice() {
    const device = await (await (await findGPU()).requestAdapter()).requestDevice();
    const live = new Map();
    const create = device.createBuffer.bind(device);
    device.createBuffer = (descriptor) => {
        const buffer = create(descriptor);
        live.set(buffer, descriptor.size);
        const destroy = buffer.destroy.bind(buffer);
        buffer.destroy = () => {
            live.delete(buffer);
            destroy();
        };
        return buffer;
    };
    return { device, live };
}

// fromPixels() recorded a dispatch per image as it went; an image that failed after the first
// left them recorded, using a uniform buffer and a target buffer that were then destroyed, and
// the next work on the resource, sent with them, failed with "used in submit while destroyed".
// Every image is now checked and prepared before any dispatch is recorded.
add("a batch of images whose second cannot be read leaves the next work on the resource alone", async () => {
    webgpuOnly("fromPixels() of GPU textures; the other backends read images on the host");
    const resource = await gw.backend.addResource({ "backend": "webgpu" });
    try {
        const data = { "data": new Uint8Array(5 * 3 * 4).fill(7), "width": 5, "height": 3 };
        await rejects(gw.data.Tensor.fromPixels([data, { "texture": {}, "width": 5, "height": 3 }], { resource }),
            (error) => error instanceof TypeError && /WebGL texture/.test(error.message), "an ImageData and a WebGL texture");
        const tensor = await new gw.data.Tensor(new Float32Array([1, 2, 3, 4]), [4]).to(resource);
        same(Array.from(await tensor.data()), [1, 2, 3, 4], "the next tensor");
        tensor.dispose();
    } finally {
        await gw.backend.removeResource(resource);
    }
    const { device } = await countedDevice();
    const onDevice = await gw.backend.addResource({ "backend": "webgpu", device });
    try {
        // Usages TEXTURE_BINDING | COPY_DST, and COPY_DST alone, which a tensor cannot read.
        const [good, bad] = [0x04 | 0x02, 0x02].map((usage) => device.createTexture({ "size": [5, 3], "format": "rgba8unorm", usage }));
        await rejects(gw.data.Tensor.fromPixels([good, bad], { "resource": onDevice }), (error) => error instanceof TypeError && /TEXTURE_BINDING/.test(error.message), "a texture without TEXTURE_BINDING");
        const tensor = await new gw.data.Tensor(new Float32Array([5, 6]), [2]).to(onDevice);
        same(Array.from(await tensor.data()), [5, 6], "the next tensor on the application's device");
        tensor.dispose();
    } finally {
        await gw.backend.removeResource(onDevice);
        device.destroy();
    }
});

// What a copy given up leaves in its target: nothing on a device that records work before it
// sends it; on "cuda", which queues copies on its stream as they are asked for (its abandon()
// drops its held launches: cases/cuda/launches.js), the copy's values.
const afterAbandoned = (kept, copied) => (gpuBackend.name === "cuda" ? copied : kept);

// A device of the backend the cases run on, of a resource of its own: { gpu, close() }.
async function ownDevice() {
    const resource = await gw.backend.addResource({ "backend": gpuBackend.name });
    return { "gpu": getResource(resource).device, "close": () => gw.backend.removeResource(resource) };
}

// abandon() gives up what a failed piece of work recorded: nothing of it is sent, its reads are
// rejected, and what it reported does not fail the next submit.
add("abandoned work is not sent, its reads are rejected, and its errors are not the next work's", async () => {
    const { gpu, close } = await ownDevice();
    try {
        const [a, b] = [gpu.allocate(16), gpu.allocate(16)];
        gpu.write(a, new Float32Array([1, 2, 3, 4]), "float32");
        gpu.write(b, new Float32Array([5, 6, 7, 8]), "float32");
        await gpu.submit();
        const reason = new Error("the work failed");
        let lost = null;
        await leavesNoneUnhandled(async () => {
            if (gpuBackend.name === "webgpu") {
                // An error WebGPU reports with the work (the others' compilers throw at once).
                gpu.pipeline("this is not WGSL");
            }
            gpu.copy(a, b, 16);
            lost = gpu.read(b, "float32", 4);
            gpu.abandon(reason);
            await new Promise((resolve) => setTimeout(resolve, 20));
        });
        await rejects(lost, (error) => error === reason, "the read of the abandoned work");
        const read = gpu.read(b, "float32", 4);
        await gpu.submit();
        same(Array.from(await read), afterAbandoned([5, 6, 7, 8], [1, 2, 3, 4]), "the copy was not made (on \"cuda\", was)");
    } finally {
        await close();
    }
});

// A device of its own keeps the errors its GPUDevice reports outside an error scope for its next
// check. That check took one of them, so that a second one failed the submit after it, of work
// that had nothing to do with it. Here the GPUDevice's listener is told of two.
add("errors the GPU reports outside a scope fail one submit, the first of them, and not the next", async () => {
    webgpuOnly("a GPUDevice's uncaptured errors");
    const real = await (await (await findGPU()).requestAdapter()).requestDevice();
    let report = null;
    const gpu = new Proxy(real, {
        get(target, key) {
            if (key === "addEventListener") {
                return (type, listener) => {
                    report = type === "uncapturederror" ? listener : report;
                };
            }
            const value = Reflect.get(target, key, target);
            return typeof value === "function" ? value.bind(target) : value;
        }
    });
    const device = new WebGpuDevice("edge-uncaptured", gpu, []);
    try {
        check(report !== null, "the device listens for uncaptured errors");
        report({ "error": new Error("the first error") });
        report({ "error": new Error("the second error") });
        await rejects(device.submit(), (error) => /the first error/.test(error.message), "the submit after the errors");
        await device.submit();
        report({ "error": new Error("the third error") });
        report({ "error": new Error("the fourth error") });
        device.abandon();
        await device.submit();
    } finally {
        device.destroy();
    }
});

// A device kept every pipeline by its source until its resource was removed: 16 more for each
// model of other shapes, each disposed. It keeps those asked for most recently, up to a limit (2
// here); a kernel that holds a handle runs it all the same.
add("a device keeps the pipelines asked for most recently, up to its limit; one it let go of still runs, and compiles again when asked for", async () => {
    webgpuOnly("its pipelines of WGSL sources, up to a limit");
    const real = await (await (await findGPU()).requestAdapter()).requestDevice();
    const device = new WebGpuDevice("edge-pipelines", real, [], "GPU", { "pipelineLimit": 2 });
    try {
        const source = (value) => `@group(0) @binding(0) var<storage, read_write> result: array<f32>;\n@compute @workgroup_size(1)\nfn main() {\n    result[0] = ${value}.0;\n}`;
        const buffer = device.allocate(4);
        const run = async (handle) => {
            await device.compiled();
            device.dispatch(handle, device.bindGroup(handle, [buffer]), [1, 1, 1]);
            const read = device.read(buffer, "float32", 1);
            await device.submit();
            return Array.from(await read);
        };
        const one = device.pipeline(source(1));
        const two = device.pipeline(source(2));
        check(device.pipeline(source(1)) === one, "a source that is kept gives its pipeline");
        // The third lets go of the second, asked for longest ago.
        const three = device.pipeline(source(3));
        check(device.pipeline(source(1)) === one && device.pipeline(source(3)) === three, "the two asked for last are kept");
        same(await run(two), [2], "a pipeline the device let go of, run by its handle");
        const again = device.pipeline(source(2));
        check(again !== two, "a source let go of compiles again");
        same(await run(again), [2], "the pipeline compiled again");
        same(await run(one), [1], "another the device let go of since, run by its handle");
    } finally {
        device.destroy();
    }
});

// Work that fails within its turn of the device (core/runtime/turns.js) abandons what it
// recorded, so that the next turn sends only its own work.
add("work that fails within its turn leaves nothing recorded for the next turn", async () => {
    const { gpu, close } = await ownDevice();
    try {
        const [a, b] = [gpu.allocate(16), gpu.allocate(16)];
        gpu.write(a, new Float32Array([1, 2, 3, 4]), "float32");
        gpu.write(b, new Float32Array([5, 6, 7, 8]), "float32");
        await gpu.submit();
        const reason = new Error("the work failed");
        await rejects(inTurn(gpu, async () => {
            gpu.copy(a, b, 16);
            throw reason;
        }), (error) => error === reason, "the failed turn");
        const values = await inTurn(gpu, async () => {
            const read = gpu.read(b, "float32", 4);
            await gpu.submit();
            return read;
        });
        same(Array.from(values), afterAbandoned([5, 6, 7, 8], [1, 2, 3, 4]), "the failed turn's copy was not made (on \"cuda\", was)");
    } finally {
        await close();
    }
});

// free() destroyed a buffer at once, also one that recorded work used: the submit failed with
// "used in submit while destroyed". It is destroyed once that work is sent. Work on a freed
// buffer afterwards is refused with an error that says so: a tensor disposed in the tick that
// asked for its values rejects the read with it, and harms no other work.
add("a buffer freed while recorded work uses it does not fail the submit, and a freed buffer is refused by name", async () => {
    const { gpu, close } = await ownDevice();
    try {
        const [a, b] = [gpu.allocate(16), gpu.allocate(16)];
        gpu.write(a, new Float32Array([1, 2, 3, 4]), "float32");
        gpu.copy(a, b, 16);
        const read = gpu.read(b, "float32", 4);
        gpu.free(b);
        await gpu.submit();
        same(Array.from(await read), [1, 2, 3, 4], "the read recorded before the buffer was freed");
        const freed = (error) => /was used after it was freed/.test(error.message);
        throws(() => gpu.read(b, "float32", 4), freed, "a read of a freed buffer");
        throws(() => gpu.copy(a, b, 16), freed, "a copy into a freed buffer");
        throws(() => gpu.write(b, new Float32Array(4), "float32"), freed, "a write into a freed buffer");
        await gpu.submit();
    } finally {
        await close();
    }
    const resource = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        const tensor = await new gw.data.Tensor(new Float32Array([1, 2, 3, 4]), [4]).to(resource);
        const values = tensor.data();
        tensor.dispose();
        await rejects(values, (error) => /was used after it was freed/.test(error.message), "data() of a tensor disposed in the same tick");
        const next = await new gw.data.Tensor(new Float32Array([5, 6]), [2]).to(resource);
        same(Array.from(await next.data()), [5, 6], "the next tensor");
        next.dispose();
    } finally {
        await gw.backend.removeResource(resource);
    }
});

// Every size read once kept a staging buffer until the resource was removed, and a read still
// queued when a resource on the application's device was removed left its staging buffer there.
add("the staging buffers kept for reads are bounded, and none outlives the resource on the application's device", async () => {
    webgpuOnly("its staging buffers, counted on the application's GPUDevice");
    const { device, live } = await countedDevice();
    const gpu = await webgpu.createDevice({ "resource": "edge-staging", device });
    const kept = () => [...live.values()].reduce((sum, size) => sum + size, 0);
    try {
        // 24 sizes of about 4 MB, read one after the other, each buffer freed: 96 MB of staging.
        for (let k = 0; k < 24; k++) {
            const count = 2 ** 20 + 256 * k;
            const buffer = gpu.allocate(4 * count);
            const read = gpu.read(buffer, "float32", count);
            await gpu.submit();
            await read;
            gpu.free(buffer);
        }
        check(kept() > 0 && kept() <= 2 ** 26, `at most 64 MB of staging buffers are kept: ${kept()} bytes`);
        const before = live.size;
        // A read of more than 16 MB keeps none.
        const large = gpu.allocate(2 ** 24 + 4);
        const read = gpu.read(large, "float32", 2 ** 22 + 1);
        await gpu.submit();
        await read;
        gpu.free(large);
        check(live.size === before, `a large read's staging buffer is not kept: ${live.size} buffers, ${before} before`);
        // Reads that are still queued when the resource is removed.
        const small = gpu.allocate(16);
        gpu.read(small, "float32", 4);
        gpu.read(small, "float32", 2);
    } finally {
        gpu.destroy();
    }
    check(live.size === 0, `nothing of the resource's is left on the application's device: ${live.size} buffers`);
    device.destroy();
});

// A codebook's rounding initialized its tables of levels and thresholds with bitcast<f32>(), which
// is valid WGSL, but Firefox's compiler (naga) does not evaluate it in a constant expression and
// refused the shader. They are tables of u32 now, which the function reads with bitcast; the
// rounding itself is checked on the GPU by the rounding case of elementwise.js.
add("a codebook's rounding initializes no value at module scope with bitcast", () => {
    webgpuOnly("WGSL for Firefox's compiler, which runs no other backend's");
    const { rounding } = layoutOf(new gw.dtypes.Codebook({ "levels": [-1, -0.25, 0, 0.5, 2] }).name);
    const declarations = tableRounding("round0", rounding).split("\n").filter((line) => /^(var|const)\b/.test(line));
    check(declarations.length === 2 && declarations.every((line) => !line.includes("bitcast")), `the declarations: ${declarations.join("; ")}`);
    return null;
});

// Firefox answers a read (a staging buffer's mapAsync()) when its GPU process next looks at the
// device: at once after a submit, else some 100 ms later, so that a read that waited alone, as
// predict()'s, took 100 ms. While a read waits, the device now submits nothing every millisecond
// or so (nudges.js). Here the application's GPUDevice answers reads as Firefox does: a mapAsync()
// once a submit follows it, or after 300 ms.
add("a read that waits alone is answered at once by a GPU that answers reads only after a submit, as Firefox's", async () => {
    webgpuOnly("Firefox's GPUDevice, which answers reads only after a submit");
    const real = await (await (await findGPU()).requestAdapter()).requestDevice();
    const forward = (target, key) => {
        const value = Reflect.get(target, key, target);
        return typeof value === "function" ? value.bind(target) : value;
    };
    let submits = 0;
    const queue = new Proxy(real.queue, {
        get(target, key) {
            return key !== "submit" ? forward(target, key) : (buffers) => {
                target.submit(buffers);
                submits += 1;
            };
        }
    });
    const createBuffer = (descriptor) => {
        const buffer = real.createBuffer(descriptor);
        if ((descriptor.usage & USAGE_MAP_READ) !== 0) {
            const map = buffer.mapAsync.bind(buffer);
            buffer.mapAsync = async (...args) => {
                const after = submits;
                await map(...args);
                const start = performance.now();
                while (submits === after && performance.now() - start < 300) {
                    await new Promise((resolve) => setTimeout(resolve, 1));
                }
            };
        }
        return buffer;
    };
    const device = new Proxy(real, {
        get(target, key) {
            return key === "queue" ? queue : key === "createBuffer" ? createBuffer : forward(target, key);
        }
    });
    const resource = await gw.backend.addResource({ "backend": "webgpu", device });
    try {
        const tensor = await new gw.data.Tensor(new Float32Array([1, 2, 3, 4]), [4]).to(resource);
        const times = [];
        for (let k = 0; k < 5; k++) {
            const start = performance.now();
            same(Array.from(await tensor.data()), [1, 2, 3, 4], "the values read");
            times.push(performance.now() - start);
        }
        tensor.dispose();
        times.sort((a, b) => a - b);
        check(times[2] < 100, `a read takes ${times[2].toFixed(1)} ms (the median), not the 300 the GPU takes to answer it alone`);
    } finally {
        await gw.backend.removeResource(resource);
        real.destroy();
    }
});

// A checkpoint's values were all written to the device as they were loaded, also those of a dtype
// it cannot hold: the float64 state of Nadam and of accumulated gradients made the import throw a
// TypeError. They stay on the host, as placement keeps them (the WebGL cases have the same case).
add("a checkpoint with float64 state of its optimizer (Nadam, accumulated gradients) resumes on the GPU", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        await checkpointResumes(cpu, gpu, () => new gw.optimizers.Nadam({ "learningRate": 0.01 }));
        await checkpointResumes(cpu, gpu, () => new gw.optimizers.Adam({ "learningRate": 0.01, "accumulationSteps": 2 }));
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});

// A value that no buffer of the GPU holds: 2^39 float32 values, 2 TiB, more than any GPU's largest
// buffer ("vulkan" on an RTX 3090 offers 1 TiB, lavapipe 2 GiB; "cuda" the GPU's memory; WebGPU
// its limits). The step is refused with an OutOfMemoryError before anything is allocated or run,
// and the resource goes on (step 5 of the hardening plan).
class Spread extends gw.layers.Layer {
    static typeName = "testSpread";

    call([x], ops) {
        return ops.mul(ops.broadcastTo(x, [x.shape[0], 2 ** 39]), 2);
    }
}

add("a model whose value no buffer of the GPU holds is refused with OutOfMemoryError, and the resource goes on", async () => {
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const before = gw.memory().bytes[gpu] ?? 0;
    const input = new gw.layers.Input({ "shape": [1] });
    const huge = await gw.model.create({ "inputs": [input], "outputs": [new Spread().connect(input)], "resources": [gpu] });
    const one = new gw.data.Tensor([1], [1, 1]);
    try {
        await rejects(huge.predict(one), (error) => error instanceof gw.errors.OutOfMemoryError && error.resource === gpu && /no buffer that large/.test(error.message), "the prediction");
        await huge.dispose();
        same(gw.memory().bytes[gpu] ?? 0, before, "the bytes held on the resource");
        // A model trains on it after.
        const small = new gw.layers.Input({ "shape": [1] });
        const model = await gw.model.create({ "inputs": [small], "outputs": [new gw.layers.Dense({ "units": 1 }).connect(small)], "resources": [gpu], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
        const dataset = new gw.data.Dataset(async (k) => ({ "x": new gw.data.Tensor([k], [1]), "y": new gw.data.Tensor([2 * k], [1]) }), { "batch": 4 });
        dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
        const [log] = await model.fit(dataset, { "epochs": 1 });
        check(Number.isFinite(log.losses.train[0]), "a model trains on the resource after");
        await model.dispose();
    } finally {
        one.dispose();
        await gw.backend.removeResource(gpu);
    }
});
