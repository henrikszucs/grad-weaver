// GPU cases: computing on the application's own GPUDevice (the `device` option of "webgpu"). A
// model trains on it with WebGPU's default limits as on the CPU, and the device stays open; the
// application's errors stay its own and the resource's are the resource's; the objects the option
// does not take.

import gw from "../../../src/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { findGPU, nameOf } from "../../../src/backend/webgpu/adapters.js";
import { MAP_MODE_READ, USAGE_COPY_DST, USAGE_MAP_READ } from "../../../src/backend/webgpu/device/buffers.js";
import { caseList, check, rejects, same } from "./checks.js";
import { lossesOn } from "./device.js";

export const { cases, add } = caseList();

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
// Another, whose error differs: Firefox reports an uncaptured error that repeats an earlier one's
// message only once.
const invalidSampler = (device) => device.createSampler({ "maxAnisotropy": 0 });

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
        invalidSampler(device);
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
