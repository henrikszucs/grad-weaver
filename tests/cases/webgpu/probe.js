// GPU cases: the probe of a device (src/backend/gpu/probe.js), made to read back half-precision
// results (alterProbes(), as WebKit's WebGL 1 calculates). The device is refused with a
// DeviceRefusedError that names what it got wrong, and its resource's id stays free; "auto"
// passes over it to the next backend; the application's own GPUDevice is probed too, and stays
// open when it is refused.

import gw from "../../../src/index.js";
import { alterProbes } from "../../../src/backend/gpu/probe.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { findGPU } from "../../../src/backend/webgpu/adapters.js";
import { isSoftware } from "../../../src/backend/webgpu/device/target.js";
import { caseList, check, rejects, toHalf } from "./checks.js";

export const { cases, add } = caseList();

// Runs `action` while every probe reads back its results at half precision; resolves to the
// backends whose devices were probed meanwhile.
async function whileHalved(action) {
    const probed = [];
    alterProbes((backend, results) => {
        probed.push(backend);
        return results.map(toHalf);
    });
    try {
        await action();
    } finally {
        alterProbes(null);
    }
    return probed;
}

// The error of a device of `backend` refused for resource `resource`, at half precision.
const refused = (backend, resource) => (error) => error instanceof gw.errors.DeviceRefusedError
    && error.backend === backend && error.resource === resource
    && error.shortfalls.some((line) => /^float32 multiplication: .* gave .*, not .* \(about 1\d bits of precision, where 24 are needed\)$/.test(line))
    && error.shortfalls.some((line) => line.startsWith("whole numbers up to 2^24: "))
    && !error.shortfalls.some((line) => line.startsWith("NaN"))
    && error.message.includes(error.shortfalls[0]);

add("a device that calculates at half precision is refused, with what it got wrong, and its resource's id stays free", async () => {
    await whileHalved(async () => {
        await rejects(webgpu.createDevice({ "resource": "halved" }), refused("webgpu", "halved"), "createDevice");
        await rejects(gw.backend.addResource({ "id": "halved", "backend": "webgpu" }), refused("webgpu", "halved"), "addResource");
    });
    check(!gw.backend.listResources().some((resource) => resource.id === "halved"), "the refused resource's id is taken");
    // The device itself calculates as it should: refused was what it read back.
    const id = await gw.backend.addResource({ "id": "halved", "backend": "webgpu" });
    await gw.backend.removeResource(id);
});

add("\"auto\" passes over a device that is refused, to the next backend", async () => {
    // On an adapter that runs on the CPU (SwiftShader, a fallback adapter) "auto" passes over
    // "webgpu" before any probe, as over WebGL's software renderers: no refusal to see there.
    if (isSoftware((await (await findGPU()).requestAdapter())?.info)) {
        return { "skipped": "\"auto\" passes over WebGPU on a software adapter before probing it" };
    }
    let id = null;
    const probed = await whileHalved(async () => {
        id = await gw.backend.addResource({ "backend": "auto" });
    });
    const { backend } = gw.backend.listResources().find((resource) => resource.id === id);
    await gw.backend.removeResource(id);
    // In Node, "cuda" and "vulkan" come first where "auto" takes them (their probes are halved too).
    const before = probed.slice(0, probed.indexOf("webgpu"));
    check(probed.includes("webgpu") && before.every((name) => name === "cuda" || name === "vulkan"), `"auto" tried ${probed.join(", ") || "no GPU backend"} first, not "webgpu"`);
    check(!probed.includes(backend), `"auto" took the refused device of "${backend}"`);
});

add("the application's own GPUDevice is probed, and stays open when it is refused", async () => {
    const adapter = await (await findGPU()).requestAdapter();
    const device = await adapter.requestDevice();
    try {
        await whileHalved(() => rejects(gw.backend.addResource({ "id": "halved-own", "backend": "webgpu", device }), refused("webgpu", "halved-own"), "addResource"));
        // Open: a resource on it runs the probe's shader and reads it back.
        const id = await gw.backend.addResource({ "id": "halved-own", "backend": "webgpu", device });
        await gw.backend.removeResource(id);
    } finally {
        device.destroy();
    }
});
