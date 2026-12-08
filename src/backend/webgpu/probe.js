// The probe of a WebGPU device (../gpu/probe.js): its shader in WGSL, run as a kernel runs,
// through the device's buffers, a dispatch and a read, so that what it checks is what the kernels
// rely on: float32 arithmetic, whole numbers up to 2^24, the elements past 2048, and NaN, the
// infinities and -0, which WGSL lets a GPU assume away and the backend promises. No GPU has been
// seen to fail it; it costs one shader.

import { DeviceRefusedError } from "../../errors.js";
import { CHECKS, COUNT, probeDevice, SEGMENT } from "../gpu/probe.js";

const OPS = { "mul": "a * b", "add": "a + b", "div": "a / b", "sub": "a - b", "index": "a + f32(i)" };
const WORKGROUP = 64;

// The source of the probe's shader: each element `i` calculates its segment's check (CHECKS)
// from inputs a and b.
function probeSource() {
    const cases = CHECKS.map((check, segment) => `    ${segment === 0 ? "" : "} else "}if (s == ${segment}u) {\n        r = ${OPS[check.op]};`);
    return [
        "@group(0) @binding(0) var<storage, read> input0: array<f32>;",
        "@group(0) @binding(1) var<storage, read> input1: array<f32>;",
        "@group(0) @binding(2) var<storage, read_write> result: array<f32>;",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3<u32>) {",
        "    let i = id.x;",
        `    if (i >= ${COUNT}u) {`,
        "        return;",
        "    }",
        "    let a = input0[i];",
        "    let b = input1[i];",
        `    let s = i / ${SEGMENT}u;`,
        "    var r = 0.0;",
        ...cases,
        "    }",
        "    result[i] = r;",
        "}"
    ].join("\n");
}

// Runs the probe's shader on a device: its results, COUNT float32 values.
async function runProbe(device, { a, b }) {
    const bytes = device.byteLength("float32", COUNT);
    const buffers = [device.allocate(bytes), device.allocate(bytes), device.allocate(bytes)];
    try {
        device.write(buffers[0], a, "float32");
        device.write(buffers[1], b, "float32");
        const pipeline = device.pipeline(probeSource());
        await device.compiled();
        device.dispatch(pipeline, device.bindGroup(pipeline, buffers), [COUNT / WORKGROUP, 1, 1]);
        const read = device.read(buffers[2], "float32", COUNT);
        await device.submit();
        return await read;
    } finally {
        buffers.forEach((buffer) => device.free(buffer));
    }
}

/**
 * Probes a new device for its resource, and destroys it and throws a DeviceRefusedError where it
 * calculates below what the backend needs. `own`: the GPUDevice is the device's (one per adapter
 * is probed), not the application's (probed each time).
 */
export async function requireCapable(device, resource, own) {
    let shortfalls;
    try {
        shortfalls = await probeDevice("webgpu", own ? `webgpu ${device.name}` : null, true, (inputs) => runProbe(device, inputs));
    } catch (error) {
        device.destroy();
        throw error;
    }
    if (shortfalls.length > 0) {
        device.destroy();
        throw new DeviceRefusedError(resource, "webgpu", device.name, shortfalls);
    }
}
