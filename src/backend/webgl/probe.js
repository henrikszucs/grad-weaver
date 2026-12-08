// The probe of a WebGL device (../gpu/probe.js): its shader, in the device's dialect, run as a
// kernel runs, through the device's textures of the kind it picked, a draw and a read, so that
// what it checks is what the kernels rely on: float32 arithmetic, whole numbers up to 2^24, the
// indices of elements past 2048, and NaN, the infinities and -0 on "webgl2", which promises them.

import { DeviceRefusedError } from "../../errors.js";
import { CHECKS, COUNT, probeDevice, SEGMENT } from "../gpu/probe.js";
import { Glsl } from "./glsl/dialect.js";

const OPS = { "mul": "a * b", "add": "a + b", "div": "a / b", "sub": "a - b" };

// The source of the probe's shader for a device's target: each element `i` calculates its
// segment's check (CHECKS) from inputs a and b.
function probeSource(target) {
    const glsl = new Glsl(target);
    const index = glsl.version === 2 ? "float(i)" : "i";
    const cases = CHECKS.map((check, segment) => `s == ${glsl.literal(segment)} ? ${check.op === "index" ? `a + ${index}` : OPS[check.op]} : `).join("");
    return glsl.source({
        "inputs": [{ "count": COUNT, "dtype": "float32" }, { "count": COUNT, "dtype": "float32" }],
        "count": COUNT,
        "body": [
            "float a = input0_at(i);",
            "float b = input1_at(i);",
            `${glsl.index} s = ${glsl.div("i", SEGMENT)};`,
            `float r = ${cases}0.0;`
        ],
        "results": [{ "value": "r", "dtype": "float32" }]
    });
}

// Runs the probe's shader on a device: its results, COUNT float32 values.
async function runProbe(device, { a, b }) {
    const bytes = device.byteLength("float32", COUNT);
    const buffers = [device.allocate(bytes), device.allocate(bytes), device.allocate(bytes)];
    try {
        device.write(buffers[0], a, "float32");
        device.write(buffers[1], b, "float32");
        const handle = device.program(probeSource(device.target), 2, "the probe of the device");
        await device.compiled();
        device.draw(handle, buffers.slice(0, 2), [buffers[2]]);
        const read = device.read(buffers[2], "float32", COUNT);
        await device.submit();
        return await read;
    } finally {
        buffers.forEach((buffer) => device.free(buffer));
    }
}

/**
 * Probes a new device of `backend` ("webgl2" or "webgl") for its resource, and destroys it and
 * throws a DeviceRefusedError where it calculates below what the backend needs. `own`: the
 * context is the device's (one per renderer and kind of texels is probed), not the
 * application's (probed each time).
 */
export async function requireCapable(device, backend, resource, own) {
    const { version, texels } = device.target;
    const key = own ? `${backend} ${texels} ${device.name}` : null;
    let shortfalls;
    try {
        shortfalls = await probeDevice(backend, key, version === 2, (inputs) => runProbe(device, inputs));
    } catch (error) {
        device.destroy();
        throw error;
    }
    if (shortfalls.length > 0) {
        device.destroy();
        throw new DeviceRefusedError(resource, backend, device.name, shortfalls);
    }
}
