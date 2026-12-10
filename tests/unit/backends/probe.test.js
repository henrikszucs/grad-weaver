// The probe of GPU devices (src/backend/gpu/probe.js) on the host: its inputs, the verdict on
// what a device reads back, the cache of devices already measured, its run through a device that
// stands in for one, and the error that refuses a device. The probe on devices runs in
// cases/webgpu/probe.js and cases/webgl/probe.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CHECKS, COUNT, SEGMENT, alterProbes, probeDevice, probeInputs, probeOrRefuse, shortfallsOf } from "../../../src/backend/gpu/probe.js";
import { toHalf } from "../../cases/webgpu/checks.js";

const OPS = { "mul": (a, b) => a * b, "add": (a, b) => a + b, "div": (a, b) => a / b, "sub": (a, b) => a - b, "index": (a, b, i) => a + i };

// What a device that calculates as the backend needs reads back.
function exact(specials) {
    const { a, b } = probeInputs(specials);
    return Float32Array.from({ "length": COUNT }, (_, i) => OPS[CHECKS[Math.floor(i / SEGMENT)].op](a[i], b[i], i));
}

const named = (shortfalls) => shortfalls.map((line) => line.split(":")[0]);

test("the probe's inputs are float32 numbers, the same each time, with NaN, the infinities and -0 only where the backend promises them", () => {
    const promised = probeInputs(true);
    assert.deepEqual(probeInputs(true), promised);
    assert.equal(promised.a.length, COUNT);
    const special = (value) => !Number.isFinite(value) || Object.is(value, -0);
    assert.ok([...promised.a, ...promised.b].some(special));
    const plain = probeInputs(false);
    assert.ok(![...plain.a, ...plain.b].some(special));
    // The checks of whole numbers and indices take numbers above 2^23, where float16 has none.
    assert.ok(plain.a.some((value) => value > 2 ** 23 && Number.isInteger(value)));
});

test("a device that calculates as the backend needs gets nothing wrong", () => {
    assert.deepEqual(shortfallsOf(exact(true), true), []);
    assert.deepEqual(shortfallsOf(exact(false), false), []);
});

test("a device at half precision gets its arithmetic, whole numbers and indices wrong, each named once with its first mismatch", () => {
    const shortfalls = shortfallsOf(exact(true).map(toHalf), true);
    assert.deepEqual(named(shortfalls), ["float32 multiplication", "float32 addition", "float32 division", "whole numbers up to 2^24", "elements past 2048, each read and written where it is"]);
    assert.match(shortfalls[0], /^float32 multiplication: [\d.]+ × [\d.]+ gave [\d.]+, not [\d.]+ \(about 1[01] bits of precision, where 24 are needed\)$/);
    assert.match(shortfalls[3], /^whole numbers up to 2\^24: \d+ - \d+ gave \d+, not \d+$/);
    assert.match(shortfalls[4], /^elements past 2048, each read and written where it is: element 6144 gave \d+, not \d+$/);
    // Where the backend does not promise specials, their segments check the plain arithmetic.
    assert.deepEqual(named(shortfallsOf(exact(false).map(toHalf), false)), named(shortfalls));
});

test("a device that loses NaN, the infinities or -0 is refused only where the backend promises them", () => {
    const flushed = exact(true).map((value) => (Number.isFinite(value) ? value + 0 : 0));
    const shortfalls = shortfallsOf(flushed, true);
    assert.deepEqual(named(shortfalls), ["NaN, the infinities and -0 through addition", "NaN, the infinities and -0 through multiplication"]);
    assert.match(shortfalls[0], /^NaN, the infinities and -0 through addition: Infinity \+ 1 gave 0, not Infinity$/);
    assert.deepEqual(shortfallsOf(exact(false).map((value) => value + 0), false), []);
});

test("a device that reads an element past 2048 from its neighbour is refused for it", () => {
    const results = exact(false);
    const shifted = results.map((value, i) => (i > 2048 && i % 2 === 1 ? results[i - 1] : value));
    const shortfalls = shortfallsOf(shifted, false);
    assert.ok(named(shortfalls).includes("elements past 2048, each read and written where it is"));
    assert.ok(shortfalls.some((line) => /^elements past 2048, each read and written where it is: element 6145 gave 16771071, not 16771070$/.test(line)));
});

test("a device of the resource's own is measured once per key, the application's each time, and alterProbes() changes what is checked", async () => {
    let runs = 0;
    const run = async (inputs) => {
        runs++;
        assert.deepEqual(inputs, probeInputs(true));
        return exact(true);
    };
    assert.deepEqual(await probeDevice("webgpu", "test probe key", true, run), []);
    assert.deepEqual(await probeDevice("webgpu", "test probe key", true, run), []);
    assert.equal(runs, 1);
    await probeDevice("webgpu", null, true, run);
    await probeDevice("webgpu", null, true, run);
    assert.equal(runs, 3);
    const seen = [];
    alterProbes((backend, results) => {
        seen.push(backend);
        return results.map(toHalf);
    });
    try {
        assert.equal((await probeDevice("webgpu", "test probe key", true, run)).length, 5);
    } finally {
        alterProbes(null);
    }
    assert.deepEqual(seen, ["webgpu"]);
    assert.equal(runs, 3);
    assert.deepEqual(await probeDevice("webgpu", "test probe key", true, run), []);
});

test("DeviceRefusedError names the resource, the backend, the device and what it got wrong", () => {
    const error = new gw.errors.DeviceRefusedError("gpu0", "webgl", "Apple GPU", ["float32 addition: 1 + 2 gave 4, not 3"]);
    assert.ok(error instanceof gw.errors.GradWeaverError);
    assert.equal(error.name, "DeviceRefusedError");
    assert.equal(error.resource, "gpu0");
    assert.equal(error.backend, "webgl");
    assert.equal(error.device, "Apple GPU");
    assert.deepEqual(error.shortfalls, ["float32 addition: 1 + 2 gave 4, not 3"]);
    assert.match(error.message, /^Resource "gpu0" was refused: Apple GPU calculates below what the "webgl" backend needs:\n- float32 addition: 1 \+ 2 gave 4, not 3\nThe backend "auto" passes over such a device\.$/);
});

// A device that records what the probe asks of it, and reads back `results(a, b)` from what was
// written; `compiled()` rejects where `fails`.
function standIn(results, fails = false) {
    const calls = [];
    const written = [];
    let made = 0;
    const device = {
        "name": "a stand-in",
        "byteLength": (dtype, count) => 4 * count,
        "allocate": () => made++,
        "write": (buffer, values) => {
            written[buffer] = values;
        },
        "compiled": async () => {
            calls.push("compiled");
            if (fails) {
                throw new Error("the shader did not compile");
            }
        },
        "read": async (buffer) => {
            calls.push(`read ${buffer}`);
            return results(written[0], written[1]);
        },
        "submit": async () => calls.push("submit"),
        "free": (buffer) => calls.push(`free ${buffer}`),
        "destroy": () => calls.push("destroy")
    };
    // The backend's part: compiles and queues one dispatch.
    const compute = async (on, buffers) => {
        await on.compiled();
        calls.push(`dispatch ${buffers.join(" ")}`);
    };
    return { device, calls, compute };
}

test("probeOrRefuse() runs the shader through the device's buffers, frees them, and destroys a device it refuses or that fails", async () => {
    const options = { "backend": "webgpu", "resource": "gpu0", "key": null, "specials": true };
    const passes = standIn(() => exact(true));
    await probeOrRefuse(passes.device, options, passes.compute);
    assert.deepEqual(passes.calls, ["compiled", "dispatch 0 1 2", "read 2", "submit", "free 0", "free 1", "free 2"]);

    const halved = standIn(() => exact(true).map(toHalf));
    await assert.rejects(probeOrRefuse(halved.device, options, halved.compute), (error) => error instanceof gw.errors.DeviceRefusedError
        && error.resource === "gpu0" && error.backend === "webgpu" && error.device === "a stand-in" && error.shortfalls.length === 5);
    assert.deepEqual(halved.calls.slice(-1), ["destroy"]);

    const failing = standIn(() => exact(true), true);
    await assert.rejects(probeOrRefuse(failing.device, options, failing.compute), /the shader did not compile/);
    assert.deepEqual(failing.calls, ["compiled", "free 0", "free 1", "free 2", "destroy"]);
});
