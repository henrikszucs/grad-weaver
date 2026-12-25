// Fixed bugs of the "webgpu" backend that show without a GPU, on stand-ins of WebGPU's objects:
// the shaders made to serve any batch size, the device's pipelines, and what "auto" takes.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Pipelines } from "../../../src/backend/webgpu/device/pipelines.js";
import { generalPasses } from "../../../src/backend/webgpu/kernels/batch-sizes.js";

// A fixed bug: whether a number stands on a line that must stay constant was asked of the text
// since the number before it, so that a batch size behind another number of a `const` line became
// a parameter, which WGSL refuses in a const.
test("a batch size that follows another number on a constant's line stays a constant", () => {
    const source = (first) => (batch) => [
        "@group(0) @binding(0) var<storage, read_write> result: array<f32>;",
        first(batch),
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3<u32>) {",
        `    if (id.x < ${12 * batch}u) { result[id.x] = f32(shape.y); }`,
        "}"
    ].join("\n");
    const general = (text) => generalPasses({ "pipelineLimit": 512 }, 32, (batch = 32) => ({ "passes": [{ "source": text(batch), "inputs": [], "result": true }] }))[0].general;
    assert.equal(general(source((batch) => `const shape = vec2<u32>(12u, ${batch}u);`)), null);
    // Without such a line, the numbers that differ are read from the parameters.
    const free = general(source(() => "const shape = vec2<u32>(12u, 5u);"));
    assert.match(free.text(1, 0), /if \(id\.x < parameters\[0\]\)/);
});

// A fixed bug: a pipeline that failed to compile stayed the answer for its source for as long as
// the device lived, also where it had failed for another reason than its source.
test("a source whose pipeline failed to compile is compiled again when it is asked for again", async () => {
    let calls = 0;
    const gpu = {
        "createShaderModule": () => ({}),
        "createComputePipelineAsync": () => (++calls === 1 ? Promise.reject(new Error("internal failure")) : Promise.resolve({ "compiled": true }))
    };
    const pipelines = new Pipelines(gpu, { "run": (work) => work() }, "gpu-0");
    const first = pipelines.get("source");
    await pipelines.compiled();
    assert.throws(() => pipelines.of(first), /WebGPU reported an error on resource "gpu-0": internal failure/, "what holds the handle is told");
    const second = pipelines.get("source");
    await pipelines.compiled();
    assert.deepEqual(pipelines.of(second), { "compiled": true });
    assert.equal(pipelines.get("source"), second, "and a compiled one is kept");
    assert.equal(calls, 2);
});

// A fixed gap: "auto" took "webgpu" on an adapter that runs on the CPU (WebGPU may give a fallback
// adapter), where "wasm" is faster; the WebGL backends passed over their software renderers already.
test("\"auto\" passes over WebGPU on a software adapter, which runs when asked for by name", async () => {
    const info = { "vendor": "google", "architecture": "swiftshader", "device": "", "description": "SwiftShader Device (Subzero)", "isFallbackAdapter": true };
    Object.defineProperty(globalThis, "navigator", { "value": { "gpu": { "requestAdapter": async () => ({ info }) } }, "configurable": true });
    const { "default": webgpu } = await import("../../../src/backend/webgpu/index.js");
    assert.equal(await webgpu.isAvailable({ "auto": true }), false);
    assert.equal(await webgpu.isAvailable(), true);
    info.isFallbackAdapter = false;
    Object.assign(info, { "vendor": "nvidia", "architecture": "ampere", "description": "NVIDIA GeForce RTX 3090" });
    assert.equal(await webgpu.isAvailable({ "auto": true }), true);
});
