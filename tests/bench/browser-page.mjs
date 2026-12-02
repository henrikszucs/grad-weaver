// The page of browser.mjs: trains a benchmark of workloads.mjs on a backend of this browser, with
// the samples that browser.mjs serves, and times it as train.mjs does (gradweaver.mjs). It sets
// window.environment (the library, the browser, the WebGL renderer) and window.runBenchmark(name,
// backend, { steps, runs }), which resolves to measure()'s result, or { skipped } where the
// backend is not available. "webgl:bytes" is "webgl" with its values packed into bytes.

import gw from "../../dist/gradweaver.mjs";
import { measure } from "./gradweaver.mjs";
import { BENCHMARKS } from "./workloads.mjs";

// The samples of a benchmark (see samplesOf() in workloads.mjs), from browser.mjs's payloadOf().
async function samplesOf(name) {
    const buffer = await (await fetch(`/bench-samples/${name}`)).arrayBuffer();
    const length = new DataView(buffer).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
    let offset = 4 + Math.ceil(length / 4) * 4;
    const take = (kind, count) => {
        const array = new (kind === "int32" ? Int32Array : Float32Array)(buffer, offset, count);
        offset += count * 4;
        return array;
    };
    const read = (count) => {
        const xs = take(header.x, count * header.xSize);
        const ys = take(header.y, count * header.ySize);
        return Array.from({ "length": count }, (_, index) => ({
            "x": xs.subarray(index * header.xSize, (index + 1) * header.xSize),
            "y": ys.subarray(index * header.ySize, (index + 1) * header.ySize)
        }));
    };
    const train = read(header.trainCount);
    return { "shape": header.shape, "outputs": header.outputs, "kind": header.kind, "train": (count) => train.slice(0, count), "test": read(header.testCount) };
}

// The renderer of WebGL in this browser, as it names itself.
function rendererName() {
    const gl = document.createElement("canvas").getContext("webgl2") ?? document.createElement("canvas").getContext("webgl");
    if (!gl) {
        return "none";
    }
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    const name = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return name;
}

window.runBenchmark = async (name, which, settings) => {
    const [backend, texels] = which.split(":");
    if (!(await gw.backend.isAvailable(backend))) {
        return { "skipped": `"${backend}" is not available in this browser` };
    }
    const samples = await samplesOf(name);
    const resource = await gw.backend.addResource({ backend, ...(texels ? { "options": { texels } } : {}) });
    try {
        return await measure(gw, BENCHMARKS[name], samples, resource, settings);
    } catch (error) {
        return { "skipped": `failed: ${error.message}` };
    } finally {
        await gw.backend.removeResource(resource);
    }
};

window.environment = { "library": gw.version, "browser": navigator.userAgent, "renderer": rendererName() };
