// The page of browser.mjs: trains a benchmark of workloads.mjs on a backend of this browser, with
// the samples that browser.mjs serves, and times it as train.mjs does (gradweaver.mjs). It sets
// window.environment (the library, the browser, the WebGL renderer) and window.runBenchmark(name,
// backend, { steps, runs }), which resolves to measure()'s result, or { skipped } where the
// backend is not available. "webgl:bytes" is "webgl" with its values packed into bytes;
// "webgl2:shared" and "webgl:shared" compute in a context made as an application makes its own
// (the `device` option), which the device sets its state in before each draw.

import gw from "../../../dist/gradweaver.mjs";
import { rendererName, samplesOf } from "./browser-samples.mjs";
import { measure } from "../shared/gradweaver.mjs";
import { BENCHMARKS } from "../shared/workloads.mjs";

window.runBenchmark = async (name, which, settings) => {
    const [backend, variant] = which.split(":");
    if (!(await gw.backend.isAvailable(backend))) {
        return { "skipped": `"${backend}" is not available in this browser` };
    }
    const samples = await samplesOf(name);
    const resource = await gw.backend.addResource(variant === "shared"
        ? { backend, "device": new OffscreenCanvas(1, 1).getContext(backend) }
        : { backend, ...(variant ? { "options": { "texels": variant } } : {}) });
    try {
        return await measure(gw, BENCHMARKS[name], samples, resource, settings);
    } catch (error) {
        return { "skipped": `failed: ${error.message}` };
    } finally {
        await gw.backend.removeResource(resource);
    }
};

window.environment = { "library": gw.version, "browser": navigator.userAgent, "renderer": rendererName() };
