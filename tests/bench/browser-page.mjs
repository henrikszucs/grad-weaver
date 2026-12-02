// The page of browser.mjs: trains a benchmark of workloads.mjs on a backend of this browser, with
// the samples that browser.mjs serves, and times it as train.mjs does (gradweaver.mjs). It sets
// window.environment (the library, the browser, the WebGL renderer) and window.runBenchmark(name,
// backend, { steps, runs }), which resolves to measure()'s result, or { skipped } where the
// backend is not available. "webgl:bytes" is "webgl" with its values packed into bytes.

import gw from "../../dist/gradweaver.mjs";
import { rendererName, samplesOf } from "./browser-samples.mjs";
import { measure } from "./gradweaver.mjs";
import { BENCHMARKS } from "./workloads.mjs";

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
