// The page of resample.mjs --browser: times resizing (resample-cases.mjs) on the backends of a
// browser, from the sources (src/). It sets window.renderer (the WebGL renderer) and
// window.timeResample(backend, filter, settings), which resolves to { columns } (milliseconds,
// null for a column that is another's) or { skipped }.

import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { rendererName } from "../browser/browser-samples.mjs";
import { timeFilter } from "./resample-cases.mjs";

const BACKENDS = { webgl, webgl2, webgpu };

window.timeResample = async (backend, filter, settings) => {
    const module = BACKENDS[backend];
    if (module === undefined || !(await module.isAvailable())) {
        return { "skipped": `"${backend}" is not available in this browser` };
    }
    const device = await module.createDevice({ "resource": `resample-${backend}` });
    try {
        return { "columns": await timeFilter(backend, device, filter, settings) };
    } catch (error) {
        return { "skipped": `failed: ${error.message}` };
    } finally {
        device.destroy();
    }
};

window.renderer = rendererName();
