// The test cases of the "webgl2" and "webgl" backends, which run only in a browser
// (tests/browser/browser-webgl.test.js, with Playwright, page browser/pages/webgl.html): they import only from
// src/ and use nothing of Node (nor `using` declarations). Each case is { name, run(devices) },
// run on each configuration (CONFIGURATIONS), where `devices` is { device, single, backend, options,
// label }: two devices of the backend, the second drawing one output at a time, and the
// configuration's options and label. They share the checks of the WebGPU cases
// (cases/webgpu/checks.js). New cases go into the file of their group.

import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import { cases as attention } from "./attention.js";
import { cases as composite } from "./composite.js";
import { cases as computationModels } from "../webgpu/computation-models.js";
import { cases as computationTraining } from "../webgpu/computation-training.js";
import { cases as computations } from "../webgpu/computations.js";
import { cases as dtypes } from "./dtypes.js";
import { cases as edgeCases } from "./edge-cases.js";
import { cases as fallback } from "../webgpu/fallback.js";
import { cases as handedSteps } from "../webgpu/handed-steps.js";
import { cases as indices } from "./indices.js";
import { cases as keptWork } from "../webgpu/kept-work.js";
import { cases as kernels } from "./kernels.js";
import { cases as math } from "./math.js";
import { cases as mathEdgeCases } from "../webgpu/math-edge-cases.js";
import { cases as models } from "./models.js";
import { cases as nestedModels } from "../webgpu/nested-models.js";
import { cases as packed } from "./packed.js";
import { cases as pixels } from "./pixels.js";
import { cases as precision } from "../webgpu/precision.js";
import { cases as probe } from "./probe.js";
import { cases as shared } from "./shared.js";
import { unlessRefused } from "../webgpu/checks.js";
import { cases as stepEdgeCases } from "../webgpu/step-edge-cases.js";
import { cases as tensors } from "./tensors.js";
import { cases as training } from "./training.js";

// A case of the groups below that opens a resource of its own (`ownResource`) runs in the last
// configuration alone, after the cases on that configuration's devices: each run opens a context,
// and the contexts of the configurations before count against the last's (a full run of the
// browser category lost the devices of "webgl bytes" in WebKit, from the step cases on).
const inLastConfiguration = (list) => list.map((each) => (each.ownResource ? {
    ...each,
    "run": (devices) => (devices.label === CONFIGURATIONS.at(-1).label ? each.run(devices) : { "skipped": `it opens a resource of its own, and runs in the "${CONFIGURATIONS.at(-1).label}" configuration alone` })
} : each));

// The step cases, the math edge cases, the fallback, the precision and the kept work's cases (shared with the WebGPU cases) come before the groups that open contexts of their own (models.js and after):
// a browser keeps only a few contexts and loses the oldest, the one of these cases' devices (WebKit
// counts those of removed resources too, until they are collected). The kept work's last case
// opens one of its own, and so comes last of them, in the last configuration alone.
export const cases = [...kernels, ...composite, ...attention, ...packed, ...dtypes, ...indices, ...math, ...training, ...stepEdgeCases, ...mathEdgeCases, ...fallback, ...precision, ...inLastConfiguration(keptWork), ...models, ...shared, ...tensors, ...handedSteps, ...computations, ...inLastConfiguration(computationModels), ...inLastConfiguration(computationTraining), ...inLastConfiguration(nestedModels), ...pixels, ...probe, ...edgeCases];

// The backends the cases run on, by name.
export const BACKENDS = { "webgl2": webgl2, "webgl": webgl };

// What the cases run on: each backend, and "webgl" holding values in bytes, as on WebGL 1 that
// cannot render to float textures (forced here on one that can).
export const CONFIGURATIONS = [
    { "label": "webgl2", "backend": "webgl2", "options": {} },
    { "label": "webgl", "backend": "webgl", "options": {} },
    { "label": "webgl bytes", "backend": "webgl", "options": { "texels": "bytes" } }
];

// The devices of a configuration that a case runs on, or { skipped } where its backend is not
// available here, or its device is refused (WebKit's WebGL 1, which calculates at half precision).
export async function openDevices({ label, backend, options }) {
    const module = BACKENDS[backend];
    if (!(await module.isAvailable())) {
        return { "skipped": `the "${backend}" backend is not available in this browser` };
    }
    return unlessRefused(async () => {
        const device = await module.createDevice({ "resource": `test-${label}`, options });
        const single = await module.createDevice({ "resource": `test-${label}-single`, "options": { ...options, "drawBuffers": 1 } }).catch((error) => {
            device.destroy();
            throw error;
        });
        return {
            device,
            single,
            backend,
            options,
            label,
            close() {
                device.destroy();
                single.destroy();
            }
        };
    });
}
