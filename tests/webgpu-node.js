// Runs GPU cases (webgpu-cases/) in Node, through the "webgpu" package (Dawn), each as a test of
// its own. They need a GPU: where there is none, as on CI runners, they are skipped here
// (tests/browser-webgpu.test.js still runs them on SwiftShader, Chromium's software GPU). Each
// group of cases has a test file of its own (webgpu-*.test.js), so that the test runner runs the
// groups side by side.

import { after, test } from "node:test";
import { openDevices } from "./webgpu-cases/checks.js";

export async function runCases(cases) {
    const devices = await openDevices();
    const skip = devices ? false : "no WebGPU adapter in this runtime";
    after(() => devices?.close());
    for (const { name, run } of cases) {
        test(name, { skip }, () => run(devices));
    }
}
