// Runs GPU cases (cases/webgpu/) in Node, through the "webgpu" package (Dawn), each as a test of
// its own. They need an adapter: a GPU, or on Linux a software Vulkan driver (Mesa's lavapipe,
// which CI installs, so that they run there under GRADWEAVER_STRICT, which fails them without
// one). Where there is none they are skipped (tests/browser/browser-webgpu.test.js still runs them on
// SwiftShader, Chromium's software GPU). Each group of cases has a test file of its own
// (webgpu-*.test.js), so that the test runner runs the groups side by side.

import { after, test } from "node:test";
import { requireOnStrict } from "../helpers/strict.js";
import { openDevices } from "../cases/webgpu/checks.js";

export async function runCases(cases) {
    const devices = await openDevices();
    const skip = devices.skipped ?? false;
    requireOnStrict("WebGPU in Node (Dawn; on Linux, Vulkan)", devices.skipped ?? null);
    after(() => devices.close?.());
    for (const { name, run } of cases) {
        test(name, { skip }, () => run(devices));
    }
}
