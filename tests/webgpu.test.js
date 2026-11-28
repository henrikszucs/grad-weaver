// The "webgpu" backend in Node, through the "webgpu" package (Dawn). The cases are in
// webgpu-cases.js, which tests/browser.test.js also runs in a browser.
//
// They need a GPU. Where there is none, as on CI runners, they are skipped here (the browser
// test still runs them on SwiftShader, Chromium's software GPU).

import { after, test } from "node:test";
import { cases, openDevices } from "./webgpu-cases.js";

const devices = await openDevices();
const skip = devices ? false : "no WebGPU adapter in this runtime";
after(() => devices?.close());

for (const { name, run } of cases) {
    test(name, { skip }, () => run(devices));
}
