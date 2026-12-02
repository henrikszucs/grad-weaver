// Every browser page in WebKit, Safari's engine (Playwright's: npx playwright install webkit;
// skipped without it), as the other browser tests open them in Chromium: the CPU backends, the
// WebGPU cases where WebKit has WebGPU (Playwright's WebKit on Windows does not, and they skip),
// and the WebGL cases. A file of its own, so that the test runner runs it beside Chromium's.

import { pageTest } from "./browser-pages.js";

for (const page of ["threads", "remote", "webgpu", "webgl"]) {
    pageTest(page, { "engine": "webkit" });
}
