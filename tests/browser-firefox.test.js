// Every browser page in Firefox (Playwright's: npx playwright install firefox; skipped without
// it), as the other browser tests open them in Chromium: the CPU backends, the WebGPU cases where
// Firefox gives an adapter (headless on Windows it does not, and they skip), and the WebGL cases
// on Firefox's own WebGL. A file of its own, so that the test runner runs it beside Chromium's.

import { pageTest } from "./browser-pages.js";

for (const page of ["threads", "remote", "webgpu", "webgl"]) {
    pageTest(page, { "engine": "firefox" });
}
