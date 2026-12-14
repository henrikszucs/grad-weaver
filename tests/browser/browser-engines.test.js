// Every browser page in Firefox and in WebKit, Safari's engine (Playwright's: npx playwright
// install firefox webkit; each skipped without its browser), as the other browser tests open them
// in Chromium: the CPU backends, the WebGPU cases where the engine gives an adapter (headless on
// Windows neither does, and they skip, under GRADWEAVER_STRICT too), and the WebGL cases. A file of its own, so that the test
// runner runs it beside Chromium's; the two engines one after the other, since together with
// Chromium's tests they would load a machine of a few cores beyond what the tests' time limits
// allow.

import { pageTest } from "./browser-pages.js";

for (const engine of ["firefox", "webkit"]) {
    for (const page of ["threads", "remote", "memories", "webgpu", "webgl"]) {
        pageTest(page, { engine, "optional": page === "webgpu" });
    }
}
