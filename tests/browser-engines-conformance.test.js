// The conformance sweep (browser-conformance.test.js) in Firefox and in WebKit, Safari's engine
// (Playwright's; each skipped without its browser): on "webgl2" and "webgl", and on "webgpu" where
// the engine gives an adapter (optional, as browser-engines.test.js has it). A file of its own,
// so that the test runner runs it beside the other browser tests; the engines one after the other.

import { pageTest } from "./browser-pages.js";

for (const engine of ["firefox", "webkit"]) {
    pageTest("conformance-webgpu", { engine, "optional": true });
    pageTest("conformance-webgl", { engine });
}
