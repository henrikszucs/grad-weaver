// The CPU backends in a browser, driven by Playwright: "js" and "wasm", on one thread and several
// in a page (browser/pages/threads.js), which needs the page to be cross-origin isolated (the server
// sends the two headers that make it so); and a page that trains on a resource of a Web Worker,
// another instance (browser/pages/remote.js); and a "wasm" resource of several WebAssembly
// memories (browser/pages/memories.js). The GPU backends are in browser-webgpu.test.js and
// browser-webgl.test.js; Firefox and WebKit in browser-engines.test.js.
// Needs Playwright's Chromium (npx playwright install chromium), or else Microsoft Edge; skipped
// without either.

import { pageTest } from "./browser-pages.js";

pageTest("threads");
pageTest("remote");
pageTest("memories");
