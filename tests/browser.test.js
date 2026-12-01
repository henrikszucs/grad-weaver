// The CPU backends in a browser, driven by Playwright: "js" and "wasm", on one thread and several
// in a page (browser/threads.js), which needs the page to be cross-origin isolated (the server
// sends the two headers that make it so); and a page that trains on a resource of a Web Worker,
// another instance (browser/remote.js). The GPU backends are in browser-webgpu.test.js and
// browser-webgl.test.js. Needs Playwright's Chromium (npx playwright install chromium), or else
// Microsoft Edge; skipped without either.

import { test } from "node:test";
import { checkPage } from "./browser-pages.js";

test("the CPU backends, \"js\" and \"wasm\", on one thread and several in a browser train alike", { "timeout": 5 * 60 * 1000 }, (context) => checkPage(context, "threads.html", "The backends or numbers of threads trained differently."));

test("a page trains on a resource that a Web Worker offers, as on its own, in a browser", { "timeout": 5 * 60 * 1000 }, (context) => checkPage(context, "remote.html", "The worker's resource trained differently from the page's."));
