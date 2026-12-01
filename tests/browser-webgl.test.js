// The "webgl2" and "webgl" backends in a browser, driven by Playwright: the cases of webgl-cases/,
// each on both backends, on the GPU and on SwiftShader (Chromium's software GPU, which CI has).
// WebGL exists only in browsers, so this is where its cases run.

import { test } from "node:test";
import { runCases } from "./browser-pages.js";

const WEBGL = [
    ["GPU", []],
    ["SwiftShader", ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]]
];
for (const [label, args] of WEBGL) {
    test(`the WebGL cases in a browser, on "webgl2" and "webgl" (${label})`, { "timeout": 15 * 60 * 1000 }, (context) => runCases(context, "webgl.html", args,
        (outcome) => `renderers: ${Object.entries(outcome.renderers).map(([backend, kind]) => `${backend} ${kind}`).join(", ")}`));
}
