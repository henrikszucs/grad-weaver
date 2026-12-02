// The "webgl2" and "webgl" backends in a browser, driven by Playwright: the cases of webgl-cases/,
// each on both backends, on the GPU and on SwiftShader (Chromium's software GPU, which CI has).
// WebGL exists only in browsers, so this is where its cases run (and in Firefox and WebKit:
// browser-firefox.test.js, browser-webkit.test.js).

import { pageTest } from "./browser-pages.js";

pageTest("webgl", { "label": "GPU" });
pageTest("webgl", { "label": "SwiftShader", "args": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
