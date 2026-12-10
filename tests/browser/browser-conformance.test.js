// The conformance sweep on the GPU backends in a browser, driven by Playwright (page
// browser/pages/conformance.html): every op of the registry, for every dtype it takes, on "webgpu" and
// on "webgl2" and "webgl" (with floats and with bytes in its textures), compared with the
// interpreter (cases/conformance/gpu.js); each op on each a subtest. On the GPU and on SwiftShader, as
// the GPU cases are (browser-webgpu.test.js, browser-webgl.test.js); in Firefox and WebKit:
// browser-engines-conformance.test.js. A file of its own, so that the test runner runs it beside
// theirs.

import { pageTest } from "./browser-pages.js";

pageTest("conformance-webgpu", { "label": "GPU", "optional": true });
pageTest("conformance-webgpu", { "label": "SwiftShader", "args": ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader", "--use-webgpu-adapter=swiftshader"] });
pageTest("conformance-webgl", { "label": "GPU", "optional": true });
pageTest("conformance-webgl", { "label": "SwiftShader", "args": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
