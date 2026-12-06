// The "webgpu" backend in a browser, driven by Playwright: the cases of webgpu-cases/ (and a check
// of the built bundle), from this repository served on localhost (WebGPU needs a secure context).
// Each case becomes a subtest. Two configurations: GPU, the headless browser on the machine's GPU
// (skipped without one); and SwiftShader, Chromium's software GPU, which needs no GPU, so it also
// runs on CI (where GRADWEAVER_STRICT makes it fail rather than skip without an adapter), and has no
// "shader-f16", so it also covers storing everything in 32 bits.

import { pageTest } from "./browser-pages.js";

pageTest("webgpu", { "label": "GPU", "optional": true });
pageTest("webgpu", { "label": "SwiftShader", "args": ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader", "--use-webgpu-adapter=swiftshader"] });
