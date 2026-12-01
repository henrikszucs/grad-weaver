// The "webgpu" backend in a browser, driven by Playwright: the cases of webgpu-cases/ (and a check
// of the built bundle), from this repository served on localhost (WebGPU needs a secure context).
// Each case becomes a subtest. Two configurations: GPU, the headless browser on the machine's GPU
// (skipped without one); and SwiftShader, Chromium's software GPU, which needs no GPU, so it also
// runs on CI, and has no "shader-f16", so it also covers storing everything in 32 bits.

import { test } from "node:test";
import { runCases } from "./browser-pages.js";

const WEBGPU = [
    ["GPU", []],
    ["SwiftShader", ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader", "--use-webgpu-adapter=swiftshader"]]
];
for (const [label, args] of WEBGPU) {
    test(`the WebGPU cases in a browser (${label})`, { "timeout": 15 * 60 * 1000 }, (context) => runCases(context, "webgpu.html", args,
        (outcome) => `adapter: ${outcome.adapter || "unknown"}; float16 stored in 16 bits: ${outcome.f16}`));
}
