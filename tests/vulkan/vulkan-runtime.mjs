// Runs groups of Vulkan cases (cases/vulkan/) in whichever runtime starts it, without a test
// runner: for Deno and Bun, whose FFIs the "vulkan" backend reaches Vulkan with as it does with
// Node's (src/backend/gpu/ffi.js). tests/vulkan/vulkan-runtimes.test.js starts it as
//   deno run --allow-all tests/vulkan/vulkan-runtime.mjs device tensors ...
//   bun tests/vulkan/vulkan-runtime.mjs device tensors ...
// It prints a line per case ("pass", "skip" or "fail" and its name, then a fail's error) and last
// a line of JSON, { pass, skip, fail, missing }, missing being why Vulkan cannot be reached here.

import vulkan from "../../src/backend/vulkan/index.js";
import { openInstance } from "../../src/backend/vulkan/device/instance.js";
import { CaseSkipped, gpuBackend } from "../cases/webgpu/checks.js";

const GROUPS = {
    "compiler": () => import("../cases/vulkan/compiler.js"),
    "device": () => import("../cases/vulkan/device.js"),
    "elementwise": () => import("../cases/vulkan/elementwise.js"),
    "ends": () => import("../cases/vulkan/ends.js"),
    "products": () => import("../cases/webgpu/products.js"),
    "tensors": () => import("../cases/vulkan/tensors.js")
};

const argv = globalThis.Deno?.args ?? globalThis.process.argv.slice(2);
// Cases written for any backend that runs SPIR-V take the runner's (cases/vulkan/).
gpuBackend.name = "vulkan";
const summary = { "pass": 0, "skip": 0, "fail": 0, "missing": null };
if (await vulkan.isAvailable()) {
    for (const group of argv) {
        const { cases } = await GROUPS[group]();
        for (const { name, run } of cases) {
            try {
                await run({});
                summary.pass++;
                console.log(`pass ${group}: ${name}`);
            } catch (error) {
                const skipped = error instanceof CaseSkipped;
                summary[skipped ? "skip" : "fail"]++;
                console.log(`${skipped ? "skip" : "fail"} ${group}: ${name}${skipped ? ` (${error.message})` : `\n${error.stack ?? error}`}`);
            }
        }
    }
} else {
    summary.missing = (await openInstance()).missing ?? "Vulkan finds no GPU of Vulkan 1.3";
}
console.log(JSON.stringify(summary));
