// Runs groups of CUDA cases (cases/cuda/, and cases/vulkan/ on "cuda") in whichever runtime starts
// it, without a test runner: for Deno and Bun, whose FFIs the "cuda" backend reaches NVIDIA's
// driver with as it does with Node's (src/backend/gpu/ffi.js). tests/cuda/cuda-runtimes.test.js
// starts it as
//   deno run --allow-all tests/cuda/cuda-runtime.mjs device tensors ...
//   bun tests/cuda/cuda-runtime.mjs device tensors ...
// It prints a line per case ("pass", "skip" or "fail" and its name, then a fail's error) and last
// a line of JSON, { pass, skip, fail, missing }, missing being why the driver cannot be reached.

import cuda from "../../src/backend/cuda/index.js";
import { listGpus } from "../../src/backend/cuda/device/instance.js";
import { CaseSkipped, gpuBackend } from "../cases/webgpu/checks.js";

const GROUPS = {
    "device": () => import("../cases/cuda/device.js"),
    "launches": () => import("../cases/cuda/launches.js"),
    "tensors": () => import("../cases/cuda/tensors.js"),
    "compiler": () => import("../cases/vulkan/compiler.js"),
    "elementwise": () => import("../cases/vulkan/elementwise.js"),
    "products": () => import("../cases/vulkan/products.js")
};

const argv = globalThis.Deno?.args ?? globalThis.process.argv.slice(2);
// Cases written for any backend that runs SPIR-V take the runner's (cases/vulkan/).
gpuBackend.name = "cuda";
const summary = { "pass": 0, "skip": 0, "fail": 0, "missing": null };
if (await cuda.isAvailable()) {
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
    const gpus = await listGpus();
    summary.missing = gpus.missing ?? "NVIDIA's driver finds no CUDA GPU here";
}
console.log(JSON.stringify(summary));
