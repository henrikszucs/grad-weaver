// Runs CUDA cases (cases/cuda/) in Node, each as a test of its own, through the "cuda" backend:
// node:ffi (Node 26.9 or later) and an NVIDIA GPU with a driver of CUDA 13. Where there is none
// they are skipped, with the reason, strict runs too: CI has no NVIDIA GPU. Each group of cases
// has a test file of its own (cuda-*.test.js), so that the test runner runs the groups side by
// side. A case that a device's limits rule out (skipCase() of cases/webgpu/checks.js) is skipped
// with its reason.

import { test } from "node:test";
import cuda from "../../src/backend/cuda/index.js";
import { listGpus } from "../../src/backend/cuda/device/instance.js";
import { CaseSkipped } from "../cases/webgpu/checks.js";

// Why the cases skip here, or false where the driver has a GPU.
async function skipReason() {
    if (await cuda.isAvailable()) {
        return false;
    }
    const gpus = await listGpus();
    return `no CUDA device here: ${gpus.missing ?? "NVIDIA's driver finds no CUDA GPU"}`;
}

/** Runs cases. */
export async function runCases(cases) {
    const skip = await skipReason();
    for (const { name, run } of cases) {
        test(name, { skip }, async (context) => {
            try {
                await run({});
            } catch (error) {
                if (!(error instanceof CaseSkipped)) {
                    throw error;
                }
                context.skip(error.message);
            }
        });
    }
}
