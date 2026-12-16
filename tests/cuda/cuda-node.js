// Runs CUDA cases (cases/cuda/) in Node, each as a test of its own, through the "cuda" backend:
// node:ffi (Node 26.9 or later) and an NVIDIA GPU with a driver of CUDA 13. Where there is none
// they are skipped, with the reason, strict runs too: CI has no NVIDIA GPU. Each group of cases
// has a test file of its own (cuda-*.test.js), so that the test runner runs the groups side by
// side. A case that a device's limits rule out (skipCase() of cases/webgpu/checks.js) is skipped
// with its reason. The cases of "webgpu" that run on any GPU backend (cases/webgpu/, with
// `shared`) run here on "cuda": gpuBackend says so, and they get the devices they take,
// { device, plain }: two of the GPU, as "cuda" has no optional features to open one without.

import { after, test } from "node:test";
import cuda from "../../src/backend/cuda/index.js";
import { listGpus } from "../../src/backend/cuda/device/instance.js";
import { CaseSkipped, gpuBackend } from "../cases/webgpu/checks.js";

// Why the cases skip here, or false where the driver has a GPU.
async function skipReason() {
    if (await cuda.isAvailable()) {
        return false;
    }
    const gpus = await listGpus();
    return `no CUDA device here: ${gpus.missing ?? "NVIDIA's driver finds no CUDA GPU"}`;
}

// The devices of a GPU case: { device, plain, close() }.
async function openDevices() {
    const device = await cuda.createDevice({ "resource": "test-gpu", "options": {} });
    const plain = await cuda.createDevice({ "resource": "test-gpu-2", "options": {} });
    return {
        device,
        plain,
        close() {
            device.destroy();
            plain.destroy();
        }
    };
}

/** Runs cases; with `shared`, cases of "webgpu" (cases/webgpu/) on "cuda". */
export async function runCases(cases, { shared = false } = {}) {
    const skip = await skipReason();
    // Cases written for any backend that runs SPIR-V take the runner's (cases/vulkan/).
    gpuBackend.name = "cuda";
    let devices = {};
    if (shared && !skip) {
        devices = await openDevices();
        after(() => devices.close());
    }
    for (const { name, run } of cases) {
        test(name, { skip }, async (context) => {
            try {
                await run(devices);
            } catch (error) {
                if (!(error instanceof CaseSkipped)) {
                    throw error;
                }
                context.skip(error.message);
            }
        });
    }
}
