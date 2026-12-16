// Runs Vulkan cases (cases/vulkan/) in Node, each as a test of its own, through the "vulkan"
// backend: node:ffi (Node 26.9 or later) and a GPU with Vulkan 1.3, lavapipe's in software too.
// Where Node has no node:ffi (CI's Node 24) they are skipped, with the reason, strict runs too;
// where it has and Vulkan finds no device, a strict run fails (tests/helpers/strict.js): CI runs
// them on Node 26 on lavapipe, which it installs. Each group of cases has a test file
// of its own (vulkan-*.test.js), so that the test runner runs the groups side by side. The cases
// of "webgpu" that run on any GPU backend (cases/webgpu/, with `shared`) run here on "vulkan":
// gpuBackend says so, and they get the devices they take, { device, plain }, as there: one
// opened with every optional feature, one with none.

import { after, test } from "node:test";
import vulkan from "../../src/backend/vulkan/index.js";
import { driverHint, openInstance } from "../../src/backend/vulkan/device/instance.js";
import { hasFfi } from "../../src/backend/vulkan/driver/index.js";
import { CaseSkipped, gpuBackend } from "../cases/webgpu/checks.js";
import { requireOnStrict } from "../helpers/strict.js";

// Why the cases skip here, or false where Vulkan has a GPU.
async function skipReason() {
    if (await vulkan.isAvailable()) {
        return false;
    }
    const { missing } = await openInstance();
    return `no Vulkan device here: ${missing ?? `Vulkan finds no GPU of Vulkan 1.3; it needs ${driverHint()}`}`;
}

// The devices of a GPU case: { device, plain, close() }.
async function openDevices() {
    const device = await vulkan.createDevice({ "resource": "test-gpu", "options": {} });
    const plain = await vulkan.createDevice({ "resource": "test-gpu-32", "options": { "features": [] } });
    return {
        device,
        plain,
        close() {
            device.destroy();
            plain.destroy();
        }
    };
}

/** Runs cases; with `shared`, cases of "webgpu" (cases/webgpu/) on "vulkan". */
export async function runCases(cases, { shared = false } = {}) {
    const skip = await skipReason();
    requireOnStrict("a Vulkan device, in a Node that has node:ffi", hasFfi() && skip ? skip : null);
    // Cases written for any backend that runs SPIR-V take the runner's (cases/vulkan/).
    gpuBackend.name = "vulkan";
    let devices = {};
    if (shared && !skip) {
        devices = await openDevices();
        after(() => devices.close());
    }
    for (const { name, run } of cases) {
        // A case the device cannot run (skipCase()) is skipped, with its reason.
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
