// Runs Vulkan cases (cases/vulkan/) in Node, each as a test of its own, through the "vulkan"
// backend: node:ffi (Node 26.9 or later) and a GPU with Vulkan 1.3. Where there is none they are
// skipped, with the reason, strict runs too: CI's Node has no node:ffi yet (Linux, lavapipe, comes
// with docs/plans/2026-12-15-linux-native-backends.md, part A). Each group of cases has a test file
// of its own (vulkan-*.test.js), so that the test runner runs the groups side by side.

import { test } from "node:test";
import vulkan from "../../src/backend/vulkan/index.js";
import { openInstance } from "../../src/backend/vulkan/device/instance.js";

// Why the cases skip here, or false where Vulkan has a GPU.
async function skipReason() {
    if (await vulkan.isAvailable()) {
        return false;
    }
    const { missing } = await openInstance();
    return `no Vulkan device here: ${missing ?? "Vulkan finds no GPU of Vulkan 1.3"}`;
}

export async function runCases(cases) {
    const skip = await skipReason();
    for (const { name, run } of cases) {
        test(name, { skip }, () => run());
    }
}
