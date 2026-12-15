// Strict runs: with the environment variable GRADWEAVER_STRICT set (to anything but "" or "0"), as CI
// sets it, the tests fail where they would skip for something that CI is meant to have: a
// browser that Playwright installs (Chromium, Firefox, WebKit), WebGPU on SwiftShader and WebGL
// in them, WebGPU in Node (on a software Vulkan driver, lavapipe, on CI), the built dist/, a
// Python with PyTorch, and a Vulkan device in a Node that has node:ffi (tests/vulkan/
// vulkan-node.js). Without it, as on a developer's machine, what the machine lacks is skipped.
// What CI's runner lacks too stays a skip either way: a GPU (the browser pages on the machine's
// GPU, WebGPU in Firefox and WebKit), and a dataset that is not downloaded.

import { test } from "node:test";

export const STRICT = !["", "0"].includes(process.env.GRADWEAVER_STRICT ?? "");

const HINT = "GRADWEAVER_STRICT is set, so this is a failure, not a skip";

/**
 * Skips the running test for `reason`, or under GRADWEAVER_STRICT fails it. `optional` is true for what
 * a strict run may lack too.
 */
export function skipOrFail(context, reason, optional = false) {
    if (STRICT && !optional) {
        throw new Error(`${reason} (${HINT})`);
    }
    context.skip(reason);
}

/**
 * For a test file whose tests skip themselves with `problem` (a text, or null where nothing is
 * missing): under GRADWEAVER_STRICT, a test of its own that fails with it, named after `what`.
 */
export function requireOnStrict(what, problem) {
    if (STRICT && problem) {
        test(`GRADWEAVER_STRICT: ${what}`, () => {
            throw new Error(`${problem} (${HINT})`);
        });
    }
}
