// The error scopes of a WebGPU device (src/backend/webgpu/device/error-scopes.js), on a GPUDevice
// made up of what they call: work sent without waiting for its check (closeLater(), a submit that
// waits for nothing) is checked with the next check, which gives what it found as its own.

import assert from "node:assert/strict";
import { test } from "node:test";
import { ErrorScopes } from "../../../src/backend/webgpu/device/error-scopes.js";

// A GPUDevice's error scopes: each pop resolves to the next of `findings` (null: nothing found).
function madeUpGpu(findings) {
    const open = [];
    return {
        "open": open,
        pushErrorScope(filter) {
            open.push(filter);
        },
        popErrorScope() {
            open.pop();
            return Promise.resolve(findings.shift() ?? null);
        },
        addEventListener() {}
    };
}

test("what scopes closed for later found is given by the next check", async () => {
    const invalid = { "message": "a buffer that was destroyed was used" };
    // Popped validation first, then out-of-memory: the first closeLater() finds invalid work.
    const gpu = madeUpGpu([invalid, null]);
    const scopes = new ErrorScopes(gpu, "r");
    scopes.open();
    scopes.closeLater();
    assert.equal(gpu.open.length, 0, "the scopes are closed");
    scopes.open();
    await assert.rejects(scopes.close(), (error) => error.message === "WebGPU reported an error on resource \"r\": a buffer that was destroyed was used" && error.cause === invalid);
    // Given once: the check after that finds nothing.
    scopes.open();
    await scopes.close();
});

test("scopes closed for later that found nothing leave nothing for the next check", async () => {
    const gpu = madeUpGpu([]);
    const scopes = new ErrorScopes(gpu, "r");
    for (let k = 0; k < 3; k++) {
        scopes.open();
        scopes.closeLater();
    }
    await new Promise((resolve) => setTimeout(resolve, 0));
    scopes.open();
    await scopes.close();
    // Closing scopes that are not open does nothing.
    scopes.closeLater();
    assert.equal(gpu.open.length, 0);
});

test("running out of memory, found in scopes closed for later, is an OutOfMemoryError at the next check", async () => {
    const exhausted = { "message": "out of memory", "constructor": { "name": "GPUOutOfMemoryError" } };
    const gpu = madeUpGpu([null, exhausted]);
    const scopes = new ErrorScopes(gpu, "r");
    scopes.open();
    scopes.closeLater();
    await assert.rejects(scopes.close(), (error) => error.name === "OutOfMemoryError" && error.cause === exhausted);
});
