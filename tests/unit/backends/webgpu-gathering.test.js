// The work of submits that do not wait on a WebGPU device, gathered and sent as one submit
// (src/backend/webgpu/device/commands.js gather(), gathering.js), on a GPUDevice made up of what
// they call: sent in order, in one submit, by the next flush, GATHERED_MOST of them or the next
// task; the buffers freed meanwhile destroyed once it is sent; work given up after it leaving it.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Commands } from "../../../src/backend/webgpu/device/commands.js";
import { ErrorScopes } from "../../../src/backend/webgpu/device/error-scopes.js";
import { GATHERED_MOST, Gathering } from "../../../src/backend/webgpu/device/gathering.js";
import { nextTask } from "../../../src/backend/gpu/tasks.js";

// A GPUDevice whose encoders finish into numbered command buffers, whose submits are kept (each
// a list of their numbers), and whose error scopes find nothing.
function madeUpGpu() {
    let made = 0;
    const gpu = {
        "submits": [],
        "queue": {
            submit(buffers) {
                gpu.submits.push(buffers.map((buffer) => buffer.number));
            }
        },
        createCommandEncoder() {
            const number = ++made;
            return {
                beginComputePass: () => ({ end() {} }),
                copyBufferToBuffer() {},
                finish: () => ({ number })
            };
        },
        pushErrorScope() {},
        popErrorScope: () => Promise.resolve(null),
        addEventListener() {}
    };
    return gpu;
}

// A buffer that notes when it is destroyed.
function buffer(destroyed, name) {
    return { destroy: () => destroyed.push(name) };
}

test("work gathered is sent in its order, in one submit, with what is recorded after it", () => {
    const gpu = madeUpGpu();
    const commands = new Commands(gpu);
    for (let k = 0; k < 3; k++) {
        commands.pass();
        commands.gather();
    }
    assert.equal(commands.gathered, 3);
    assert.deepEqual(gpu.submits, [], "nothing is sent while it is gathered");
    commands.encoder();
    commands.flush();
    assert.deepEqual(gpu.submits, [[1, 2, 3, 4]]);
    assert.equal(commands.gathered, 0);
    assert.equal(commands.submits, 1);
    // A gather with nothing recorded adds nothing, and a flush of nothing sends nothing.
    commands.gather();
    commands.flush();
    assert.deepEqual(gpu.submits, [[1, 2, 3, 4]]);
});

test("a buffer freed while work is gathered is destroyed once that work is sent", () => {
    const gpu = madeUpGpu();
    const commands = new Commands(gpu);
    const destroyed = [];
    commands.destroyLater(buffer(destroyed, "before"));
    assert.deepEqual(destroyed, ["before"], "with nothing recorded or gathered, at once");
    commands.pass();
    commands.gather();
    commands.destroyLater(buffer(destroyed, "gathered"));
    assert.deepEqual(destroyed, ["before"]);
    commands.flush();
    assert.deepEqual(destroyed, ["before", "gathered"]);
});

test("work given up after work gathered leaves it to be sent, with the buffers it may use", () => {
    const gpu = madeUpGpu();
    const commands = new Commands(gpu);
    const destroyed = [];
    commands.pass();
    commands.gather();
    commands.destroyLater(buffer(destroyed, "used by the gathered work"));
    commands.pass();
    commands.discard();
    assert.deepEqual(destroyed, [], "still used by the gathered work");
    commands.flush();
    assert.deepEqual(gpu.submits, [[1]], "the work given up is not sent");
    assert.deepEqual(destroyed, ["used by the gathered work"]);
    // Without work gathered, giving up destroys what was freed at once; clear() forgets all.
    commands.pass();
    commands.destroyLater(buffer(destroyed, "recorded"));
    commands.discard();
    assert.deepEqual(destroyed, ["used by the gathered work", "recorded"]);
    commands.pass();
    commands.gather();
    commands.clear();
    commands.flush();
    assert.deepEqual(gpu.submits, [[1]]);
});

test("submits that do not wait are sent GATHERED_MOST at a time, or in the next task", async () => {
    const gpu = madeUpGpu();
    const commands = new Commands(gpu);
    const scopes = new ErrorScopes(gpu, "r");
    let alive = true;
    const gathering = new Gathering(commands, scopes, () => alive);
    for (let k = 0; k < GATHERED_MOST; k++) {
        commands.pass();
        gathering.add();
    }
    assert.deepEqual(gpu.submits, [Array.from({ "length": GATHERED_MOST }, (_, k) => k + 1)], "sent once that many are gathered");
    commands.pass();
    gathering.add();
    commands.pass();
    gathering.add();
    assert.equal(gpu.submits.length, 1);
    await nextTask();
    await nextTask();
    assert.deepEqual(gpu.submits.at(-1), [GATHERED_MOST + 1, GATHERED_MOST + 2], "the rest in the next task");
    // Nothing is sent for a device that is gone.
    commands.pass();
    gathering.add();
    alive = false;
    await nextTask();
    await nextTask();
    assert.equal(gpu.submits.length, 2);
});
