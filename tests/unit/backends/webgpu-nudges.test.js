// How a WebGPU device keeps its queue moving while reads wait (src/backend/webgpu/device/nudges.js),
// with a stand-in queue that counts submits: the first nudge comes in well under the millisecond
// of a timer, nudges are spaced, none is made where the device sent work itself, and they end
// when the reads settle. And nextTask() (src/backend/gpu/tasks.js), which the waits yield through.

import assert from "node:assert/strict";
import { test } from "node:test";
import { nextTask } from "../../../src/backend/gpu/tasks.js";
import { Nudges } from "../../../src/backend/webgpu/device/nudges.js";

function standIn() {
    const commands = { "submits": 0 };
    const queue = { "nudges": [], submit(buffers) {
        assert.deepEqual(buffers, []);
        this.nudges.push(performance.now());
    } };
    return { queue, commands, "nudges": new Nudges(queue, commands) };
}

function settleable() {
    let resolve;
    const promise = new Promise((done) => {
        resolve = done;
    });
    return { promise, resolve };
}

async function waitMs(ms) {
    const start = performance.now();
    while (performance.now() - start < ms) {
        await nextTask();
    }
}

test("a waiting read is nudged within a fraction of a millisecond, and nudges stop once it settles", async () => {
    // The fastest of a few reads, so that a busy machine does not fail it.
    const firsts = [];
    for (let k = 0; k < 5; k++) {
        const { queue, nudges } = standIn();
        const read = settleable();
        const start = performance.now();
        nudges.during(read.promise);
        while (queue.nudges.length === 0 && performance.now() - start < 50) {
            await nextTask();
        }
        assert.ok(queue.nudges.length > 0, "no nudge within 50 ms");
        firsts.push(queue.nudges[0] - start);
        read.resolve();
        await read.promise;
    }
    const first = Math.min(...firsts);
    assert.ok(first < 0.4, `the first nudge came after ${first.toFixed(2)} ms at best, as a timer's would (0.7 to 1 ms in Node)`);
    const { queue, nudges } = standIn();
    const read = settleable();
    nudges.during(read.promise);
    await waitMs(3);
    read.resolve();
    await read.promise;
    await nextTask();
    const made = queue.nudges.length;
    // Spaced: at most one per 0.1 ms, with some slack for the clock.
    assert.ok(made <= 3 / 0.1 + 2, `${made} nudges in 3 ms`);
    await waitMs(3);
    assert.equal(queue.nudges.length, made, "nudges went on after the read settled");
});

test("no nudge is made while the device sends work of its own", async () => {
    const { queue, commands, nudges } = standIn();
    const read = settleable();
    nudges.during(read.promise);
    const start = performance.now();
    while (performance.now() - start < 3) {
        commands.submits += 1;
        await nextTask();
    }
    read.resolve();
    await read.promise;
    assert.equal(queue.nudges.length, 0);
});

test("stop() ends the nudges, and a later read starts them again", async () => {
    const { queue, nudges } = standIn();
    nudges.during(new Promise(() => {}));
    nudges.stop();
    await waitMs(2);
    assert.equal(queue.nudges.length, 0);
    const read = settleable();
    nudges.during(read.promise);
    await waitMs(2);
    assert.ok(queue.nudges.length > 0);
    read.resolve();
    await read.promise;
    nudges.stop();
});

test("nextTask() resolves in a following task, in order", async () => {
    const order = [];
    const done = Promise.all([nextTask().then(() => order.push(1)), nextTask().then(() => order.push(2))]);
    order.push(0);
    await done;
    assert.deepEqual(order, [0, 1, 2]);
});
