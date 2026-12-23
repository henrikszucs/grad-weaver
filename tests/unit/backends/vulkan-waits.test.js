// A "vulkan" device's waits for its work (src/backend/vulkan/device/waits.js;
// docs/plans/done/2026-12-22-vulkan-time-between-kernels.md, step 3), on a driver of the test's own
// (vulkan-recorder.js), with no GPU: a submit whose reads are waited for ends with a barrier and the
// write of its number into a word of host memory, before its barrier to the host; a wait resolves
// once the word has the number, before the semaphore tells, or by the semaphore; every wait of
// several resolves, however the word moves while they are checked; by the semaphore alone where the
// device's endsByWord is false or a tool times the work; the word is compared by its low 32 bits; a
// semaphore that fails, or the device's end, rejects the waits.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Waits } from "../../../src/backend/vulkan/device/waits.js";
import { kinds, recording } from "./vulkan-recorder.js";

// What `promise` has done after `turns` turns of the event loop, in which the waits are polled:
// "resolved", "rejected" or "pending". For a wait that must not end yet.
async function after(promise, turns) {
    let state = "pending";
    promise.then(() => (state = "resolved"), () => (state = "rejected"));
    for (let turn = 0; turn < turns; turn++) {
        await new Promise((resolve) => setImmediate(resolve));
    }
    return state;
}

// What `promise` has done once it settles, or after `ms` milliseconds, the event loop turning
// meanwhile. For a wait that must end: a poller polls on each turn only while its waits are young
// (gpu/polls.js), then by a timer (15.6 ms on Windows), and a loaded machine can stall a test for
// longer than that, so that turns alone would not tell (the eight waits at once failed so once in
// npm test).
async function settled(promise, ms = 5000) {
    let state = "pending";
    promise.then(() => (state = "resolved"), () => (state = "rejected"));
    const end = performance.now() + ms;
    while (state === "pending" && performance.now() < end) {
        await new Promise((resolve) => setImmediate(resolve));
    }
    return state;
}

// A submit of a copy, its reads waited for (`told`).
const sent = ({ commands }, told = true) => {
    commands.copy(1n, 0, 2n, 0, 64);
    return commands.submit(told);
};

// Runs `check(device)` on a device's Commands (recording()'s arguments), which it ends after, so
// that a wait left by a failure does not poll on.
async function withCommands(check, ...settings) {
    const device = recording(...settings);
    try {
        await check(device);
    } finally {
        device.commands.destroy(new Error("done"));
    }
}

test("a submit whose reads are waited for ends with a barrier and the write of its number into the word, before its barrier to the host; one without, without", () => withCommands((device) => {
    sent(device);
    sent(device, false);
    sent(device);
    assert.deepEqual(kinds(device.calls), [
        "between", "copy", "before word", "fill 1", "to host", "submit",
        "between", "copy", "to host", "submit",
        "between", "copy", "before word", "fill 3", "to host", "submit"
    ]);
}));

test("a wait resolves once the word has its submit's number, before the semaphore tells; and by the semaphore, which is read every few polls", () => withCommands(async (device) => {
    const { commands, write, finish } = device;
    const first = commands.until(sent(device));
    assert.equal(await after(first, 40), "pending", "nothing has run");
    write(1);
    assert.equal(await settled(first), "resolved", "the word told it, the semaphore not yet");
    const waited = commands.until(sent(device));
    finish();
    assert.equal(await settled(waited), "resolved", "the semaphore told it, the word not");
    assert.equal(await settled(commands.until(1n)), "resolved", "a wait for a submit that has run");
}));

test("every wait resolves, however the word moves while the waits are checked: eight at once, the GPU writing the next number between any two reads of the word", () => withCommands(async (device) => {
    const { commands, write } = device;
    // The host's reads of the word, each followed by the GPU's write of the next submit's number
    // one time in three (a seeded choice): as on the GPU, which writes it while a poll checks the
    // waits. The semaphore never tells, so that only the word ends them.
    const load = Atomics.load;
    let word = 0;
    let submitted = 0;
    let seed = 7;
    Atomics.load = (array, index) => {
        const value = load(array, index);
        seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
        if (word < submitted && (seed >>> 16) % 3 === 0) {
            word += 1;
            write(word);
        }
        return value;
    };
    try {
        for (let round = 0; round < 40; round++) {
            const waits = Array.from({ "length": 8 }, () => {
                const value = sent(device);
                submitted += 1;
                return commands.until(value);
            });
            const states = await Promise.all(waits.map((wait) => settled(wait)));
            assert.deepEqual(states, Array(8).fill("resolved"), `round ${round}`);
        }
    } finally {
        Atomics.load = load;
    }
}));

for (const [how, settings] of [["the device's endsByWord is false", [null, () => false]], ["a tool times its work", [{ "label": "timed", "record": () => {} }]]]) {
    test(`where ${how}, a wait ends by the semaphore alone, whatever the word says`, () => withCommands(async (device) => {
        const wait = device.commands.until(sent(device));
        device.write(1);
        assert.equal(await after(wait, 40), "pending", "the word has the number");
        device.finish();
        assert.equal(await settled(wait), "resolved", "the semaphore tells");
    }, ...settings));
}

test("the word is compared by its low 32 bits: a number past 2^32 is told by them, an earlier one's word is not its", () => withCommands(async ({ context, write }) => {
    const waits = new Waits(context, () => true);
    try {
        const value = 2n ** 32n + 3n;
        waits.record(1n, value);
        const wait = waits.until(value, 0n, true);
        for (const earlier of [2 ** 32 - 1, 2]) {
            write(earlier, 1);
            assert.equal(await after(wait, 2), "pending", `the word holds ${earlier}`);
        }
        write(3, 1);
        assert.equal(await settled(wait), "resolved");
        assert.equal(await settled(waits.until(value - 1n, 0n, true)), "resolved", "the submit before it has run");
        const later = waits.until(value + 1n, 0n, true);
        assert.equal(await after(later, 4), "pending", "a submit after the last that writes the word waits for the semaphore");
        waits.fail(new Error("done"));
        assert.equal(await after(later, 1), "rejected");
    } finally {
        waits.destroy(new Error("done"));
    }
}));

test("a poll still asked for when the device ends reads nothing of it, neither the word, whose memory is gone, nor the semaphore; a wait after its end rejects", async () => {
    const device = recording();
    const { commands, counts, finish } = device;
    const wait = commands.until(sent(device));
    // The semaphore read outside a poll (as a submit's or a free's reclaim does) ends the wait; the
    // poll's next turn is asked for still, and comes after the device's end.
    finish();
    commands.afterWork(() => {});
    await Promise.resolve();
    const reads = counts.vkGetSemaphoreCounterValue;
    commands.destroy(new Error("removed"));
    assert.equal(await settled(wait), "resolved");
    assert.equal(counts.vkGetSemaphoreCounterValue, reads, "the semaphore, destroyed");
    await assert.rejects(commands.until(5n), /removed/);
});

test("a semaphore that fails (the device lost) rejects the waits, which poll the word; the device's end rejects them and frees the word", async () => {
    const device = recording();
    const { commands, state } = device;
    state.failing = true;
    const lost = commands.until(sent(device));
    await assert.rejects(lost, /vkGetSemaphoreCounterValue failed/);
    state.failing = false;
    const pending = commands.until(sent(device));
    const freed = state.freed;
    commands.destroy(new Error("removed"));
    await assert.rejects(pending, /removed/);
    assert.equal(state.freed, freed + 1, "the word's memory");
});
