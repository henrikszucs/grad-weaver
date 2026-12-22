// A "vulkan" device's runs of dispatches, recorded once and replayed
// (src/backend/vulkan/device/replays.js; docs/plans/done/2026-12-22-vulkan-time-between-kernels.md,
// step 4), on a driver of the test's own (vulkan-recorder.js), with no GPU: the dispatches between
// two other commands are recorded into the command buffer the first time they are seen, into a
// secondary command buffer of their own the second time, and only executed from there after that,
// with the barriers at its edges that what they touch needs; a run that differs in anything is
// recorded again; a timed dispatch is recorded at once; a run forgotten has its command buffer
// freed once the work that may execute it has run.

import assert from "node:assert/strict";
import { test } from "node:test";
import { constants, kinds, OTHER_PIPELINE, PIPELINE, range, recording } from "./vulkan-recorder.js";

// A step as a plan runs it: a copy in, two dispatches (the second reads what the first wrote), a
// copy out; what it recorded, as text (kinds()).
function step({ commands, calls, secondaries }) {
    const from = calls.length;
    commands.copy(1n, 0, 2n, 0, 64);
    commands.dispatch(PIPELINE, constants(1n), [1, 1, 1], { "reads": [range(2n, 0, 64)], "writes": [range(3n, 0, 64)] });
    commands.dispatch(OTHER_PIPELINE, constants(2n), [1, 1, 1], { "reads": [range(3n, 0, 64)], "writes": [range(4n, 0, 64)] });
    commands.copy(4n, 0, 5n, 0, 64);
    commands.submit();
    return kinds(calls.slice(from), secondaries);
}

test("a run of dispatches is recorded into the command buffer the first time, into a secondary command buffer of its own the second, and only executed from there after that", () => {
    const device = recording();
    assert.deepEqual(step(device), ["between", "copy", "between", "dispatch 1", "between", "dispatch 1", "between", "copy", "to host", "submit"]);
    assert.deepEqual(step(device), [
        "between", "copy",
        "secondary: dispatch 1", "secondary: between", "secondary: dispatch 1",
        "between", "execute", "between", "copy", "to host", "submit"
    ]);
    for (let round = 0; round < 3; round++) {
        assert.deepEqual(step(device), ["between", "copy", "between", "execute", "between", "copy", "to host", "submit"]);
    }
    assert.equal(device.secondaries.size, 1);
    assert.equal(device.counts.vkCmdDispatch, 4, "recorded twice: into the command buffer, then into the secondary one");
    assert.equal(device.counts.vkCmdBindPipeline, 4);
    assert.equal(device.counts.vkCmdExecuteCommands, 4);
    device.commands.destroy(new Error("done"));
});

test("a replayed run has a barrier before it only where its dispatches before its first barrier touch what is pending, and after it what its last ones touch is", () => {
    const device = recording();
    const { commands, calls, secondaries } = device;
    const round = () => {
        const from = calls.length;
        // First in its command buffer (a barrier), and of a buffer that the run does not touch.
        commands.copy(1n, 0, 9n, 0, 64);
        commands.dispatch(PIPELINE, constants(1n), [1, 1, 1], { "reads": [range(2n, 0, 64)], "writes": [range(3n, 0, 64)] });
        commands.dispatch(PIPELINE, constants(2n), [1, 1, 1], { "reads": [range(3n, 0, 64)], "writes": [range(4n, 0, 64)] });
        // Of what the first dispatch wrote, ordered by the barrier in the run; of what the last wrote.
        commands.copy(3n, 0, 10n, 0, 64);
        commands.copy(4n, 0, 11n, 0, 64);
        commands.submit();
        return kinds(calls.slice(from), secondaries);
    };
    const recorded = round();
    assert.deepEqual(recorded, ["between", "copy", "dispatch 1", "between", "dispatch 1", "copy", "between", "copy", "to host", "submit"]);
    round();
    assert.deepEqual(round(), ["between", "copy", "execute", "copy", "between", "copy", "to host", "submit"]);
    commands.destroy(new Error("done"));
});

test("a run that differs from the one seen before, in a dispatch's push constants, grid or ranges, is recorded again, not replayed", () => {
    const { commands, calls, secondaries } = recording();
    const run = (second, grid, written) => {
        commands.dispatch(PIPELINE, constants(1n), [1, 1, 1], { "reads": [range(2n, 0, 64)], "writes": [range(3n, 0, 64)] });
        commands.dispatch(PIPELINE, constants(second), grid, { "reads": [range(3n, 0, 64)], "writes": [written] });
        commands.submit();
    };
    run(2n, [1, 1, 1], range(4n, 0, 64));
    run(7n, [1, 1, 1], range(4n, 0, 64));
    run(2n, [2, 1, 1], range(4n, 0, 64));
    run(2n, [1, 1, 1], range(4n, 0, 128));
    assert.equal(secondaries.size, 0, "none replayed");
    assert.equal(calls.filter(({ call }) => call === "dispatch").length, 8);
    run(2n, [1, 1, 1], range(4n, 0, 128));
    assert.equal(secondaries.size, 1, "the last one seen again");
    commands.destroy(new Error("done"));
});

test("a dispatch that a tool times is recorded at once, between its timestamps, and never replayed", () => {
    const times = [];
    const { commands, calls, secondaries, finish } = recording({ "label": "a step", "record": (label, ms) => times.push({ label, ms }) });
    for (let round = 0; round < 3; round++) {
        const from = calls.length;
        commands.dispatch(PIPELINE, constants(1n), [1, 1, 1], { "reads": [range(2n, 0, 64)], "writes": [range(3n, 0, 64)] });
        commands.dispatch(PIPELINE, constants(2n), [1, 1, 1], { "reads": [range(3n, 0, 64)], "writes": [range(4n, 0, 64)] });
        commands.submit();
        assert.deepEqual(kinds(calls.slice(from), secondaries), [
            "reset queries", "between", "timestamp", "dispatch 1", "timestamp",
            "between", "timestamp", "dispatch 1", "timestamp", "to host", "submit"
        ]);
    }
    assert.equal(secondaries.size, 0);
    finish();
    commands.submit();
    assert.deepEqual(times, Array.from({ "length": 6 }, () => ({ "label": "a step", "ms": 0.001 })));
    commands.destroy(new Error("done"));
});

test("a run forgotten (32 are remembered) has its secondary command buffer freed once the work that may execute it has run", () => {
    const { commands, calls, secondaries, finish } = recording();
    const run = (address) => {
        commands.dispatch(PIPELINE, constants(address), [1, 1, 1], { "reads": [range(2n, 0, 64)], "writes": [range(3n, 0, 64)] });
        commands.dispatch(PIPELINE, constants(address), [1, 1, 1], { "reads": [range(3n, 0, 64)], "writes": [range(4n, 0, 64)] });
        commands.submit();
    };
    run(100n);
    run(100n);
    assert.equal(secondaries.size, 1);
    const freed = () => calls.filter(({ call }) => call === "free").map(({ commandBuffer }) => commandBuffer);
    for (let address = 1n; address <= 31n; address++) {
        run(address);
    }
    assert.deepEqual(freed(), [], "32 runs remembered");
    run(32n);
    assert.deepEqual(freed(), [], "not while work that may execute it can still run");
    finish();
    commands.submit();
    assert.deepEqual(freed(), [...secondaries]);
    commands.destroy(new Error("done"));
});
