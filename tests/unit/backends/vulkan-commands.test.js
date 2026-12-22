// What a "vulkan" device records between its commands, with no GPU: the device's Commands
// (src/backend/vulkan/device/commands.js) on a driver of the test's own (vulkan-recorder.js), whose
// functions note each call. A barrier comes where a command reads what one since the last barrier
// wrote, or writes what one read or wrote; first in each command buffer; and before a large
// dispatch after other work. It orders the compute and transfer stages, the shaders' and copies' writes before their reads and
// writes (all the device records between a submit's start and its end, where a barrier to the host
// makes the results visible), not every stage and every access, which cost the RTX 3090 1.9 µs a
// barrier (docs/plans/done/2026-12-22-vulkan-time-between-kernels.md, step 2).

import assert from "node:assert/strict";
import { test } from "node:test";
import { constants, kinds, PIPELINE, range, recording } from "./vulkan-recorder.js";

test("a barrier orders the compute and transfer stages, the shaders' and copies' writes before their reads and writes; a submit ends with one to the host", () => {
    const { commands, calls } = recording();
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [], "writes": [range(1n, 0, 64)] });
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [range(1n, 0, 64)], "writes": [range(2n, 0, 64)] });
    commands.copy(2n, 0, 3n, 0, 64);
    commands.submit();
    assert.deepEqual(kinds(calls), ["between", "dispatch 1", "between", "dispatch 1", "between", "copy", "to host", "submit"]);
    commands.destroy(new Error("done"));
});

test("commands that touch other memory run side by side, without a barrier, but a large dispatch after other work", () => {
    const { commands, calls } = recording();
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [range(1n, 0, 64)], "writes": [range(2n, 0, 64)] });
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [range(1n, 0, 64)], "writes": [range(2n, 64, 128)] });
    commands.copy(3n, 0, 4n, 0, 64);
    commands.dispatch(PIPELINE, constants(), [128, 1, 1], { "reads": [range(5n, 0, 64)], "writes": [range(6n, 0, 64)] });
    commands.submit();
    assert.deepEqual(kinds(calls), ["between", "dispatch 1", "dispatch 1", "copy", "between", "dispatch 128", "to host", "submit"]);
    commands.destroy(new Error("done"));
});

test("a command that writes what one before it read waits for it, and so does each command buffer's first and a command that does not say what it touches", () => {
    const { commands, calls } = recording();
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [range(1n, 0, 64)], "writes": [range(2n, 0, 64)] });
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [range(3n, 0, 64)], "writes": [range(1n, 32, 96)] });
    commands.submit();
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [range(7n, 0, 64)], "writes": [range(8n, 0, 64)] });
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], undefined);
    commands.dispatch(PIPELINE, constants(), [1, 1, 1], { "reads": [range(9n, 0, 64)], "writes": [range(10n, 0, 64)] });
    commands.submit();
    assert.deepEqual(kinds(calls), [
        "between", "dispatch 1", "between", "dispatch 1", "to host", "submit",
        "between", "dispatch 1", "between", "dispatch 1", "between", "dispatch 1", "to host", "submit"
    ]);
    commands.destroy(new Error("done"));
});
