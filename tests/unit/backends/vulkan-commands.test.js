// What a "vulkan" device records between its commands, with no GPU: the device's Commands
// (src/backend/vulkan/device/commands.js) on a driver of the test's own, whose functions note each
// call. A barrier comes where a command reads what one since the last barrier wrote, or writes what
// one read or wrote; first in each command buffer; and before a large dispatch after other work.
// It orders the compute and transfer stages, the shaders' and copies' writes before their reads and
// writes (all the device records between a submit's start and its end, where a barrier to the host
// makes the results visible), not every stage and every access, which cost the RTX 3090 1.9 µs a
// barrier (docs/plans/2026-12-22-vulkan-time-between-kernels.md, step 2).

import assert from "node:assert/strict";
import { test } from "node:test";
import { Commands } from "../../../src/backend/vulkan/device/commands.js";
import { Structure } from "../../../src/backend/vulkan/driver/layouts.js";

// Vulkan's values (VkPipelineStageFlagBits, VkAccessFlagBits), as its headers have them.
const COMPUTE_SHADER = 0x800;
const TRANSFER = 0x1000;
const ALL_COMMANDS = 0x10000;
const HOST = 0x4000;
const SHADER_READ = 0x20;
const SHADER_WRITE = 0x40;
const TRANSFER_READ = 0x800;
const TRANSFER_WRITE = 0x1000;
const MEMORY_WRITE = 0x10000;
const HOST_READ = 0x2000;

// What a barrier between commands and the one at a submit's end hold back and make visible.
const BETWEEN = { "from": COMPUTE_SHADER | TRANSFER, "to": COMPUTE_SHADER | TRANSFER, "writes": SHADER_WRITE | TRANSFER_WRITE, "visibleTo": SHADER_READ | SHADER_WRITE | TRANSFER_READ | TRANSFER_WRITE };
const TO_HOST = { "from": ALL_COMMANDS, "to": HOST, "writes": MEMORY_WRITE, "visibleTo": HOST_READ };

/**
 * A device's Commands on a driver of its own: `calls` lists what was recorded and sent, a barrier
 * as { from, to, writes, visibleTo } (its stages and its VkMemoryBarrier's accesses).
 */
function recording() {
    const views = new Map();
    let next = 0x10000n;
    const pointerOf = (view) => {
        next += 0x100n;
        views.set(next, view);
        return next;
    };
    const handle = (out) => {
        next += 0x100n;
        out[0] = next;
        return 0;
    };
    const calls = [];
    const barrierOf = (memory) => {
        const bytes = typeof memory === "bigint" ? views.get(memory) : memory;
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        return { "writes": view.getUint32(16, true), "visibleTo": view.getUint32(20, true) };
    };
    const vk = {
        "vkGetDeviceQueue": (device, family, index, out) => handle(out),
        "vkCreateCommandPool": (device, info, allocator, out) => handle(out),
        "vkCreateSemaphore": (device, info, allocator, out) => handle(out),
        "vkAllocateCommandBuffers": (device, info, out) => handle(out),
        "vkBeginCommandBuffer": () => 0,
        "vkEndCommandBuffer": () => 0,
        "vkResetCommandBuffer": () => 0,
        "vkCmdPipelineBarrier": (commandBuffer, from, to, flags, count, memory) => calls.push({ "call": "barrier", from, to, ...barrierOf(memory) }),
        "vkCmdBindPipeline": () => {},
        "vkCmdPushConstants": () => {},
        "vkCmdDispatch": (commandBuffer, x, y, z) => calls.push({ "call": "dispatch", "workgroups": x * y * z }),
        "vkCmdCopyBuffer": () => calls.push({ "call": "copy" }),
        "vkQueueSubmit": () => {
            calls.push({ "call": "submit" });
            return 0;
        },
        "vkGetSemaphoreCounterValue": (device, semaphore, out) => {
            out[0] = 0n;
            return 0;
        },
        "vkDestroySemaphore": () => {},
        "vkDestroyCommandPool": () => {}
    };
    const driver = { vk, pointerOf, "structure": (name, values, count) => new Structure(name, pointerOf, values, count) };
    const commands = new Commands({ driver, "device": 1n, "physical": { "family": 0 } }, () => {});
    return { commands, calls };
}

const PIPELINE = { "pipeline": 7n, "layout": 8n };
const constants = () => new Uint8Array(new ArrayBuffer(16));
const range = (buffer, start, end) => ({ buffer, start, end });
// What was recorded, barriers by their kind: "between" commands, "to host" at a submit's end.
const kinds = (calls) => calls.map(({ call, from, to, writes, visibleTo, workgroups }) => {
    if (call !== "barrier") {
        return call === "dispatch" ? `dispatch ${workgroups}` : call;
    }
    const barrier = { from, to, writes, visibleTo };
    return assert.deepEqual(barrier, from === ALL_COMMANDS ? TO_HOST : BETWEEN) ?? (from === ALL_COMMANDS ? "to host" : "between");
});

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
