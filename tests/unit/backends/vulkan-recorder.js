// A "vulkan" device's Commands (src/backend/vulkan/device/commands.js) on a driver of the tests' own,
// with no GPU, whose functions note what is recorded into which command buffer and sent
// (vulkan-commands.test.js, vulkan-replays.test.js, vulkan-waits.test.js); its memory is the host's.

import assert from "node:assert/strict";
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
// VkMemoryRequirements' size and memoryTypeBits; the one memory type, host-visible, coherent and cached.
const SIZE_AT = 0;
const TYPE_BITS_AT = 16;
const MEMORY_TYPES = [{ "flags": 0x2 | 0x4 | 0x8 }];
// VkCommandBufferAllocateInfo's level, and VkCommandBufferBeginInfo's flags and pInheritanceInfo.
const LEVEL_AT = 24;
const SECONDARY = 1;
const FLAGS_AT = 16;
const SIMULTANEOUS_USE = 0x4;
const INHERITANCE_AT = 24;

// What a barrier between commands and the one at a submit's end hold back and make visible.
const BETWEEN = { "from": COMPUTE_SHADER | TRANSFER, "to": COMPUTE_SHADER | TRANSFER, "writes": SHADER_WRITE | TRANSFER_WRITE, "visibleTo": SHADER_READ | SHADER_WRITE | TRANSFER_READ | TRANSFER_WRITE };
const TO_HOST = { "from": ALL_COMMANDS, "to": HOST, "writes": MEMORY_WRITE, "visibleTo": HOST_READ };
// The barrier before the word's write (waits.js).
const BEFORE_WORD = { "from": ALL_COMMANDS, "to": TRANSFER | HOST, "writes": MEMORY_WRITE, "visibleTo": TRANSFER_WRITE | HOST_READ };

export const PIPELINE = { "pipeline": 7n, "layout": 8n };
export const OTHER_PIPELINE = { "pipeline": 9n, "layout": 8n };
export const constants = (address = 0n) => new Uint8Array(new BigUint64Array(new ArrayBuffer(16)).fill(address).buffer);
export const range = (buffer, start, end) => ({ buffer, start, end });

/**
 * A device's Commands on a driver of its own; `timing`, the device's (null: not timed), and
 * `byWord`, its endsByWord. `calls` lists what was recorded and sent, in order, each with its
 * command buffer: a barrier as { from, to, writes, visibleTo } (its stages and its
 * VkMemoryBarrier's accesses), a fill with its `data`; `counts` the calls into Vulkan by function;
 * `finish()` makes every submit so far done, as the semaphore then tells; `write(data, at)` writes
 * the word of the `at`-th memory mapped (0: the Commands' own), as the GPU does at a fill; `state`:
 * { failing, freed }, failing true to make the semaphore's reads fail (VK_ERROR_DEVICE_LOST), freed
 * the memory freed; `context`, the device's, for other parts on the same driver.
 */
export function recording(timing = null, byWord = () => true) {
    const views = new Map();
    let next = 0x10000n;
    let done = 0n;
    let submitted = 0n;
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
    const bytesOf = (memory) => (typeof memory === "bigint" ? views.get(memory) : memory);
    const viewOf = (memory) => {
        const bytes = bytesOf(memory);
        return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    };
    const calls = [];
    const counts = {};
    const secondaries = new Set();
    // Mapped memory by address, and the word's (the first memory mapped: Waits' block); the address
    // of each memory's mapping, which freeing the memory takes away (its ArrayBuffer detached, so
    // that a read after it throws, as one of a GPU's unmapped memory faults).
    const mapped = new Map();
    const mappings = new Map();
    const state = { "failing": false, "freed": 0 };
    const vk = {
        "vkGetDeviceQueue": (device, family, index, out) => handle(out),
        "vkCreateCommandPool": (device, info, allocator, out) => handle(out),
        "vkCreateSemaphore": (device, info, allocator, out) => handle(out),
        "vkAllocateCommandBuffers": (device, info, out) => {
            handle(out);
            if (viewOf(info).getUint32(LEVEL_AT, true) === SECONDARY) {
                secondaries.add(out[0]);
            }
            return 0;
        },
        "vkFreeCommandBuffers": (device, pool, count, buffers) => calls.push({ "call": "free", "commandBuffer": bytesOf(buffers)[0] }),
        "vkBeginCommandBuffer": (commandBuffer, info) => {
            const view = viewOf(info);
            const simultaneous = (view.getUint32(FLAGS_AT, true) & SIMULTANEOUS_USE) !== 0;
            assert.equal(simultaneous && view.getBigUint64(INHERITANCE_AT, true) !== 0n, secondaries.has(commandBuffer), "a secondary command buffer is begun for simultaneous use, with its inheritance");
            return 0;
        },
        "vkEndCommandBuffer": () => 0,
        "vkResetCommandBuffer": () => 0,
        "vkCmdPipelineBarrier": (commandBuffer, from, to, flags, count, memory) => {
            const view = viewOf(memory);
            calls.push({ "call": "barrier", commandBuffer, from, to, "writes": view.getUint32(16, true), "visibleTo": view.getUint32(20, true) });
        },
        "vkCmdBindPipeline": () => {},
        "vkCmdPushConstants": () => {},
        "vkCmdDispatch": (commandBuffer, x, y, z) => calls.push({ "call": "dispatch", commandBuffer, "workgroups": x * y * z }),
        "vkCmdExecuteCommands": (commandBuffer, count, buffers) => calls.push({ "call": "execute", commandBuffer, "executed": [...bytesOf(buffers).subarray(0, count)] }),
        "vkCmdCopyBuffer": (commandBuffer) => calls.push({ "call": "copy", commandBuffer }),
        "vkQueueSubmit": () => {
            calls.push({ "call": "submit" });
            submitted += 1n;
            return 0;
        },
        "vkGetSemaphoreCounterValue": (device, semaphore, out) => {
            out[0] = done;
            return state.failing ? -4 : 0;
        },
        "vkCreateBuffer": (device, info, allocator, out) => handle(out),
        "vkGetBufferMemoryRequirements": (device, buffer, out) => {
            const view = viewOf(out);
            view.setBigUint64(SIZE_AT, 4096n, true);
            view.setUint32(TYPE_BITS_AT, 1, true);
        },
        "vkAllocateMemory": (device, info, allocator, out) => handle(out),
        "vkBindBufferMemory": () => 0,
        "vkGetBufferDeviceAddress": () => 0x1000n,
        "vkMapMemory": (device, memory, offset, size, flags, out) => {
            handle(out);
            mapped.set(out[0], new ArrayBuffer(4096));
            mappings.set(memory, out[0]);
            return 0;
        },
        "vkDestroyBuffer": () => {},
        "vkFreeMemory": (device, memory) => {
            if (mappings.has(memory)) {
                const bytes = mapped.get(mappings.get(memory));
                structuredClone(bytes, { "transfer": [bytes] });
                mappings.delete(memory);
            }
            state.freed += 1;
        },
        "vkCmdFillBuffer": (commandBuffer, buffer, offset, size, data) => calls.push({ "call": "fill", commandBuffer, data }),
        "vkDestroySemaphore": () => {},
        "vkDestroyCommandPool": () => {},
        "vkCreateQueryPool": (device, info, allocator, out) => handle(out),
        "vkCmdResetQueryPool": (commandBuffer) => calls.push({ "call": "reset queries", commandBuffer }),
        "vkCmdWriteTimestamp": (commandBuffer) => calls.push({ "call": "timestamp", commandBuffer }),
        "vkGetQueryPoolResults": (device, pool, first, count, size, out) => {
            out.forEach((_, k) => (out[k] = BigInt(1000 * k)));
            return 0;
        },
        "vkDestroyQueryPool": () => {}
    };
    for (const [name, call] of Object.entries(vk)) {
        vk[name] = (...values) => {
            counts[name] = (counts[name] ?? 0) + 1;
            return call(...values);
        };
    }
    const memoryAt = (address) => mapped.get(address);
    const driver = { vk, pointerOf, memoryAt, "structure": (name, values, count) => new Structure(name, pointerOf, values, count) };
    const context = { driver, "device": 1n, "resource": "recorded", "physical": { "family": 0, "memoryTypes": MEMORY_TYPES, "limits": { "timestampPeriod": 1 } } };
    const commands = new Commands(context, () => {}, () => timing, byWord);
    const write = (data, at = 0) => Atomics.store(new Uint32Array([...mapped.values()][at]), 0, data);
    return { commands, calls, counts, secondaries, write, state, context, "finish": () => (done = submitted) };
}

/**
 * What was recorded, as text: barriers by their kind ("between" commands, "before word" and "to
 * host" at a submit's end), each checked; a dispatch with its workgroups; a fill with the value it
 * writes; what is recorded into a secondary command buffer prefixed with "secondary: ".
 */
export function kinds(calls, secondaries = new Set()) {
    const barriers = { "between": BETWEEN, "before word": BEFORE_WORD, "to host": TO_HOST };
    return calls.map(({ call, commandBuffer, from, to, writes, visibleTo, workgroups, data }) => {
        let kind = call === "dispatch" ? `dispatch ${workgroups}` : (call === "fill" ? `fill ${data}` : call);
        if (call === "barrier") {
            kind = from !== ALL_COMMANDS ? "between" : (to === HOST ? "to host" : "before word");
            assert.deepEqual({ from, to, writes, visibleTo }, barriers[kind]);
        }
        return call !== "free" && secondaries.has(commandBuffer) ? `secondary: ${kind}` : kind;
    });
}
