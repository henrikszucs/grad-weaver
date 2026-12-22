// How late a "vulkan" submit's end is told (docs/plans/done/2026-12-22-vulkan-time-between-kernels.md,
// step 1): a device of its own (open.js, queue.js) submits a command buffer that fills one word of
// host-visible, coherent memory, and the host spins until each way it can learn of the end tells
// it: the word itself (read with Atomics.load), the timeline semaphore (vkGetSemaphoreCounterValue,
// which the backend polls), a fence (vkGetFenceStatus), vkWaitSemaphores; with the command buffer
// recorded each time (ONE_TIME_SUBMIT, as the device records) or once and submitted again; and a
// submit of no command buffer. It prints the µs that vkQueueSubmit took (its structures written
// included) and the µs after it returned until each way told, the median and the 10th and 90th
// percentiles of --runs submits after a warm-up. The host spins without the event loop: the times
// are the driver's and the GPU's, not Node's.
//
//   node tests/bench/kernels/vulkan-latency.mjs
//   node tests/bench/kernels/vulkan-latency.mjs --runs 500 --device 0
//
// It runs the sources (src/), in Node 26.9 or later.

import { runtimeFfi } from "../../../src/backend/gpu/ffi.js";
import { physicalDeviceFor } from "../../../src/backend/vulkan/device/instance.js";
import { Blocks, DEVICE_LOCAL, HOST_CACHED, HOST_COHERENT, HOST_VISIBLE } from "../../../src/backend/vulkan/device/memory.js";
import { openDevice } from "../../../src/backend/vulkan/device/open.js";
import { openQueue } from "../../../src/backend/vulkan/device/queue.js";
import { ALL_COMMANDS, HOST, HOST_READ, MEMORY_WRITE, ONE_TIME_SUBMIT } from "../../../src/backend/vulkan/driver/flags.js";
import { owned } from "../../../src/backend/vulkan/driver/layouts.js";
import { check } from "../../../src/backend/vulkan/driver/results.js";

const WARMUP = 50;
// The value the GPU writes into the word.
const WRITTEN = 0xabcd;
// What the backend does not call, bound here: the Vulkan loader, and the sTypes of
// VkSemaphoreWaitInfo and VkFenceCreateInfo, whose few members are written by hand.
const LIBRARIES = { "win32": "vulkan-1.dll", "linux": "libvulkan.so.1" };
const SEMAPHORE_WAIT_INFO = 1000207004;
const FENCE_CREATE_INFO = 8;
const SECOND = 1_000_000_000n;

function parse(argv) {
    const options = { "runs": 2000, "device": undefined };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--runs") {
            options.runs = Number(argv[++index]);
        } else if (arg === "--device") {
            const value = argv[++index];
            options.device = /^\d+$/.test(value) ? Number(value) : value;
        } else {
            throw new Error(`Unknown option ${arg}. See the comment at the top of this file.`);
        }
    }
    return options;
}

const options = parse(process.argv.slice(2));
const { vulkan, physical } = await physicalDeviceFor(options.device);
const { driver } = vulkan;
const { vk, structure, pointerOf } = driver;
const opened = openDevice(driver, physical, []);
const context = { driver, "instance": vulkan.instance, "device": opened.device, physical, "resource": "vulkan-latency" };
const { queue, pool, semaphore } = openQueue(context);
const extra = runtimeFfi().open(LIBRARIES[process.platform], {
    "vkWaitSemaphores": { "arguments": ["uint64", "pointer", "uint64"], "return": "int32" },
    "vkCreateFence": { "arguments": ["uint64", "pointer", "pointer", "pointer"], "return": "int32" },
    "vkDestroyFence": { "arguments": ["uint64", "uint64", "pointer"], "return": "void" },
    "vkGetFenceStatus": { "arguments": ["uint64", "uint64"], "return": "int32" },
    "vkResetFences": { "arguments": ["uint64", "uint32", "pointer"], "return": "int32" }
}).functions;

// VkSemaphoreWaitInfo: sType, pNext, flags, semaphoreCount, pSemaphores, pValues (what it points
// to kept alive here, for as long as it is used).
const semaphores = owned(BigUint64Array, [semaphore]);
const waitValue = owned(BigUint64Array, [0n]);
const waitInfo = new DataView(new ArrayBuffer(40));
waitInfo.setUint32(0, SEMAPHORE_WAIT_INFO, true);
waitInfo.setUint32(20, 1, true);
waitInfo.setBigUint64(24, pointerOf(semaphores), true);
waitInfo.setBigUint64(32, pointerOf(waitValue), true);
const waitBytes = new Uint8Array(waitInfo.buffer);
const fenceInfo = owned(Uint32Array, [FENCE_CREATE_INFO, 0, 0, 0, 0, 0]);
const handle = new BigUint64Array(new ArrayBuffer(8));
check(extra.vkCreateFence(context.device, fenceInfo, null, handle), "vkCreateFence");
const [fence] = handle;
const fences = owned(BigUint64Array, [fence]);

// The word the GPU writes, in memory as the device's reads take theirs (transfers.js).
const staging = new Blocks(context, { "required": HOST_VISIBLE | HOST_COHERENT, "preferred": HOST_CACHED, "avoided": DEVICE_LOCAL, "mapped": true }, 1 << 16);
const word = staging.allocate(256);
const watched = new Uint32Array(word.mapped.buffer, word.mapped.byteOffset, 1);
const toHost = structure("VkMemoryBarrier", { "srcAccessMask": MEMORY_WRITE, "dstAccessMask": HOST_READ });

function commandBuffer() {
    check(vk.vkAllocateCommandBuffers(context.device, structure("VkCommandBufferAllocateInfo", { "commandPool": pool, "level": 0, "commandBufferCount": 1 }).bytes, handle), "vkAllocateCommandBuffers");
    return handle[0];
}

function record(buffer, flags) {
    check(vk.vkBeginCommandBuffer(buffer, structure("VkCommandBufferBeginInfo", { flags }).bytes), "vkBeginCommandBuffer");
    vk.vkCmdFillBuffer(buffer, word.block.buffer, BigInt(word.offset), 4n, WRITTEN);
    vk.vkCmdPipelineBarrier(buffer, ALL_COMMANDS, HOST, 0, 1, toHost.bytes, 0, null, 0, null);
    check(vk.vkEndCommandBuffer(buffer), "vkEndCommandBuffer");
}

// Submits a command buffer (or none) that signals the semaphore's next value, as the device does.
let signalled = 0n;
function submit(buffer, withFence) {
    const value = ++signalled;
    const timeline = structure("VkTimelineSemaphoreSubmitInfo", { "signalSemaphoreValueCount": 1, "pSignalSemaphoreValues": owned(BigUint64Array, [value]) });
    const info = structure("VkSubmitInfo", {
        "pNext": timeline,
        "commandBufferCount": buffer === null ? 0 : 1,
        "pCommandBuffers": buffer === null ? null : owned(BigUint64Array, [buffer]),
        "signalSemaphoreCount": 1,
        "pSignalSemaphores": owned(BigUint64Array, [semaphore])
    });
    check(vk.vkQueueSubmit(queue, 1, info.bytes, withFence ? fence : 0n), "vkQueueSubmit");
    return value;
}

const counter = new BigUint64Array(new ArrayBuffer(8));
const reached = (value) => {
    check(vk.vkGetSemaphoreCounterValue(context.device, semaphore, counter), "vkGetSemaphoreCounterValue");
    return counter[0] >= value;
};
// Each way of learning a submit's end that is polled: true once it tells.
const POLLED = {
    "the word": () => Atomics.load(watched, 0) === WRITTEN,
    "the semaphore": reached,
    "a fence": () => extra.vkGetFenceStatus(context.device, fence) === 0
};

const percentile = (sorted, p) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
const described = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    return `${percentile(sorted, 0.5).toFixed(1)} (${percentile(sorted, 0.1).toFixed(1)} to ${percentile(sorted, 0.9).toFixed(1)})`;
};

/**
 * `runs` submits, after WARMUP: `recording` "each" (recorded before each submit), "once" or "none"
 * (no command buffer); `ways`: those of POLLED to poll together, or ["vkWaitSemaphores"].
 */
function measure(label, recording, ways) {
    const buffer = recording === "none" ? null : commandBuffer();
    if (recording === "once") {
        record(buffer, 0);
    }
    const times = { "vkQueueSubmit": [], ...Object.fromEntries(ways.map((way) => [way, []])) };
    for (let run = 0; run < WARMUP + options.runs; run++) {
        watched[0] = 0;
        if (recording === "each") {
            vk.vkResetCommandBuffer(buffer, 0);
            record(buffer, ONE_TIME_SUBMIT);
        }
        const withFence = ways.includes("a fence");
        if (withFence) {
            check(extra.vkResetFences(context.device, 1, fences), "vkResetFences");
        }
        const before = performance.now();
        const value = submit(buffer, withFence);
        const after = performance.now();
        const told = new Map();
        if (ways.includes("vkWaitSemaphores")) {
            waitValue[0] = value;
            check(extra.vkWaitSemaphores(context.device, waitBytes, SECOND), "vkWaitSemaphores");
            told.set("vkWaitSemaphores", performance.now());
        }
        while (told.size < ways.length) {
            for (const way of ways) {
                if (!told.has(way) && POLLED[way](value)) {
                    told.set(way, performance.now());
                }
            }
        }
        // The submit has ended, by the semaphore, before its command buffer is recorded again.
        while (!reached(value));
        if (run >= WARMUP) {
            times.vkQueueSubmit.push(1000 * (after - before));
            ways.forEach((way) => times[way].push(1000 * (told.get(way) - after)));
        }
    }
    console.log(`  ${label}`);
    for (const [name, values] of Object.entries(times)) {
        console.log(`      ${(name === "vkQueueSubmit" ? "vkQueueSubmit itself" : `until ${name} tells`).padEnd(30)} ${described(values)} µs`);
    }
}

console.log(`${physical.name}: µs, the median (the 10th to the 90th percentile) of ${options.runs} submits; after vkQueueSubmit returns, until each way tells of the end`);
measure("a fill of a word, recorded each time: the word and the semaphore polled", "each", ["the word", "the semaphore"]);
measure("the same recorded once, submitted again", "once", ["the word", "the semaphore"]);
measure("recorded each time: the word and a fence polled", "each", ["the word", "a fence"]);
measure("recorded each time: vkWaitSemaphores", "each", ["vkWaitSemaphores"]);
measure("no command buffer: the semaphore polled", "none", ["the semaphore"]);
measure("no command buffer: vkWaitSemaphores", "none", ["vkWaitSemaphores"]);

check(vk.vkDeviceWaitIdle(context.device), "vkDeviceWaitIdle");
extra.vkDestroyFence(context.device, fence, null);
staging.destroy();
vk.vkDestroySemaphore(context.device, semaphore, null);
vk.vkDestroyCommandPool(context.device, pool, null);
vk.vkDestroyDevice(context.device, null);
