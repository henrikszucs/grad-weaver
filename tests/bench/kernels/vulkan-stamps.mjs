// What vulkan-spans.mjs counts while it measures: the calls into a GPU driver by function (calls
// and ms), the devices' dispatches and their submit()s (calls, and ms from each call until it
// resolved), and on "vulkan" a timestamp at the start and the end of each command buffer, none
// between, read into the GPU's busy time. It wraps the process's drivers (their functions, which
// the devices take from the driver when they are made), as tests/cases/vulkan/lost.js does, before
// any device is made; the timestamps go into a query pool of each device's own, destroyed with it
// (a pool of a destroyed device written in another's command buffer loses that device). A secondary
// command buffer (a run replayed, src/backend/vulkan/device/replays.js) is not stamped: it runs
// within a stamped one, and would write its queries again each time it runs.

const TOP_OF_PIPE = 0x1;
const BOTTOM_OF_PIPE = 0x2000;
const QUERY_TIMESTAMP = 2;
const RESULT_64_AND_WAIT = 0x1 | 0x2;
// VkCommandBufferAllocateInfo's level, and a secondary command buffer's.
const LEVEL_AT = 24;
const SECONDARY = 1;
// The command buffers stamped in one measurement at most (two queries each).
const STAMPED = 1 << 14;

export const counts = { "functions": new Map(), "dispatches": 0, "submits": 0, "submitMs": 0 };
let counting = false;

// VkDevice -> { pool, next }; a primary command buffer -> its VkDevice, and its pair of queries
// while it is recorded; the pairs submitted since startCounting().
const pools = new Map();
const deviceOf = new Map();
const pairOf = new Map();
let ended = null;
let stamped = [];

export function startCounting() {
    counts.functions.clear();
    counts.dispatches = 0;
    counts.submits = 0;
    counts.submitMs = 0;
    stamped = [];
    counting = true;
}

export function stopCounting() {
    counting = false;
}

function counted(name, f) {
    return (...values) => {
        if (!counting) {
            return f(...values);
        }
        const start = performance.now();
        try {
            return f(...values);
        } finally {
            const entry = counts.functions.get(name) ?? { "calls": 0, "ms": 0 };
            entry.calls++;
            entry.ms += performance.now() - start;
            counts.functions.set(name, entry);
        }
    };
}

/** Counts the dispatches and submit()s of devices of these classes. */
export function countDevices(...classes) {
    for (const Device of classes) {
        const { submit, dispatch } = Device.prototype;
        Device.prototype.submit = async function () {
            const start = performance.now();
            try {
                return await submit.call(this);
            } finally {
                if (counting) {
                    counts.submits++;
                    counts.submitMs += performance.now() - start;
                }
            }
        };
        Device.prototype.dispatch = function (...values) {
            counts.dispatches += counting ? 1 : 0;
            return dispatch.apply(this, values);
        };
    }
}

/** Counts the calls into CUDA (cuda/driver/index.js's driver), as "cu.<name>". */
export function countCuda(driver) {
    driver.cu = Object.fromEntries(Object.entries(driver.cu).map(([name, f]) => [name, counted(`cu.${name}`, f)]));
}

/**
 * Counts the calls into Vulkan (vulkan/driver/index.js's driver) and stamps each command buffer
 * recorded while counting. Returns spans(): the GPU's { busy, span } in ms of the command buffers
 * stamped since startCounting(), busy the union of their spans; `period`, the device's ns a tick.
 */
export function stampVulkan(driver, period) {
    const real = driver.vk;
    const vk = Object.fromEntries(Object.entries(real).map(([name, f]) => [name, counted(name, f)]));
    const { vkAllocateCommandBuffers: allocate, vkBeginCommandBuffer: begin, vkEndCommandBuffer: end, vkResetCommandBuffer: reset, vkQueueSubmit: submit } = vk;
    vk.vkAllocateCommandBuffers = (device, info, out) => {
        const result = allocate(device, info, out);
        if (new DataView(info.buffer, info.byteOffset, info.byteLength).getUint32(LEVEL_AT, true) !== SECONDARY) {
            deviceOf.set(out[0], device);
        }
        return result;
    };
    vk.vkBeginCommandBuffer = (commandBuffer, info) => {
        const result = begin(commandBuffer, info);
        if (counting && stamped.length < STAMPED && deviceOf.has(commandBuffer)) {
            const device = deviceOf.get(commandBuffer);
            if (!pools.has(device)) {
                const handle = new BigUint64Array(1);
                real.vkCreateQueryPool(device, driver.structure("VkQueryPoolCreateInfo", { "queryType": QUERY_TIMESTAMP, "queryCount": 2 * STAMPED }).bytes, null, handle);
                pools.set(device, { "pool": handle[0], "next": 0 });
            }
            const own = pools.get(device);
            const pair = own.next++ % STAMPED;
            real.vkCmdResetQueryPool(commandBuffer, own.pool, 2 * pair, 2);
            real.vkCmdWriteTimestamp(commandBuffer, TOP_OF_PIPE, own.pool, 2 * pair);
            pairOf.set(commandBuffer, pair);
        }
        return result;
    };
    vk.vkEndCommandBuffer = (commandBuffer) => {
        if (pairOf.has(commandBuffer)) {
            real.vkCmdWriteTimestamp(commandBuffer, BOTTOM_OF_PIPE, pools.get(deviceOf.get(commandBuffer)).pool, 2 * pairOf.get(commandBuffer) + 1);
            ended = commandBuffer;
        }
        return end(commandBuffer);
    };
    // A recording given up (the device's discard()) is not submitted.
    vk.vkResetCommandBuffer = (commandBuffer, flags) => {
        pairOf.delete(commandBuffer);
        return reset(commandBuffer, flags);
    };
    vk.vkQueueSubmit = (queue, count, info, fence) => {
        const result = submit(queue, count, info, fence);
        if (ended !== null && pairOf.has(ended)) {
            stamped.push({ "device": deviceOf.get(ended), "pair": pairOf.get(ended) });
            pairOf.delete(ended);
        }
        ended = null;
        return result;
    };
    vk.vkDestroyDevice = (device, allocator) => {
        if (pools.has(device)) {
            real.vkDestroyQueryPool(device, pools.get(device).pool, null);
            pools.delete(device);
        }
        [...deviceOf].filter(([, owner]) => owner === device).forEach(([commandBuffer]) => deviceOf.delete(commandBuffer));
        return real.vkDestroyDevice(device, allocator);
    };
    driver.vk = vk;
    return () => spansOf(real, period);
}

function spansOf(real, period) {
    const stamps = new BigUint64Array(2);
    const intervals = [];
    for (const device of new Set(stamped.map((entry) => entry.device))) {
        real.vkDeviceWaitIdle(device);
    }
    for (const { device, pair } of stamped) {
        if (pools.has(device) && real.vkGetQueryPoolResults(device, pools.get(device).pool, 2 * pair, 2, 16n, stamps, 8n, RESULT_64_AND_WAIT) >= 0) {
            intervals.push([Number(stamps[0]) * period / 1e6, Number(stamps[1]) * period / 1e6]);
        }
    }
    if (intervals.length === 0) {
        return { "busy": NaN, "span": NaN };
    }
    intervals.sort((a, b) => a[0] - b[0]);
    let busy = 0;
    let [from, to] = intervals[0];
    for (const [start, end] of intervals.slice(1)) {
        if (start > to) {
            busy += to - from;
            [from, to] = [start, end];
        } else {
            to = Math.max(to, end);
        }
    }
    busy += to - from;
    return { busy, "span": Math.max(...intervals.map(([, end]) => end)) - intervals[0][0] };
}
