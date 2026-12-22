// A tool's timing of a Vulkan device's dispatches (the device's `timing`, which
// tests/bench/kernels/webgpu-profile.mjs sets): the GPU's timestamps before and after each dispatch of a
// submit, in a query pool of the submit's own, read once the submit has run and handed to the
// tool, each with its step's label (the line of the plan's description that the plan sets as
// `timing.label`), as timing.record(label, ms). They are written at the bottom of the pipe, each
// once all the work before it has run, and add no barrier (hazards.js places those): of dispatches
// side by side, each is given the time it adds after those before it.

import { check } from "../driver/results.js";

const QUERY_TIMESTAMP = 2;
const BOTTOM_OF_PIPE = 0x2000;
const RESULT_64 = 0x1;
const RESULT_WAIT = 0x2;

// The dispatches a submit times at most; those after are not timed.
const CAPACITY = 8192;

export class Timestamps {
    #context;
    #pool;
    #labels = [];

    // A pool for the submit being recorded into `commandBuffer`, reset there.
    constructor(context, commandBuffer) {
        this.#context = context;
        const { driver: { vk, structure }, device } = context;
        const handle = new BigUint64Array(1);
        check(vk.vkCreateQueryPool(device, structure("VkQueryPoolCreateInfo", { "queryType": QUERY_TIMESTAMP, "queryCount": 2 * CAPACITY }).bytes, null, handle), "vkCreateQueryPool");
        this.#pool = handle[0];
        vk.vkCmdResetQueryPool(commandBuffer, this.#pool, 0, 2 * CAPACITY);
    }

    // Records the timestamp before a dispatch: false where the pool is full.
    before(commandBuffer) {
        if (this.#labels.length === CAPACITY) {
            return false;
        }
        this.#context.driver.vk.vkCmdWriteTimestamp(commandBuffer, BOTTOM_OF_PIPE, this.#pool, 2 * this.#labels.length);
        return true;
    }

    // Records the timestamp after the dispatch that before() began.
    after(commandBuffer, label) {
        this.#context.driver.vk.vkCmdWriteTimestamp(commandBuffer, BOTTOM_OF_PIPE, this.#pool, 2 * this.#labels.length + 1);
        this.#labels.push(label);
    }

    // Once the submit has run: each dispatch's time to `timing`, and the pool let go.
    finish(timing) {
        const { driver: { vk }, device, physical } = this.#context;
        const count = this.#labels.length;
        if (count > 0 && timing !== null) {
            const stamps = new BigUint64Array(2 * count);
            const result = vk.vkGetQueryPoolResults(device, this.#pool, 0, 2 * count, BigInt(stamps.byteLength), stamps, 8n, RESULT_64 | RESULT_WAIT);
            if (result >= 0) {
                const period = physical.limits.timestampPeriod;
                this.#labels.forEach((label, k) => timing.record(label, Number(stamps[2 * k + 1] - stamps[2 * k]) * period / 1e6));
            }
        }
        vk.vkDestroyQueryPool(device, this.#pool, null);
    }
}
