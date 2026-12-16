// The work of a Vulkan device: recorded into a command buffer until submit() sends it to the
// queue, signalling a timeline semaphore with the submit's own value. What the work holds (the
// staging memory of transfers) is let go once the semaphore has reached that value, and a wait
// for it (until()) resolves then: the semaphore is polled between tasks, as the FFI takes no
// callbacks. A command is ordered after those recorded before it by a barrier where it reads what
// one of them wrote or writes what one read or wrote (hazards.js), so that a buffer is never read
// before it is written, nor written while it is read, across submits too; others run side by side.
// While a tool times the dispatches (the device's `timing`), each submit has timestamps of its
// own (timestamps.js).

import { ALL_COMMANDS, BIND_POINT_COMPUTE, HOST, HOST_READ, MEMORY_WRITE, ONE_TIME_SUBMIT, RESET_COMMAND_BUFFER, SEMAPHORE_TIMELINE, STAGE_COMPUTE } from "../driver/flags.js";
import { owned } from "../driver/layouts.js";
import { check, VK_ERROR_DEVICE_LOST } from "../driver/results.js";
import { Hazards } from "./hazards.js";
import { Poller } from "../../gpu/polls.js";
import { Timestamps } from "./timestamps.js";

export class Commands {
    #context;
    #queue;
    #pool;
    #semaphore;
    #onLost;
    #timing;
    #hazards;
    // Push constants (ArrayBuffers of their own, which do not move) -> their address, a number: the
    // FFI's fast path, where a typed array's is looked up at each call.
    #addresses = new WeakMap();
    #free = [];
    // { commandBuffer, held: [release()], stamps } being recorded, or null.
    #recording = null;
    // Submits that have not run yet: { value, commandBuffer, held, stamps }.
    #inFlight = [];
    #submitted = 0n;
    #done = 0n;
    // Waits: { value, resolve, reject }, and whether a poll is under way.
    #waits = [];
    #poller = new Poller();
    #toHost;

    // `onLost(reason)` is told when Vulkan reports the device lost; `timing()` gives the device's
    // timing, or null.
    constructor(context, onLost, timing = () => null) {
        this.#context = context;
        this.#onLost = onLost;
        this.#timing = timing;
        const { driver: { vk, structure }, device, physical } = context;
        const handle = new BigUint64Array(1);
        vk.vkGetDeviceQueue(device, physical.family, 0, handle);
        this.#queue = handle[0];
        check(vk.vkCreateCommandPool(device, structure("VkCommandPoolCreateInfo", { "flags": RESET_COMMAND_BUFFER, "queueFamilyIndex": physical.family }).bytes, null, handle), "vkCreateCommandPool");
        this.#pool = handle[0];
        const timeline = structure("VkSemaphoreTypeCreateInfo", { "semaphoreType": SEMAPHORE_TIMELINE, "initialValue": 0 });
        check(vk.vkCreateSemaphore(device, structure("VkSemaphoreCreateInfo", { "pNext": timeline }).bytes, null, handle), "vkCreateSemaphore");
        this.#semaphore = handle[0];
        this.#hazards = new Hazards(context);
        this.#toHost = structure("VkMemoryBarrier", { "srcAccessMask": MEMORY_WRITE, "dstAccessMask": HOST_READ });
    }

    // True if work was recorded since the last submit.
    get pending() {
        return this.#recording !== null;
    }

    /** Records a copy of `size` bytes from one range of a block's VkBuffer to another. */
    copy(source, sourceOffset, target, targetOffset, size) {
        const range = (buffer, start) => ({ buffer, start, "end": start + size });
        const commandBuffer = this.#command({ "reads": [range(source, sourceOffset)], "writes": [range(target, targetOffset)] });
        const region = this.#context.driver.structure("VkBufferCopy", { "srcOffset": sourceOffset, "dstOffset": targetOffset, size });
        this.#context.driver.vk.vkCmdCopyBuffer(commandBuffer, source, target, 1, region.bytes);
    }

    /**
     * Records a dispatch of a pipeline ({ pipeline, layout }) with its push constants (bytes);
     * `access`: the ranges it reads and writes ({ reads, writes }: hazards.js), or undefined.
     */
    dispatch({ pipeline, layout }, constants, [x, y, z], access) {
        const { vk } = this.#context.driver;
        const commandBuffer = this.#command(access, x * y * z);
        const timing = this.#timing();
        const stamps = timing === null ? null : (this.#recording.stamps ??= new Timestamps(this.#context, commandBuffer));
        const timed = stamps?.before(commandBuffer) ?? false;
        if (this.#recording.pipeline !== pipeline) {
            vk.vkCmdBindPipeline(commandBuffer, BIND_POINT_COMPUTE, pipeline);
            this.#recording.pipeline = pipeline;
        }
        if (!this.#addresses.has(constants)) {
            this.#addresses.set(constants, this.#context.driver.pointerOf(constants));
        }
        vk.vkCmdPushConstants(commandBuffer, layout, STAGE_COMPUTE, 0, constants.byteLength, this.#addresses.get(constants));
        vk.vkCmdDispatch(commandBuffer, x, y, z);
        if (timed) {
            stamps.after(commandBuffer, timing.label);
        }
    }

    // Calls `release()` once the work recorded so far has run, or has been given up.
    hold(release) {
        this.#begin().held.push(release);
    }

    // Calls `release()` once the work recorded and sent so far has run (at once where there is
    // none), or the device has gone: what that work may still use (a block of memory) is
    // destroyed then.
    afterWork(release) {
        this.#reclaim();
        const holder = this.#recording ?? this.#inFlight.at(-1);
        if (holder) {
            holder.held.push(release);
        } else {
            release();
        }
    }

    /**
     * Sends the recorded work. Returns the value the semaphore reaches once it has run (until()),
     * that of the last submit where nothing was recorded. Throws a VulkanError where the queue
     * refuses it (the device lost: told to onLost first).
     */
    submit() {
        this.#reclaim();
        if (this.#recording === null) {
            return this.#submitted;
        }
        const { vk, structure } = this.#context.driver;
        const { commandBuffer, held, stamps } = this.#recording;
        this.#recording = null;
        vk.vkCmdPipelineBarrier(commandBuffer, ALL_COMMANDS, HOST, 0, 1, this.#toHost.bytes, 0, null, 0, null);
        check(vk.vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");
        const value = this.#submitted + 1n;
        const timeline = structure("VkTimelineSemaphoreSubmitInfo", { "signalSemaphoreValueCount": 1, "pSignalSemaphoreValues": owned(BigUint64Array, [value]) });
        const info = structure("VkSubmitInfo", {
            "pNext": timeline,
            "commandBufferCount": 1,
            "pCommandBuffers": owned(BigUint64Array, [commandBuffer]),
            "signalSemaphoreCount": 1,
            "pSignalSemaphores": owned(BigUint64Array, [this.#semaphore])
        });
        const result = vk.vkQueueSubmit(this.#queue, 1, info.bytes, 0n);
        if (result < 0) {
            held.forEach((release) => release());
            stamps?.finish(null);
            this.#free.push(commandBuffer);
            this.#lostIf(result);
            check(result, "vkQueueSubmit");
        }
        this.#submitted = value;
        this.#inFlight.push({ value, commandBuffer, held, stamps });
        return value;
    }

    /** Resolves once the work of the submit that returned `value` has run; rejects where the device is lost. */
    until(value) {
        if (value <= this.#done) {
            return Promise.resolve();
        }
        return new Promise((resolve, reject) => {
            this.#waits.push({ value, resolve, reject, "since": performance.now() });
            this.#poll();
        });
    }

    // Gives up the work recorded since the last submit, unsent.
    discard() {
        if (this.#recording !== null) {
            const { commandBuffer, held, stamps } = this.#recording;
            this.#recording = null;
            this.#context.driver.vk.vkResetCommandBuffer(commandBuffer, 0);
            this.#free.push(commandBuffer);
            // What it held may still be used by work sent before it: let go of with that.
            const last = this.#inFlight.at(-1);
            if (last) {
                last.held.push(...held);
            } else {
                held.forEach((release) => release());
            }
            stamps?.finish(null);
        }
    }

    // Ends every wait with `error`, after the device has stopped (destroy() of the device).
    destroy(error) {
        const { driver: { vk }, device } = this.#context;
        this.#waits.splice(0).forEach((wait) => wait.reject(error));
        this.#recording = null;
        this.#inFlight = [];
        vk.vkDestroySemaphore(device, this.#semaphore, null);
        vk.vkDestroyCommandPool(device, this.#pool, null);
    }

    // The command buffer being recorded, with a barrier for the command about to be recorded
    // where it needs one.
    #command(access, workgroups) {
        const { commandBuffer } = this.#begin();
        this.#hazards.before(commandBuffer, access, workgroups);
        return commandBuffer;
    }

    #begin() {
        if (this.#recording === null) {
            const { driver: { vk, structure }, device } = this.#context;
            let commandBuffer = this.#free.pop();
            if (commandBuffer === undefined) {
                const handle = new BigUint64Array(1);
                check(vk.vkAllocateCommandBuffers(device, structure("VkCommandBufferAllocateInfo", { "commandPool": this.#pool, "level": 0, "commandBufferCount": 1 }).bytes, handle), "vkAllocateCommandBuffers");
                [commandBuffer] = handle;
            }
            check(vk.vkBeginCommandBuffer(commandBuffer, structure("VkCommandBufferBeginInfo", { "flags": ONE_TIME_SUBMIT }).bytes), "vkBeginCommandBuffer");
            this.#recording = { commandBuffer, "held": [], "stamps": null, "pipeline": null };
            this.#hazards.reset();
        }
        return this.#recording;
    }

    // Lets go of what the submits that have run held, and resolves their waits; true if the
    // device answered.
    #reclaim() {
        const { driver: { vk }, device } = this.#context;
        const value = new BigUint64Array(1);
        const result = vk.vkGetSemaphoreCounterValue(device, this.#semaphore, value);
        if (result < 0) {
            this.#lostIf(result);
            const error = new Error(`Vulkan: vkGetSemaphoreCounterValue failed (${result}).`);
            this.#waits.splice(0).forEach((wait) => wait.reject(error));
            return false;
        }
        this.#done = value[0];
        while (this.#inFlight.length > 0 && this.#inFlight[0].value <= this.#done) {
            const { commandBuffer, held, stamps } = this.#inFlight.shift();
            this.#free.push(commandBuffer);
            held.forEach((release) => release());
            stamps?.finish(this.#timing());
        }
        const ready = this.#waits.filter((wait) => wait.value <= this.#done);
        this.#waits = this.#waits.filter((wait) => wait.value > this.#done);
        ready.forEach((wait) => wait.resolve());
        return true;
    }

    #poll() {
        this.#poller.poll(() => (this.#reclaim() && this.#waits.length > 0 ? Math.min(...this.#waits.map((wait) => wait.since)) : null));
    }

    #lostIf(result) {
        if (result === VK_ERROR_DEVICE_LOST) {
            this.#onLost("Vulkan reported the device lost (VK_ERROR_DEVICE_LOST): a driver reset, or a kernel that ran past Windows' 2 seconds");
        }
    }
}
