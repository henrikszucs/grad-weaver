// The work of a Vulkan device: recorded into a command buffer until submit() sends it to the
// queue, signalling a timeline semaphore with the submit's own value. What the work holds (the
// staging memory of transfers) is let go once the semaphore has reached that value; a wait for it
// (until()) resolves once the GPU has written the submit's number into a word of host memory, where
// the submit was sent so, or the semaphore has reached it (waits.js): both are polled between
// tasks, as the FFI takes no callbacks. A command is ordered after those recorded before it by a barrier where it reads what
// one of them wrote or writes what one read or wrote (hazards.js), so that a buffer is never read
// before it is written, nor written while it is read, across submits too; others run side by side.
// Dispatches are held until their run ends (a copy, a submit) and a run seen before is executed
// from a command buffer of its own (replays.js); timed by a tool (the device's `timing`), each is
// recorded at once, between timestamps (timestamps.js). Every FLUSH dispatches, what is recorded is
// sent, so that the GPU works while the rest of a step is recorded (ResNet-50's training step took
// 63 ms by the clock, 59 so; 32 or 128 the same): its reads wait for the submit that has them
// all, and a new command buffer's first command has a barrier. Work that is not waited for may be
// gathered (gather()): its command buffer ended, and sent with later work in one vkQueueSubmit.

import { check, VK_ERROR_DEVICE_LOST } from "../driver/results.js";
import { CommandBuffers } from "./command-buffers.js";
import { Hazards } from "./hazards.js";
import { openQueue, submitTo } from "./queue.js";
import { Replays } from "./replays.js";
import { Timestamps } from "./timestamps.js";
import { Waits } from "./waits.js";

const FLUSH = 64;

export class Commands {
    #context;
    #queue;
    #pool;
    #semaphore;
    #onLost;
    #timing;
    #byWord;
    #hazards;
    #waits;
    #replays;
    #buffers;
    // { commandBuffer, held: [release()], stamps, pipeline, dispatches } being recorded, or null.
    #recording = null;
    // Command buffers ended and not yet sent (gather()), in their order: { commandBuffer, held, stamps }.
    #gathered = [];
    // Submits that have not run yet: { value, commandBuffer, held, stamps }, a command buffer each.
    #inFlight = [];
    #submitted = 0n;
    #done = 0n;

    // `onLost(reason)` is told when Vulkan reports the device lost; `timing()` gives the device's
    // timing, or null; `byWord()`, false where waits end by the semaphore alone (the device's
    // endsByWord), as they do while a tool times the work.
    constructor(context, onLost, timing = () => null, byWord = () => true) {
        this.#context = context;
        this.#onLost = onLost;
        this.#timing = timing;
        this.#byWord = byWord;
        ({ "queue": this.#queue, "pool": this.#pool, "semaphore": this.#semaphore } = openQueue(context));
        this.#hazards = new Hazards(context);
        this.#waits = new Waits(context, () => this.#reclaim());
        this.#replays = new Replays(context, this.#pool, (release) => this.hold(release));
        this.#buffers = new CommandBuffers(context, this.#pool);
    }

    // The command buffers gathered and not yet sent.
    get gathered() {
        return this.#gathered.length;
    }

    /** Records a copy of `size` bytes from one range of a block's VkBuffer to another. */
    copy(source, sourceOffset, target, targetOffset, size) {
        const range = (buffer, start) => ({ buffer, start, "end": start + size });
        const commandBuffer = this.#command({ "reads": [range(source, sourceOffset)], "writes": [range(target, targetOffset)] });
        const region = this.#context.driver.structure("VkBufferCopy", { "srcOffset": sourceOffset, "dstOffset": targetOffset, size });
        this.#context.driver.vk.vkCmdCopyBuffer(commandBuffer, source, target, 1, region.bytes);
    }

    // Queues a dispatch of a pipeline ({ pipeline, layout }) with its push constants (bytes);
    // `access`: the ranges it reads and writes ({ reads, writes }: hazards.js), or undefined.
    dispatch(handle, constants, grid, access) {
        const recording = this.#begin();
        this.#replays.hold(handle, constants, grid, access);
        const timing = this.#timing();
        if (timing !== null) {
            recording.stamps ??= new Timestamps(this.#context, recording.commandBuffer);
            this.#send(recording.stamps, timing.label);
        }
        if (++recording.dispatches === FLUSH) {
            this.submit();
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
        const holder = this.#recording ?? this.#gathered.at(-1) ?? this.#inFlight.at(-1);
        if (holder) {
            holder.held.push(release);
        } else {
            release();
        }
    }

    /**
     * Sends the work gathered and recorded, in one vkQueueSubmit. Returns the value the semaphore
     * reaches once it has run (until()), that of the last submit where there is none; with `told`,
     * the GPU writes it into the word at the work's end (waits.js), for a wait. Throws a
     * VulkanError where the queue refuses it (the device lost: told to onLost first).
     */
    submit(told = false) {
        this.#reclaim();
        if (this.#recording === null && this.#gathered.length === 0) {
            return this.#submitted;
        }
        const value = this.#submitted + 1n;
        const sent = this.#recording === null ? this.#gathered : [...this.#gathered, this.#end(told ? value : null)];
        this.#gathered = [];
        const result = submitTo(this.#context, this.#queue, this.#semaphore, sent.map(({ commandBuffer }) => commandBuffer), value);
        if (result < 0) {
            for (const { commandBuffer, held, stamps } of sent) {
                held.forEach((release) => release());
                stamps?.finish(null);
                this.#buffers.takeBack(commandBuffer);
            }
            this.#lostIf(result);
            check(result, "vkQueueSubmit");
        }
        this.#submitted = value;
        sent.forEach((work) => this.#inFlight.push({ value, ...work }));
        return value;
    }

    // Ends the work recorded since the last submit, to be sent with later work (submit()).
    gather() {
        if (this.#recording !== null) {
            this.#gathered.push(this.#end(null));
        }
    }

    /** Resolves once the work of the submit that returned `value` has run; rejects where the device is lost. */
    until(value) {
        return this.#waits.until(value, this.#done, this.#byWord() && this.#timing() === null);
    }

    // Gives up the work recorded since the last submit, unsent.
    discard() {
        if (this.#recording !== null) {
            const { commandBuffer, held, stamps } = this.#recording;
            this.#recording = null;
            this.#replays.discard();
            this.#buffers.takeBack(commandBuffer, true);
            // What it held may still be used by work gathered or sent before it: let go of with that.
            const last = this.#gathered.at(-1) ?? this.#inFlight.at(-1);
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
        this.#waits.destroy(error);
        this.#recording = null;
        this.#gathered = [];
        this.#inFlight = [];
        this.#replays.destroy();
        vk.vkDestroySemaphore(device, this.#semaphore, null);
        vk.vkDestroyCommandPool(device, this.#pool, null);
    }

    // The command buffer being recorded, the held dispatches recorded into it, and a barrier for
    // the command about to be recorded where it needs one.
    #command(access) {
        const { commandBuffer } = this.#begin();
        this.#send();
        this.#hazards.before(commandBuffer, access);
        return commandBuffer;
    }

    // Records the held dispatches into the command buffer being recorded (replays.js); timed,
    // between `stamps`, with `label`.
    #send(stamps = null, label = null) {
        const recording = this.#recording;
        recording.pipeline = this.#replays.send(recording.commandBuffer, this.#hazards, recording.pipeline, stamps, label);
    }

    #begin() {
        if (this.#recording === null) {
            this.#recording = { "commandBuffer": this.#buffers.begin(), "held": [], "stamps": null, "pipeline": null, "dispatches": 0 };
            this.#hazards.reset();
        }
        return this.#recording;
    }

    // Ends the command buffer being recorded: { commandBuffer, held, stamps }; the GPU writes
    // `value` into the word at its end where it is given (waits.js).
    #end(value) {
        this.#send();
        const { commandBuffer, held, stamps } = this.#recording;
        this.#recording = null;
        if (value !== null) {
            this.#waits.record(commandBuffer, value);
        }
        this.#buffers.end(commandBuffer);
        return { commandBuffer, held, stamps };
    }

    // Lets go of what the submits that have run held, and resolves their waits; true if the
    // device answered (waits.js reads it every few polls of the word).
    #reclaim() {
        const { driver: { vk }, device } = this.#context;
        const value = new BigUint64Array(1);
        const result = vk.vkGetSemaphoreCounterValue(device, this.#semaphore, value);
        if (result < 0) {
            this.#lostIf(result);
            this.#waits.fail(new Error(`Vulkan: vkGetSemaphoreCounterValue failed (${result}).`));
            return false;
        }
        this.#done = value[0];
        while (this.#inFlight.length > 0 && this.#inFlight[0].value <= this.#done) {
            const { commandBuffer, held, stamps } = this.#inFlight.shift();
            this.#buffers.takeBack(commandBuffer);
            held.forEach((release) => release());
            stamps?.finish(this.#timing());
        }
        this.#waits.settle(this.#done);
        return true;
    }

    #lostIf(result) {
        if (result === VK_ERROR_DEVICE_LOST) {
            this.#onLost("Vulkan reported the device lost (VK_ERROR_DEVICE_LOST): a driver reset, or a kernel that ran past Windows' 2 seconds");
        }
    }
}
