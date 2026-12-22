// The waits for a "vulkan" device's work (commands.js): until() resolves once a submit has run. A
// submit whose reads are waited for ends with its number written by the GPU into a word of
// host-visible, coherent memory (record()), after a barrier that orders the write after all the
// submit's work and makes what it wrote available to the host; a wait resolves once the word has
// the number, read with Atomics.load, an acquire (on ARM no later load of the results is taken
// before it), polled on each turn of the event loop (../../gpu/polls.js). The timeline semaphore,
// read every SEMAPHORE_EVERY polls (Commands' reclaim()), lets go of what the work held, tells a
// lost device, and ends the waits the word does not: those of a device whose `endsByWord` is false,
// or timed by a tool. On the RTX 3090 NVIDIA's driver tells a submit's end by the semaphore or a
// fence 20 µs after the GPU has written the word (tests/bench/kernels/vulkan-latency.mjs), a sixth
// of a prediction of one sample. Vulkan orders the host's reads after a wait on a semaphore or a
// fence, not after a write the host sees: reading results once the word has their submit's number
// is the owner's decision 2 of docs/plans/done/2026-12-22-vulkan-time-between-kernels.md (step 3), and
// tests/cases/vulkan/ends.js reads them so, many times, beside the semaphore's. The word holds the
// low 32 bits of a number, compared as such: a wait is never 2^31 submits behind.

import { ALL_COMMANDS, HOST, HOST_READ, MEMORY_WRITE, TRANSFER, TRANSFER_WRITE } from "../driver/flags.js";
import { Poller } from "../../gpu/polls.js";
import { Blocks, DEVICE_LOCAL, HOST_CACHED, HOST_COHERENT, HOST_VISIBLE } from "./memory.js";

// Polls of the word between reads of the semaphore, a call into Vulkan (about 1 µs).
const SEMAPHORE_EVERY = 16;
// The block the word is a range of.
const WORD_BLOCK = 4096;

// The low 32 bits of a submit's number, as the word holds it.
const low = (value) => Number(value & 0xffffffffn);

// Whether the word, as read once (the GPU may write it between two reads), has reached `value`.
const reaches = (word, value) => ((word - low(value)) | 0) >= 0;

export class Waits {
    #vk;
    #blocks;
    #word;
    // The word as the host reads it.
    #seen;
    #before;
    #reclaim;
    // The number of the last submit recorded with the word.
    #told = 0n;
    // { value, byWord, resolve, reject, since }
    #waits = [];
    #poller = new Poller();
    #polls = 0;
    // The device's end (destroy()), with which a later wait rejects: the word's memory is gone.
    #ended = null;

    /**
     * - context: the device's ({ driver, device, physical, resource })
     * - reclaim: reads the semaphore (Commands' #reclaim()), which settles the waits it has reached
     *            or fails them all where Vulkan failed
     */
    constructor(context, reclaim) {
        this.#vk = context.driver.vk;
        this.#reclaim = reclaim;
        // Where the host reads what the GPU wrote, as the reads' staging memory (transfers.js).
        this.#blocks = new Blocks(context, { "required": HOST_VISIBLE | HOST_COHERENT, "preferred": HOST_CACHED, "avoided": DEVICE_LOCAL, "mapped": true }, WORD_BLOCK);
        this.#word = this.#blocks.allocate(4);
        this.#seen = new Uint32Array(this.#word.mapped.buffer, this.#word.mapped.byteOffset, 1);
        Atomics.store(this.#seen, 0, 0);
        // Everything before the word's write: done, ordered before it, its writes available to the host.
        this.#before = context.driver.structure("VkMemoryBarrier", { "srcAccessMask": MEMORY_WRITE, "dstAccessMask": TRANSFER_WRITE | HOST_READ });
    }

    // Records the write of a submit's number (`value`, a bigint) into the word, after its work.
    record(commandBuffer, value) {
        this.#vk.vkCmdPipelineBarrier(commandBuffer, ALL_COMMANDS, TRANSFER | HOST, 0, 1, this.#before.bytes, 0, null, 0, null);
        this.#vk.vkCmdFillBuffer(commandBuffer, this.#word.block.buffer, BigInt(this.#word.offset), 4n, low(value));
        this.#told = value;
    }

    /**
     * Resolves once the submit numbered `value` has run: by the word where `byWord` and a submit at
     * or after it writes the word, else by the semaphore; `done`, the semaphore's value last read.
     */
    until(value, done, byWord) {
        if (this.#ended !== null) {
            return Promise.reject(this.#ended);
        }
        const told = byWord && value <= this.#told;
        if (value <= done || (told && reaches(Atomics.load(this.#seen, 0), value))) {
            return Promise.resolve();
        }
        return new Promise((resolve, reject) => {
            this.#waits.push({ value, "byWord": told, resolve, reject, "since": performance.now() });
            this.#poll();
        });
    }

    // Resolves the waits for the submits up to `done`, the semaphore's value.
    settle(done) {
        this.#end((wait) => wait.value <= done);
    }

    // Rejects every wait with `error`.
    fail(error) {
        this.#waits.splice(0).forEach((wait) => wait.reject(error));
    }

    // After the device has stopped: rejects every wait with `error`, and frees the word.
    destroy(error) {
        this.#ended = error;
        this.fail(error);
        this.#blocks.destroy();
    }

    // Resolves the waits that `ended` holds ended, each judged once: one judged twice, before and
    // after the GPU wrote the word, would be in neither part and never resolve.
    #end(ended) {
        const ready = [];
        const waiting = [];
        for (const wait of this.#waits) {
            (ended(wait) ? ready : waiting).push(wait);
        }
        if (ready.length > 0) {
            this.#waits = waiting;
            ready.forEach((wait) => wait.resolve());
        }
    }

    #poll() {
        this.#poller.poll(() => {
            // None left: they ended outside a poll (a reclaim's semaphore), or with the device, whose
            // word and semaphore are gone then (a read of the word's memory would fault).
            if (this.#waits.length === 0) {
                return null;
            }
            const word = Atomics.load(this.#seen, 0);
            this.#end((wait) => wait.byWord && reaches(word, wait.value));
            if (this.#waits.length > 0 && (++this.#polls % SEMAPHORE_EVERY === 0 || this.#waits.some((wait) => !wait.byWord))) {
                this.#reclaim();
            }
            return this.#waits.length > 0 ? Math.min(...this.#waits.map((wait) => wait.since)) : null;
        });
    }
}
