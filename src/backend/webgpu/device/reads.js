// The reads of a WebGPU device (index.js read()): each copies a buffer into a staging buffer that
// the host can map, recorded with the device's work; the next submit maps them and resolves each
// with its values (buffers.js finishRead()), the queue nudged while they wait (nudges.js).
// Staging buffers are kept for later reads of their size: a few of each size, none above
// LARGEST_KEPT, and MOST_KEPT_BYTES in all, the sizes read longest ago let go first. They are not
// counted in gw.memory(), which counts what models and tensors hold: a resource whose models and
// tensors are freed counts nothing.

import { finishRead, MAP_MODE_READ, paddedSize, USAGE_COPY_DST, USAGE_MAP_READ } from "./buffers.js";
import { layoutOf } from "../dtypes.js";
import { Nudges } from "./nudges.js";

// Staging buffers of one size that the device keeps for reads, at most: enough for the reads of
// two steps in flight.
const KEPT_STAGING = 4;
// The largest staging buffer kept (16 MB: a larger read makes its own each time, which costs
// little next to the read), and the bytes kept in all (64 MB).
const LARGEST_KEPT = 2 ** 24;
const MOST_KEPT_BYTES = 2 ** 26;

export class Reads {
    #gpu;
    #commands;
    #scopes;
    #target;
    #nudges;
    // Reads queued since the last submit: { staging, size, dtype, count, resolve, reject }.
    #queued = [];
    // Size -> staging buffers for reads, mapped and unmapped again, kept for the next reads; the
    // sizes in the order they were last used, and the bytes of all.
    #staging = new Map();
    #keptBytes = 0;
    #cleared = false;

    constructor(gpu, commands, scopes, target) {
        this.#gpu = gpu;
        this.#commands = commands;
        this.#scopes = scopes;
        this.#target = target;
        this.#nudges = new Nudges(gpu.queue, commands);
    }

    // Queues a read of `count` elements of a dtype. Resolves to them, in the dtype's typed
    // array, after the next submit; rejects with the submit's error where it fails, which the
    // caller has from the submit already: the rejection is marked handled, so that a caller that
    // stops at the failed submit (a step whose resource is removed) leaves none unhandled.
    start(buffer, dtype, count) {
        const size = paddedSize(count * layoutOf(dtype, this.#target).bytes);
        const staging = this.#take(size) ?? this.#scopes.run(() => this.#gpu.createBuffer({ size, "usage": USAGE_MAP_READ | USAGE_COPY_DST }));
        this.#commands.endPass();
        this.#scopes.open();
        this.#commands.encoder().copyBufferToBuffer(buffer, 0, staging, 0, size);
        const values = new Promise((resolve, reject) => this.#queued.push({ staging, size, dtype, count, resolve, reject }));
        values.catch(() => {});
        return values;
    }

    // True while reads are queued for the next submit.
    get waiting() {
        return this.#queued.length > 0;
    }

    // At a submit, once the work is sent: the reads queued since the last, and a Promise of each
    // mapped and resolved.
    take() {
        const reads = this.#queued;
        this.#queued = [];
        const mapped = reads.map((read) => read.staging.mapAsync(MAP_MODE_READ).then(() => {
            try {
                finishRead(read, this.#target);
            } catch (error) {
                read.staging.destroy();
                throw error;
            }
            this.#keep(read);
        }, (error) => {
            read.staging.destroy();
            throw error;
        }));
        if (mapped.length > 0) {
            this.#nudges.during(Promise.allSettled(mapped));
        }
        return { reads, mapped };
    }

    // Fails the reads queued, whose work is given up unsent: their staging buffers, which nothing
    // was copied into, are kept for other reads.
    abandon(error) {
        const reads = this.#queued;
        this.#queued = [];
        for (const read of reads) {
            read.reject(error);
            this.#keep(read);
        }
    }

    // Fails the reads queued and lets go of every staging buffer, theirs too: the device is gone
    // (and where it is the application's, it stays open: nothing of the resource's is left there).
    clear(error) {
        this.#cleared = true;
        this.#nudges.stop();
        this.abandon(error);
        [...this.#staging.values()].flat().forEach((staging) => staging.destroy());
        this.#staging.clear();
        this.#keptBytes = 0;
    }

    // A kept staging buffer of a size, or undefined.
    #take(size) {
        const kept = this.#staging.get(size);
        if (kept === undefined) {
            return undefined;
        }
        this.#keptBytes -= size;
        const staging = kept.pop();
        if (kept.length === 0) {
            this.#staging.delete(size);
        }
        return staging;
    }

    // Keeps the staging buffer of a finished read for another read, or destroys it; then lets go
    // of the sizes used longest ago while more than MOST_KEPT_BYTES are kept.
    #keep({ staging, size }) {
        const kept = this.#staging.get(size) ?? [];
        if (this.#cleared || size > LARGEST_KEPT || kept.length >= KEPT_STAGING) {
            staging.destroy();
            return;
        }
        kept.push(staging);
        // Last in the Map's order: the size used last.
        this.#staging.delete(size);
        this.#staging.set(size, kept);
        this.#keptBytes += size;
        while (this.#keptBytes > MOST_KEPT_BYTES) {
            const [oldest, buffers] = this.#staging.entries().next().value;
            buffers.pop().destroy();
            this.#keptBytes -= oldest;
            if (buffers.length === 0) {
                this.#staging.delete(oldest);
            }
        }
    }
}
