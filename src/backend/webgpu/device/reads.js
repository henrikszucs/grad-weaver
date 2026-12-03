// The reads of a WebGPU device (index.js read()): each copies a buffer into a staging buffer that
// the host can map, recorded with the device's work; the next submit maps them and resolves each
// with its values (buffers.js finishRead()). Staging buffers are kept for later reads of their
// size, a few of each.

import { finishRead, MAP_MODE_READ, paddedSize, USAGE_COPY_DST, USAGE_MAP_READ } from "./buffers.js";
import { layoutOf } from "../dtypes/index.js";

// Staging buffers of one size that the device keeps for reads, at most: enough for the reads of
// two steps in flight.
const KEPT_STAGING = 4;

export class Reads {
    #gpu;
    #commands;
    #scopes;
    #target;
    // Reads queued since the last submit: { staging, size, dtype, count, resolve, reject }.
    #queued = [];
    // Size -> staging buffers for reads, mapped and unmapped again, kept for the next reads.
    #staging = new Map();
    #cleared = false;

    constructor(gpu, commands, scopes, target) {
        this.#gpu = gpu;
        this.#commands = commands;
        this.#scopes = scopes;
        this.#target = target;
    }

    // Queues a read of `count` elements of a dtype. Resolves to them, in the dtype's typed
    // array, after the next submit; rejects with the submit's error where it fails, which the
    // caller has from the submit already: the rejection is marked handled, so that a caller that
    // stops at the failed submit (a step whose resource is removed) leaves none unhandled.
    start(buffer, dtype, count) {
        const size = paddedSize(count * layoutOf(dtype, this.#target).bytes);
        const staging = this.#staging.get(size)?.pop() ?? this.#scopes.run(() => this.#gpu.createBuffer({ size, "usage": USAGE_MAP_READ | USAGE_COPY_DST }));
        this.#commands.endPass();
        this.#scopes.open();
        this.#commands.encoder().copyBufferToBuffer(buffer, 0, staging, 0, size);
        const values = new Promise((resolve, reject) => this.#queued.push({ staging, size, dtype, count, resolve, reject }));
        values.catch(() => {});
        return values;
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
        return { reads, mapped };
    }

    // Fails the reads queued and lets go of every staging buffer: the device is gone.
    clear(error) {
        this.#cleared = true;
        this.#queued.forEach((read) => read.reject(error));
        this.#queued = [];
        [...this.#staging.values()].flat().forEach((staging) => staging.destroy());
        this.#staging.clear();
    }

    // Keeps the staging buffer of a finished read for another read, or destroys it.
    #keep({ staging, size }) {
        const kept = this.#staging.get(size) ?? [];
        if (this.#cleared || kept.length >= KEPT_STAGING) {
            staging.destroy();
            return;
        }
        kept.push(staging);
        this.#staging.set(size, kept);
    }
}
