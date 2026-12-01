// The device of a "js" resource: this process's memory, whose buffers are counted per resource
// for gw.memory(). With more than one thread, its buffers are shared memory, which its pool of
// worker threads (threads/pool.js) computes on too. See "Backend interface" in
// docs/plans/2026-11-27-core-architecture.md.

import { trackBytes, untrackBytes } from "../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../errors.js";

// A "js" device is this process's memory. Buffers are ArrayBuffers, or SharedArrayBuffers where
// the device has threads.
export class JsDevice {
    // Kernels read and write host memory directly (see core/runtime/executable/host-plan.js).
    hostMemory = true;
    features = new Set();
    // The worker threads that share the heaviest kernels' work with the calling thread, or null.
    pool;
    #resource;
    #buffers = new Set();
    #destroyed = false;

    constructor(resource, pool = null) {
        this.#resource = resource;
        this.pool = pool;
    }

    // The threads that compute the device's steps.
    get threads() {
        return this.pool?.threads ?? 1;
    }

    // The thread indices of its jobs, for scratch memory of each thread's own (see ThreadPool).
    get slots() {
        return this.pool?.slots ?? 1;
    }

    // True if its steps return Promises: its pool's workers compute, and the calling thread waits
    // for them asynchronously (see threads/pool.js).
    get asynchronous() {
        return this.pool?.asynchronous ?? false;
    }

    // False once the resource was removed.
    get alive() {
        return !this.#destroyed;
    }

    allocate(byteLength) {
        if (this.#destroyed) {
            throw new ResourceLostError(this.#resource, "it was removed");
        }
        let buffer;
        try {
            buffer = this.pool === null ? new ArrayBuffer(byteLength) : new SharedArrayBuffer(byteLength);
        } catch (error) {
            // The engine reports memory it cannot provide as a RangeError.
            throw new OutOfMemoryError(this.#resource, byteLength, { "cause": error });
        }
        this.#buffers.add(buffer);
        trackBytes(this.#resource, byteLength);
        return buffer;
    }

    free(buffer) {
        if (this.#buffers.delete(buffer)) {
            untrackBytes(this.#resource, buffer.byteLength);
        }
    }

    // A typed array over an allocated buffer. (A device whose memory can grow, "wasm", also has a
    // `generation`, after which such arrays are made again.)
    arrayOf(buffer, ArrayType, length) {
        return new ArrayType(buffer, 0, length);
    }

    // Kernels run at once on this backend, so there is nothing to send.
    async submit() {}

    destroy() {
        this.#destroyed = true;
        for (const buffer of [...this.#buffers]) {
            this.free(buffer);
        }
        this.pool?.destroy(new ResourceLostError(this.#resource, "it was removed"));
        this.pool = null;
    }
}
