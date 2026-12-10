// The device of a "js" resource: this process's memory, whose buffers are counted per resource
// for gw.memory(). With more than one thread, its buffers are shared memory, which its pool of
// worker threads (../cpu/threads/pool.js) computes on too. What CPU devices share is in
// ../cpu/device.js.

import { limitOf, requireRoom } from "../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../core/memory.js";
import { OutOfMemoryError } from "../../errors.js";
import { CpuDevice } from "../cpu/device.js";

// A "js" device is this process's memory. Buffers are ArrayBuffers, or SharedArrayBuffers where
// the device has threads.
export class JsDevice extends CpuDevice {
    #buffers = new Set();
    #destroyed = false;
    // Variables are plain arrays of this process, which gw.memory() does not count; on a resource
    // with a limit they are buffers of the device, so that the limit holds for them.
    holdsVariables;

    constructor(resource, pool = null) {
        super(resource, pool);
        this.holdsVariables = limitOf(resource) !== undefined;
    }

    // False once the resource was removed.
    get alive() {
        return !this.#destroyed;
    }

    allocate(byteLength) {
        if (this.#destroyed) {
            throw this.removed();
        }
        requireRoom(this.resource, byteLength);
        let buffer;
        try {
            buffer = this.pool === null ? new ArrayBuffer(byteLength) : new SharedArrayBuffer(byteLength);
        } catch (error) {
            // The engine reports memory it cannot provide as a RangeError.
            throw new OutOfMemoryError(this.resource, byteLength, { "cause": error });
        }
        this.#buffers.add(buffer);
        trackBytes(this.resource, byteLength);
        return buffer;
    }

    free(buffer) {
        if (this.#buffers.delete(buffer)) {
            untrackBytes(this.resource, buffer.byteLength);
        }
    }

    // A typed array over an allocated buffer. (A device whose memory can grow, "wasm", also has a
    // `generation`, after which such arrays are made again.)
    arrayOf(buffer, ArrayType, length) {
        return new ArrayType(buffer, 0, length);
    }

    destroy() {
        this.#destroyed = true;
        for (const buffer of [...this.#buffers]) {
            this.free(buffer);
        }
        super.destroy();
    }
}
