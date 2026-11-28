// The device of a "js" resource: this process's memory, whose buffers are counted per resource
// for gw.memory(). See "Backend interface" in docs/plans/core-architecture.md.

import { trackBytes, untrackBytes } from "../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../errors.js";

// A "js" device is this process's memory. Buffers are ArrayBuffers.
export class JsDevice {
    // Kernels read and write host memory directly (see core/runtime/executable/host-plan.js).
    hostMemory = true;
    features = new Set();
    #resource;
    #buffers = new Set();
    #destroyed = false;

    constructor(resource) {
        this.#resource = resource;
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
            buffer = new ArrayBuffer(byteLength);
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

    // Kernels run at once on this backend, so there is nothing to send.
    async submit() {}

    destroy() {
        this.#destroyed = true;
        for (const buffer of [...this.#buffers]) {
            this.free(buffer);
        }
    }
}
