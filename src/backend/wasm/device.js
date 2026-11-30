// The device of a "wasm" resource: one WebAssembly memory (memory.js), which holds the buffers of
// its plans and its variables, counted per resource for gw.memory(). Its memory is host memory,
// so the "js" kernels run on it as they are; with more than one thread it is shared memory, which
// the pool of worker threads (backend/js/threads/pool.js) computes on too.

import { trackBytes, untrackBytes } from "../../core/memory.js";
import { OutOfMemoryError, ResourceLostError } from "../../errors.js";
import { WasmMemory } from "./memory.js";

export class WasmDevice {
    // Kernels read and write host memory directly (see core/runtime/executable/host-plan.js).
    hostMemory = true;
    // Variables live in the device's memory too (see core/runtime/variables/memory-store.js).
    holdsVariables = true;
    features = new Set();
    // The worker threads that share the heaviest kernels' work with the calling thread, or null.
    pool;
    #resource;
    #memory;
    // The instances of the WebAssembly modules that its kernels run, over its memory: module ->
    // the instance's exports.
    #instances = new Map();

    constructor(resource, pool = null) {
        this.#resource = resource;
        this.pool = pool;
        this.#memory = new WasmMemory({ "shared": pool !== null });
    }

    // The threads that compute the device's steps, the calling one included.
    get threads() {
        return this.pool?.threads ?? 1;
    }

    // False once the resource was removed.
    get alive() {
        return this.#memory !== null;
    }

    // The WebAssembly.Memory, which modules of the device import.
    get memory() {
        return this.#requireMemory().memory;
    }

    // True if the memory is shared with worker threads: modules must import it as shared.
    get shared() {
        return this.pool !== null;
    }

    // True if a typed array is over the device's memory, as its kernels need their operands (see
    // core/runtime/executable/host-memory.js).
    contains(array) {
        return array.buffer === this.#requireMemory().memory.buffer;
    }

    // The exports of a module's instance over the device's memory, made once per module. The
    // module imports the memory as "env" "memory", shared where the device's is.
    instantiate(module) {
        const memory = this.#requireMemory().memory;
        let exports = this.#instances.get(module);
        if (exports === undefined) {
            exports = new WebAssembly.Instance(module, { "env": { memory } }).exports;
            this.#instances.set(module, exports);
        }
        return exports;
    }

    // Raised whenever the memory grows, which makes every typed array over it stale: whoever holds
    // one makes it again with arrayOf() when this has changed since.
    get generation() {
        return this.#requireMemory().generation;
    }

    // A region of the memory (memory.js), not a buffer of its own: see arrayOf().
    allocate(byteLength) {
        const memory = this.#requireMemory();
        let region;
        try {
            region = memory.allocate(byteLength);
        } catch (error) {
            // The engine reports memory it cannot provide as a RangeError.
            throw new OutOfMemoryError(this.#resource, byteLength, { "cause": error });
        }
        trackBytes(this.#resource, byteLength);
        return region;
    }

    free(region) {
        if (this.#memory?.free(region)) {
            untrackBytes(this.#resource, region.byteLength);
        }
    }

    // A typed array over an allocated region, valid until the generation changes.
    arrayOf(region, ArrayType, length) {
        return this.#requireMemory().arrayOf(region, ArrayType, length);
    }

    // Kernels run at once on this backend, so there is nothing to send.
    async submit() {}

    // The memory goes with the device: the regions and the typed arrays over them are not used
    // again, and gw.memory() no longer counts them.
    destroy() {
        if (this.#memory !== null) {
            untrackBytes(this.#resource, this.#memory.allocatedBytes);
        }
        this.#memory = null;
        this.#instances.clear();
        this.pool?.destroy();
        this.pool = null;
    }

    #requireMemory() {
        if (this.#memory === null) {
            throw new ResourceLostError(this.#resource, "it was removed");
        }
        return this.#memory;
    }
}
