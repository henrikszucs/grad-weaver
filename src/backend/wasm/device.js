// The device of a "wasm" resource: one WebAssembly memory (memory.js), which holds the buffers of
// its plans and its variables, counted per resource for gw.memory(). Its memory is host memory,
// so the "js" kernels run on it as they are; with more than one thread it is shared memory, which
// the pool of worker threads (backend/cpu/threads/pool.js) computes on too: the device shares its
// memory and its kernels' modules with the pool's workers (instanceKey()), whose jobs then call the
// modules' functions on their own instances (threads.js). What CPU devices share is in
// backend/cpu/device.js.

import { requireRoom } from "../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../core/memory.js";
import { OutOfMemoryError } from "../../errors.js";
import { CpuDevice } from "../cpu/device.js";
import { WasmMemory } from "./memory.js";
import { addInstance, removeInstances } from "./threads.js";

// Devices made so far, which makes the keys of their modules unique on every thread.
let devices = 0;

export class WasmDevice extends CpuDevice {
    // Variables live in the device's memory too (see core/runtime/variables/memory-store.js).
    holdsVariables = true;
    #memory;
    // The keys of the instances, on every thread, of the WebAssembly modules that its kernels run
    // over its memory (threads.js): module -> key.
    #keys = new Map();
    #serial = ++devices;

    constructor(resource, pool = null) {
        super(resource, pool);
        this.#memory = new WasmMemory({ "shared": pool !== null });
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

    /**
     * The key under which every thread that computes the device's jobs finds its instance of a
     * module over the device's memory (threads.js exportsOf()), made once per module: the calling
     * thread's is made here, the workers of its pool make theirs from the module and the memory,
     * which the first call for a module shares with them. A module imports the memory as "env"
     * "memory", shared where the device's is, and may import functions of Math (threads.js).
     */
    instanceKey(module) {
        const { memory } = this.#requireMemory();
        let key = this.#keys.get(module);
        if (key === undefined) {
            key = `wasm${this.#serial}/${this.#keys.size}`;
            addInstance(key, module, memory);
            this.#keys.set(module, key);
            this.pool?.share(key, { module, memory });
        }
        return key;
    }

    // Raised whenever the memory grows, which makes every typed array over it stale: whoever holds
    // one makes it again with arrayOf() when this has changed since.
    get generation() {
        return this.#requireMemory().generation;
    }

    // A region of the memory (memory.js), not a buffer of its own: see arrayOf().
    allocate(byteLength) {
        const memory = this.#requireMemory();
        requireRoom(this.resource, byteLength);
        let region;
        try {
            region = memory.allocate(byteLength);
        } catch (error) {
            // The engine reports memory it cannot provide as a RangeError.
            throw new OutOfMemoryError(this.resource, byteLength, { "cause": error });
        }
        trackBytes(this.resource, byteLength);
        return region;
    }

    free(region) {
        if (this.#memory?.free(region)) {
            untrackBytes(this.resource, region.byteLength);
        }
    }

    // A typed array over an allocated region, valid until the generation changes.
    arrayOf(region, ArrayType, length) {
        return this.#requireMemory().arrayOf(region, ArrayType, length);
    }

    // The memory goes with the device: the regions and the typed arrays over them are not used
    // again, and gw.memory() no longer counts them.
    destroy() {
        if (this.#memory !== null) {
            untrackBytes(this.resource, this.#memory.allocatedBytes);
        }
        this.#memory = null;
        removeInstances(this.#keys.values());
        this.#keys.clear();
        super.destroy();
    }

    #requireMemory() {
        if (this.#memory === null) {
            throw this.removed();
        }
        return this.#memory;
    }
}
