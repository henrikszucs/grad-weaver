// The device of a "wasm" resource: a WebAssembly memory (memory.js), which holds the buffers of
// its plans and its variables, counted per resource for gw.memory(); and further memories once
// the first, which ends at 4 GiB, cannot hold them all (memories.js). Its memory is host memory,
// so the "js" kernels run on it as they are; with more than one thread it is shared memory, which
// the pool of worker threads (backend/cpu/threads/pool.js) computes on too: the device shares its
// memories and its kernels' modules with the pool's workers (instanceKey(), keyFor()), whose jobs
// then call the modules' functions on their own instances (threads.js). A kernel in WebAssembly
// whose operands are in several memories gets them in one for its call (together.js); a value
// larger than a memory is outside them all (outside.js), and JavaScript computes with it. What
// CPU devices share is in backend/cpu/device.js.

import { requireRoom } from "../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../core/memory.js";
import { OutOfMemoryError } from "../../errors.js";
import { CpuDevice } from "../cpu/device.js";
import { WasmMemories } from "./memories.js";
import { addInstance, removeInstances } from "./threads.js";
import { together } from "./together.js";

// Devices made so far, which makes the keys of their modules unique on every thread.
let devices = 0;

export class WasmDevice extends CpuDevice {
    // Variables live in the device's memory too (see core/runtime/variables/memory-store.js).
    holdsVariables = true;
    #memory;
    // The keys of the instances, on every thread, of the WebAssembly modules that its kernels run
    // over its first memory (threads.js): module -> key.
    #keys = new Map();
    // Those over its other memories, made when a kernel first runs there (keyFor()): key ->
    // module, and the keys made.
    #modules = new Map();
    #placed = new Set();
    #serial = ++devices;

    constructor(resource, pool = null) {
        super(resource, pool);
        this.#memory = new WasmMemories({ "shared": pool !== null });
    }

    // False once the resource was removed.
    get alive() {
        return this.#memory !== null;
    }

    // The first WebAssembly.Memory, and the only one of a device that fits 4 GiB.
    get memory() {
        return this.#requireMemory().first.memory;
    }

    // How many memories hold its values: 1 unless they did not fit the first.
    get memoryCount() {
        return this.#requireMemory().count;
    }

    // True while every value is in the first memory: a kernel's operands are together as they are.
    get inOneMemory() {
        const memories = this.#requireMemory();
        return memories.count === 1 && !memories.scattered;
    }

    // True if the memory is shared with worker threads: modules must import it as shared.
    get shared() {
        return this.pool !== null;
    }

    // True if a typed array is over a memory of the device, as its kernels need their operands
    // (see core/runtime/executable/host-memory.js).
    contains(array) {
        const memories = this.#requireMemory();
        return memories.of(array.buffer) !== null || memories.outside(array.buffer);
    }

    /**
     * The key under which every thread that computes the device's jobs finds its instance of a
     * module over the device's first memory (threads.js exportsOf()), made once per module: the
     * calling thread's is made here, the workers of its pool make theirs from the module and the
     * memory, which the first call for a module shares with them. A module imports the memory as
     * "env" "memory", shared where the device's is, and may import functions of Math (threads.js).
     * A kernel that runs gives a job the key of the memory its operands are in: keyFor().
     */
    instanceKey(module) {
        const { memory } = this.#requireMemory().first;
        let key = this.#keys.get(module);
        if (key === undefined) {
            key = `wasm${this.#serial}/${this.#keys.size}`;
            addInstance(key, module, memory);
            this.#keys.set(module, key);
            this.#modules.set(key, module);
            this.pool?.share(key, { module, memory });
        }
        return key;
    }

    /**
     * The key of the instances, of the module that instanceKey() gave `key` for, over the memory
     * that `array` (an operand of a kernel, all of which are in one memory: together.js) is in:
     * `key` itself in the first memory, and a key of its own in another, whose instances are made
     * and shared as instanceKey() does when a kernel first runs there.
     */
    keyFor(key, array) {
        const memories = this.#requireMemory();
        if (memories.count === 1) {
            return key;
        }
        const { id, memory } = memories.of(array.buffer);
        if (id === 0) {
            return key;
        }
        const own = `${key}@${id}`;
        if (!this.#placed.has(own)) {
            const module = this.#modules.get(key);
            addInstance(own, module, memory);
            this.#placed.add(own);
            this.pool?.share(own, { module, memory });
        }
        return own;
    }

    // The bytes, now, of the memory that a typed array is in: what a thread's view of that memory
    // must cover (threads.js bufferOf()), also where the array is over a buffer from before the
    // memory grew.
    bytesAround(array) {
        return this.#requireMemory().of(array.buffer).byteLength;
    }

    /**
     * A kernel's operands in one of its memories: see together() in together.js, which this
     * gives the device's memories.
     */
    together(reads, writes, scratch = null) {
        return together(this.#requireMemory(), reads, writes, scratch);
    }

    // Called before a step runs (core/runtime/executable/host-memory.js): the memories make the
    // room that the last steps' kernels wanted for their operands and that could not be made
    // while a step ran, and let go of the memory apart that no call used (memories.js), whose
    // instances are forgotten with it.
    settle() {
        const dropped = this.#requireMemory().settle();
        if (dropped >= 0) {
            const gone = [...this.#placed].filter((key) => key.endsWith(`@${dropped}`));
            removeInstances(gone);
            gone.forEach((key) => this.#placed.delete(key));
        }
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

    // A typed array over an allocated region, valid until the generation changes. (A value
    // outside the memories may be more than the engine, or the kernels, take as one array.)
    arrayOf(region, ArrayType, length) {
        const memories = this.#requireMemory();
        if (region.memory.id >= 0) {
            return memories.arrayOf(region, ArrayType, length);
        }
        try {
            return memories.arrayOf(region, ArrayType, length);
        } catch (error) {
            throw new OutOfMemoryError(this.resource, region.byteLength, { "cause": error });
        }
    }

    // The memory goes with the device: the regions and the typed arrays over them are not used
    // again, and gw.memory() no longer counts them.
    destroy() {
        if (this.#memory !== null) {
            untrackBytes(this.resource, this.#memory.allocatedBytes);
        }
        this.#memory = null;
        removeInstances([...this.#keys.values(), ...this.#placed]);
        this.#keys.clear();
        this.#modules.clear();
        this.#placed.clear();
        super.destroy();
    }

    #requireMemory() {
        if (this.#memory === null) {
            throw this.removed();
        }
        return this.#memory;
    }
}
