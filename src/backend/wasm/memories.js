// The memories of a "wasm" device. A 32-bit WebAssembly memory ends at 4 GiB (memory.js), so a
// device that needs more has several: a region is allocated in the first one that has room for
// it, growing it, and in a new one when none has. A model that fits one memory never gets a
// second, and nothing here costs it anything.
//
// JavaScript reads a region as a typed array wherever it is. A WebAssembly module sees only the
// memory it was instantiated on, so a kernel in WebAssembly needs its operands in one memory:
// where they are in several, together.js copies the fewest bytes it can into regions it borrows
// here for the call: from one of the operands' memories, which grows for it only if it is shared
// (growing an unshared memory detaches the arrays of the running step, while those over a shared
// one stay valid), or else from a memory kept for that purpose ("apart"), which nothing else is
// in and which may therefore grow in the middle of a step whatever it is.

import { WasmMemory } from "./memory.js";

export class WasmMemories {
    #shared;
    // The memories that hold regions, in the order they were made; the first always exists.
    #memories;
    // The memory that only borrowed regions are in, made when first needed.
    #apart = null;
    // Memories made so far, which numbers them (WasmMemory.id): the first is 0.
    #made = 0;

    /** - shared: true for memories that worker threads share */
    constructor({ shared = false } = {}) {
        this.#shared = shared;
        this.#memories = [this.#make()];
    }

    // A further memory is as large as the first can be.
    #make() {
        return new WasmMemory({ "shared": this.#shared, "id": this.#made++, "pages": this.#memories?.[0].pages });
    }

    // The first memory.
    get first() {
        return this.#memories[0];
    }

    // How many memories hold regions: 1 unless the first could not hold everything.
    get count() {
        return this.#memories.length;
    }

    // Raised whenever a memory that holds regions grows, which makes the typed arrays over it
    // stale. (The memory apart does not count: nobody keeps an array over it.)
    get generation() {
        let generation = 0;
        for (const memory of this.#memories) {
            generation += memory.generation;
        }
        return generation;
    }

    get allocatedBytes() {
        return this.#memories.reduce((sum, memory) => sum + memory.allocatedBytes, 0);
    }

    /**
     * A region of `byteLength` bytes, in the first memory that has room for it or can grow to, and
     * in a new one if none can. Throws a RangeError if the region is larger than a memory can be,
     * or if the engine cannot provide the memory.
     */
    allocate(byteLength) {
        let failure = null;
        for (const memory of this.#memories) {
            try {
                return memory.allocate(byteLength);
            } catch (error) {
                if (!(error instanceof RangeError)) {
                    throw error;
                }
                failure = error;
            }
        }
        if (byteLength > this.first.room) {
            throw new RangeError(`One value of ${byteLength} bytes does not fit a WebAssembly memory, which holds at most ${this.first.room} bytes of values.`, { "cause": failure });
        }
        // A new memory: kept only if it holds the region (an engine out of memory gives none).
        const memory = this.#make();
        const region = memory.allocate(byteLength);
        this.#memories.push(memory);
        return region;
    }

    /** Gives a region back, and returns true; false for one freed before, or of another device. */
    free(region) {
        return region.memory.free(region);
    }

    /** A typed array of `length` elements of `ArrayType` over a region, for the current buffer. */
    arrayOf(region, ArrayType, length) {
        return region.memory.arrayOf(region, ArrayType, length);
    }

    /** The memory (a WasmMemory) that the typed arrays over `buffer` are in, or null. */
    of(buffer) {
        for (const memory of this.#memories) {
            if (memory.owns(buffer)) {
                return memory;
            }
        }
        return this.#apart?.owns(buffer) ? this.#apart : null;
    }

    /**
     * Regions of these sizes in `memory`, for the length of a kernel's call, or null if it has no
     * room for them all: an unshared memory is not grown for them (see the top), but before the
     * next step (settle()), so that the step's calls find the room.
     */
    borrow(memory, sizes) {
        const regions = [];
        for (const size of sizes) {
            let region = null;
            try {
                region = memory.allocate(size, this.#shared, true);
            } catch (error) {
                if (!(error instanceof RangeError)) {
                    throw error;
                }
            }
            if (region === null) {
                this.giveBack(regions);
                if (!this.#shared) {
                    memory.wanted = Math.max(memory.wanted, sizes.reduce((sum, bytes) => sum + bytes + 16, 0));
                }
                return null;
            }
            regions.push(region);
        }
        return regions;
    }

    /**
     * Between steps: grows the unshared memories in which calls wanted to borrow regions and found
     * no room, which raises the generation as any growth does.
     */
    settle() {
        for (const memory of this.#memories) {
            if (memory.wanted > 0) {
                memory.settle();
            }
        }
    }

    /**
     * Regions of these sizes in the memory apart, which grows as it must. Throws a RangeError
     * where they do not fit one memory together, or the engine cannot provide it.
     */
    borrowApart(sizes) {
        this.#apart ??= this.#make();
        const regions = [];
        try {
            for (const size of sizes) {
                regions.push(this.#apart.allocate(size, true, true));
            }
        } catch (error) {
            this.giveBack(regions);
            throw error;
        }
        return regions;
    }

    /** Gives borrowed regions back. */
    giveBack(regions) {
        for (const region of regions) {
            region.memory.free(region);
        }
    }
}
