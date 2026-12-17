// The memory of a "wasm" device: one WebAssembly.Memory, which an arena allocator divides into
// regions. Kernels in WebAssembly address the regions directly, and JavaScript sees them as typed
// arrays over the memory's buffer.
//
// Growing the memory replaces its buffer. An unshared one is detached, which empties every typed
// array over it; a shared one stays valid at its old length. Either way, whoever holds a typed
// array over the memory makes it again when `generation` has changed (see arrayOf()).
//
// A 32-bit memory ends at 4 GiB: a device that needs more has several of these (memories.js).
// The last 64th of a memory (64 MiB of 4 GiB) is kept for regions borrowed for a kernel's call
// (`borrowed`: the operands that together.js copies next to those in this memory), so that a
// memory full of values still has room for the small operands of a kernel whose large one it holds.

// The size of a WebAssembly page, and the most pages a 32-bit memory can have (4 GiB).
const PAGE = 65536;
export const MAX_PAGES = 65536;
// The most pages of the memories made from now on: MAX_PAGES, but for tests (setMemoryPages()).
let pageLimit = MAX_PAGES;

/**
 * Makes the memories made from now on end at `pages` pages (MAX_PAGES, 4 GiB, without an
 * argument). Not public: tests give a device small memories with it, so that it needs several
 * (tests/unit/backends/wasm-memories.test.js), and so does tests/bench/memory/wasm-memory.mjs.
 */
export function setMemoryPages(pages = MAX_PAGES) {
    pageLimit = pages;
}
// Regions start on multiples of this: every typed array's element size divides it, and so does
// a 128-bit SIMD value's.
const ALIGN = 16;

const roundUp = (value, multiple) => Math.ceil(value / multiple) * multiple;

/** A region of a memory (`memory`, a WasmMemory): `offset` and `byteLength` in bytes. */
class Region {
    constructor(memory, offset, byteLength) {
        this.memory = memory;
        this.offset = offset;
        this.byteLength = byteLength;
    }
}

export class WasmMemory {
    memory;
    // Which of its device's memories it is: 0 for the first (see memories.js).
    id;
    // The most pages it can have, and how many of them only borrowed regions may be in.
    pages;
    #kept;
    // The bytes that a call wanted to borrow here and could not, since an unshared memory does
    // not grow in the middle of a step: settle() makes room for as many, between steps.
    wanted = 0;
    // Raised whenever the memory grows, which replaces its buffer.
    generation = 0;
    // The free parts of the memory, sorted by offset, none adjacent to another: [{ offset, size }].
    #free = [];
    // The regions handed out, each with its size rounded up to ALIGN.
    #sizes = new Map();
    // The bytes the regions handed out were asked for.
    allocatedBytes = 0;
    // The buffers of a shared memory that typed arrays were made over (arrayOf()): they stay
    // valid when it grows, and the engine may give the memory a new buffer object at any time (V8
    // does when another shared memory grows), so a shared memory's arrays are known by these.
    #shared;
    #handed = new WeakSet();

    /**
     * - shared: true for a memory that worker threads share (SharedArrayBuffer)
     * - id:     which of its device's memories it is
     * - pages:  the most pages it can have (what setMemoryPages() set, or 4 GiB of them)
     */
    constructor({ shared = false, id = 0, pages = pageLimit } = {}) {
        this.id = id;
        this.pages = pages;
        this.#kept = Math.floor(pages / 64);
        this.#shared = shared;
        this.memory = new WebAssembly.Memory({ "initial": 1, "maximum": pages, shared });
        this.#free.push({ "offset": 0, "size": PAGE });
    }

    get byteLength() {
        return this.memory.buffer.byteLength;
    }

    // The most bytes it can have, and the most that regions which are not borrowed reach.
    get capacity() {
        return this.pages * PAGE;
    }

    get room() {
        return (this.pages - this.#kept) * PAGE;
    }

    // True if the typed arrays over `buffer` are in this memory, and valid: it is the memory's
    // buffer, or one that arrays of a shared memory were made over.
    owns(buffer) {
        return this.memory.buffer === buffer || this.#handed.has(buffer);
    }

    /**
     * A region of at least `byteLength` bytes. Takes the first free part that fits, and grows the
     * memory if none does: throws a RangeError if it cannot grow that much, or with `grow` false
     * returns null instead of growing (which leaves every typed array over the memory valid).
     * Only a `borrowed` region may reach into the memory's last 64th (see the top).
     */
    allocate(byteLength, grow = true, borrowed = false) {
        // Even an empty region gets an offset of its own, so that each one is freed once.
        const size = roundUp(Math.max(byteLength, 1), ALIGN);
        const bound = borrowed ? this.capacity : this.room;
        let index = this.#free.findIndex((part) => part.size >= size && part.offset + size <= bound);
        if (index === -1) {
            if (!grow) {
                return null;
            }
            this.#grow(size, bound);
            index = this.#free.length - 1;
        }
        const part = this.#free[index];
        const region = new Region(this, part.offset, byteLength);
        if (part.size === size) {
            this.#free.splice(index, 1);
        } else {
            part.offset += size;
            part.size -= size;
        }
        this.#sizes.set(region, size);
        this.allocatedBytes += byteLength;
        return region;
    }

    /**
     * Gives a region back, and returns true. Freeing one twice, or one of another memory, does
     * nothing and returns false.
     */
    free(region) {
        const size = this.#sizes.get(region);
        if (size === undefined) {
            return false;
        }
        this.#sizes.delete(region);
        this.allocatedBytes -= region.byteLength;
        this.#release(region.offset, size);
        return true;
    }

    /** A typed array of `length` elements of `ArrayType` over a region, for the current buffer. */
    arrayOf(region, ArrayType, length = region.byteLength / ArrayType.BYTES_PER_ELEMENT) {
        const { buffer } = this.memory;
        if (this.#shared) {
            this.#handed.add(buffer);
        }
        return new ArrayType(buffer, region.offset, length);
    }

    /**
     * Makes room, between steps, for what calls wanted to borrow and could not (`wanted`): grows
     * the memory until that much is free at its end, or as far as it can.
     */
    settle() {
        const bytes = Math.min(this.wanted, this.capacity - this.byteLength + this.#tail());
        this.wanted = 0;
        try {
            const region = bytes > 0 ? this.allocate(bytes, true, true) : null;
            if (region !== null) {
                this.free(region);
            }
        } catch (error) {
            // The engine has no more memory: the calls go on borrowing elsewhere.
            if (!(error instanceof RangeError)) {
                throw error;
            }
        }
    }

    // The bytes of the free part at the memory's end, or 0.
    #tail() {
        const last = this.#free.at(-1);
        return last !== undefined && last.offset + last.size === this.byteLength ? last.size : 0;
    }

    // Grows the memory so that its last free part holds `size` bytes below `bound`. Grows by at
    // least a quarter of its size, so that a plan that allocates its buffers one by one grows it a
    // few times only; where the engine cannot provide that much, by what is needed.
    #grow(size, bound) {
        const end = this.byteLength;
        const tail = this.#tail();
        const needed = Math.ceil((size - tail) / PAGE);
        const current = end / PAGE;
        let pages = Math.min(Math.max(needed, Math.ceil(current / 4)), bound / PAGE - current);
        if (end - tail + size > bound || pages < needed) {
            throw new RangeError(`WebAssembly memory cannot grow beyond ${bound} bytes.`);
        }
        // Throws a RangeError where the engine cannot provide the memory.
        try {
            this.memory.grow(pages);
        } catch (error) {
            if (pages === needed) {
                throw error;
            }
            pages = needed;
            this.memory.grow(pages);
        }
        this.generation++;
        this.#release(end, pages * PAGE);
    }

    // Adds a part to the free list, merged with its neighbours.
    #release(offset, size) {
        const free = this.#free;
        // The first free part after this one.
        let low = 0;
        let high = free.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (free[middle].offset < offset) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        const before = free[low - 1];
        const after = free[low];
        if (before !== undefined && before.offset + before.size === offset) {
            before.size += size;
            if (after !== undefined && offset + size === after.offset) {
                before.size += after.size;
                free.splice(low, 1);
            }
        } else if (after !== undefined && offset + size === after.offset) {
            after.offset = offset;
            after.size += size;
        } else {
            free.splice(low, 0, { offset, size });
        }
    }
}
