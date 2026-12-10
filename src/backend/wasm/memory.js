// The memory of a "wasm" device: one WebAssembly.Memory, which an arena allocator divides into
// regions. Kernels in WebAssembly address the regions directly, and JavaScript sees them as typed
// arrays over the memory's buffer.
//
// Growing the memory replaces its buffer. An unshared one is detached, which empties every typed
// array over it; a shared one stays valid at its old length. Either way, whoever holds a typed
// array over the memory makes it again when `generation` has changed (see arrayOf()).

// The size of a WebAssembly page, and the most pages a 32-bit memory can have (4 GiB).
const PAGE = 65536;
const MAX_PAGES = 65536;
// Regions start on multiples of this: every typed array's element size divides it, and so does
// a 128-bit SIMD value's.
const ALIGN = 16;

const roundUp = (value, multiple) => Math.ceil(value / multiple) * multiple;

/** A region of the memory: `offset` and `byteLength` in bytes. */
class Region {
    constructor(offset, byteLength) {
        this.offset = offset;
        this.byteLength = byteLength;
    }
}

export class WasmMemory {
    memory;
    // Raised whenever the memory grows, which replaces its buffer.
    generation = 0;
    // The free parts of the memory, sorted by offset, none adjacent to another: [{ offset, size }].
    #free = [];
    // The regions handed out, each with its size rounded up to ALIGN.
    #sizes = new Map();
    // The bytes the regions handed out were asked for.
    allocatedBytes = 0;

    /** - shared: true for a memory that worker threads share (SharedArrayBuffer) */
    constructor({ shared = false } = {}) {
        this.memory = new WebAssembly.Memory({ "initial": 1, "maximum": MAX_PAGES, shared });
        this.#free.push({ "offset": 0, "size": PAGE });
    }

    get byteLength() {
        return this.memory.buffer.byteLength;
    }

    /**
     * A region of at least `byteLength` bytes. Takes the first free part that fits, and grows the
     * memory if none does. Throws a RangeError if the memory cannot grow that much.
     */
    allocate(byteLength) {
        // Even an empty region gets an offset of its own, so that each one is freed once.
        const size = roundUp(Math.max(byteLength, 1), ALIGN);
        let index = this.#free.findIndex((part) => part.size >= size);
        if (index === -1) {
            this.#grow(size);
            index = this.#free.length - 1;
        }
        const part = this.#free[index];
        const region = new Region(part.offset, byteLength);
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
        return new ArrayType(this.memory.buffer, region.offset, length);
    }

    // Grows the memory so that its last free part holds `size` bytes. Grows by at least a quarter
    // of its size, so that a plan that allocates its buffers one by one grows it a few times only;
    // where the engine cannot provide that much, by what is needed.
    #grow(size) {
        const last = this.#free.at(-1);
        const end = this.byteLength;
        const tail = last !== undefined && last.offset + last.size === end ? last.size : 0;
        const needed = Math.ceil((size - tail) / PAGE);
        const current = end / PAGE;
        let pages = Math.min(Math.max(needed, Math.ceil(current / 4)), MAX_PAGES - current);
        if (pages < needed) {
            throw new RangeError(`WebAssembly memory cannot grow beyond ${MAX_PAGES * PAGE} bytes.`);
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
