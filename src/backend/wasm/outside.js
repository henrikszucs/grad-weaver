// The values of a "wasm" device that no WebAssembly memory can hold: a 32-bit memory ends at
// 4 GiB (memory.js), so a value larger than a memory's room has a buffer of its own outside them,
// an ArrayBuffer, or a SharedArrayBuffer where the device has threads. JavaScript reads it as a
// typed array like any other value. A WebAssembly module cannot: a kernel in WebAssembly with
// such an operand is computed by the "js" kernel of its op instead, which gives the same results
// bit for bit (together.js, kernels/register.js). To the device's regions this is one more
// memory, which never grows: `id` -1, in no instance's reach.

// The most elements of such a value: kernels in JavaScript keep some indices in 32 bits (the tap
// offsets of the convolutions and of resample, the index maps of a broadcast input), so a value
// of 2^31 elements or more (8 GiB of float32) is refused rather than computed wrongly.
export const MOST_ELEMENTS = 2 ** 31 - 1;

export class OutsideValues {
    id = -1;
    #shared;
    // region -> its buffer
    #buffers = new Map();
    #owned = new WeakSet();
    allocatedBytes = 0;
    // True once a region was allocated here.
    used = false;

    /** - shared: true for buffers that worker threads share */
    constructor(shared) {
        this.#shared = shared;
    }

    /** A region of `byteLength` bytes, a buffer of its own. Throws a RangeError where the engine has none. */
    allocate(byteLength) {
        const buffer = this.#shared ? new SharedArrayBuffer(byteLength) : new ArrayBuffer(byteLength);
        const region = { "memory": this, "offset": 0, byteLength };
        this.#buffers.set(region, buffer);
        this.#owned.add(buffer);
        this.used = true;
        this.allocatedBytes += byteLength;
        return region;
    }

    /** Gives a region back, and returns true; false for one freed before. */
    free(region) {
        if (!this.#buffers.delete(region)) {
            return false;
        }
        this.allocatedBytes -= region.byteLength;
        return true;
    }

    /** A typed array of `length` elements of `ArrayType` over a region. */
    arrayOf(region, ArrayType, length = region.byteLength / ArrayType.BYTES_PER_ELEMENT) {
        if (length > MOST_ELEMENTS) {
            throw new RangeError(`One value of ${length} elements is more than a "wasm" resource computes outside its WebAssembly memories: at most ${MOST_ELEMENTS} elements.`);
        }
        return new ArrayType(this.#buffers.get(region), 0, length);
    }

    /** True if `buffer` is a region's here. */
    owns(buffer) {
        return this.#owned.has(buffer);
    }
}
