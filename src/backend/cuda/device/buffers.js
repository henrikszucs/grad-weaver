// The buffers of a "cuda" device: ranges of its memory (memory.js), each counted in gw.memory()
// while it lives, and those freed, which no work may use any more.

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError } from "../../../errors.js";

// Buffer sizes are multiples of 4 bytes, and never 0, as on the other GPUs.
export const paddedSize = (byteLength) => Math.max(4, Math.ceil(byteLength / 4) * 4);

export class Buffers {
    #resource;
    #name;
    #largest;
    #memory;
    #call;
    // buffer -> its bytes, for gw.memory(); and the buffers freed, refused afterwards.
    #sizes = new Map();
    #freed = new WeakSet();

    /**
     * Of a device: its resource, its GPU's name, the bytes of the largest buffer the GPU holds, its
     * memory (memory.js), and `call(action)`, which runs a call into the driver in its context.
     */
    constructor({ resource, name, largest, memory, call }) {
        this.#resource = resource;
        this.#name = name;
        this.#largest = largest;
        this.#memory = memory;
        this.#call = call;
    }

    // A buffer: { block, offset, size, address } (memory.js), counted in gw.memory().
    allocate(byteLength) {
        const size = paddedSize(byteLength);
        if (size > this.#largest) {
            throw new OutOfMemoryError(this.#resource, byteLength, { "reason": `${this.#name} holds no buffer that large` });
        }
        requireRoom(this.#resource, size);
        const buffer = this.#call(() => this.#memory.allocate(size));
        this.#sizes.set(buffer, size);
        trackBytes(this.#resource, size);
        return buffer;
    }

    // The bytes a buffer takes, as allocate() made it; 0 for one that is not of this device.
    allocatedBytes(buffer) {
        return this.#sizes.get(buffer) ?? 0;
    }

    // Frees a buffer once; its memory is given back unless `release` is false (the device is gone,
    // and its memory with it).
    free(buffer, release = true) {
        const size = this.#sizes.get(buffer);
        if (size !== undefined) {
            this.#sizes.delete(buffer);
            this.#freed.add(buffer);
            untrackBytes(this.#resource, size);
            if (release) {
                this.#call(() => this.#memory.release(buffer));
            }
        }
    }

    // Frees every buffer, the device gone.
    freeAll() {
        for (const buffer of [...this.#sizes.keys()]) {
            this.free(buffer, false);
        }
    }

    // Throws if one of `buffers` was freed: work would use memory that is no more.
    requireLive(...buffers) {
        if (buffers.some((buffer) => this.#freed.has(buffer))) {
            throw new Error(`A buffer of resource "${this.#resource}" was used after it was freed: a tensor is disposed only after the work that reads it has ended.`);
        }
    }
}
