// The buffers a WebGPU device allocated (index.js allocate(), free()): their sizes, counted in
// gw.memory() under the resource, and the ones already freed, so that work on a freed buffer is
// refused with an error that says so. A buffer freed while recorded work may use it is destroyed
// after that work is sent (commands.js).

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError } from "../../../errors.js";
import { paddedSize, USAGE_COPY_DST, USAGE_COPY_SRC, USAGE_STORAGE } from "./buffers.js";

export class Allocations {
    #gpu;
    #resource;
    #scopes;
    #commands;
    // buffer -> its size, for gw.memory()
    #sizes = new Map();
    #freed = new WeakSet();

    constructor(gpu, resource, { scopes, commands }) {
        this.#gpu = gpu;
        this.#resource = resource;
        this.#scopes = scopes;
        this.#commands = commands;
    }

    allocate(byteLength) {
        const size = paddedSize(byteLength);
        const largest = Math.min(this.#gpu.limits.maxBufferSize, this.#gpu.limits.maxStorageBufferBindingSize);
        if (size > largest) {
            throw new OutOfMemoryError(this.#resource, byteLength, { "reason": `the GPU's device holds no buffer that large, at most ${largest} bytes (WebGPU's maxBufferSize and maxStorageBufferBindingSize)` });
        }
        requireRoom(this.#resource, size);
        const buffer = this.#scopes.run(() => this.#gpu.createBuffer({ size, "usage": USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST }));
        this.#sizes.set(buffer, size);
        trackBytes(this.#resource, size);
        return buffer;
    }

    // The bytes a buffer takes, as allocate() made it; 0 for one that is not the device's.
    bytesOf(buffer) {
        return this.#sizes.get(buffer) ?? 0;
    }

    // Frees a buffer once; one freed already, or not the device's, is left alone.
    free(buffer) {
        const size = this.#sizes.get(buffer);
        if (size !== undefined) {
            this.#sizes.delete(buffer);
            this.#freed.add(buffer);
            untrackBytes(this.#resource, size);
            this.#commands.destroyLater(buffer);
        }
    }

    freeAll() {
        for (const buffer of [...this.#sizes.keys()]) {
            this.free(buffer);
        }
    }

    // Throws if one of `buffers` was freed: work would use memory that is no more (a tensor
    // disposed while a read of it, or a step it is fed to, had not started yet).
    requireLive(...buffers) {
        if (buffers.some((buffer) => this.#freed.has(buffer))) {
            throw new Error(`A buffer of resource "${this.#resource}" was used after it was freed: a tensor is disposed only after the work that reads it has ended.`);
        }
    }
}
