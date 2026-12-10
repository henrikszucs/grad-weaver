// The buffers of a WebGL device (index.js allocate(), free()): textures (textures.js), each with
// the bytes it takes, which gw.memory() counts, and the bytes allocated since the last submit,
// which an out-of-memory error there says could not be. As webgpu/device/allocations.js keeps a
// WebGPU device's.

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError } from "../../../errors.js";
import { allocateTexture } from "./textures.js";

export class Allocations {
    #gl;
    // What shaders are written for (WebGlDevice.target), and the resource, for the counts.
    #target;
    #resource;
    // (texture) -> detaches a texture that a draw left attached (draws.js release()).
    #detach;
    // buffer -> the bytes it takes
    #buffers = new Map();
    #sinceSubmit = 0;

    constructor(gl, target, resource, detach) {
        this.#gl = gl;
        this.#target = target;
        this.#resource = resource;
        this.#detach = detach;
    }

    // A texture of `byteLength` bytes of values, or of a kernel's scratch memory in `layout`
    // (allocateTexture() in textures.js); throws OutOfMemoryError where it would be larger than
    // the textures can be.
    allocate(byteLength, layout = {}) {
        const made = allocateTexture(this.#gl, this.#target, byteLength, layout);
        if (made === null) {
            throw new OutOfMemoryError(this.#resource, byteLength);
        }
        try {
            // A texture's size is known once it is made.
            requireRoom(this.#resource, made.bytes);
        } catch (error) {
            this.#gl.deleteTexture(made.buffer.texture);
            throw error;
        }
        this.#buffers.set(made.buffer, made.bytes);
        this.#sinceSubmit += made.bytes;
        trackBytes(this.#resource, made.bytes);
        return made.buffer;
    }

    // The bytes a buffer takes, as allocate() made it; 0 for one that is not, or no longer, here.
    bytesOf(buffer) {
        return this.#buffers.get(buffer) ?? 0;
    }

    free(buffer) {
        const bytes = this.#buffers.get(buffer);
        if (bytes !== undefined) {
            this.#buffers.delete(buffer);
            untrackBytes(this.#resource, bytes);
            this.#detach(buffer.texture);
            this.#gl.deleteTexture(buffer.texture);
        }
    }

    freeAll() {
        [...this.#buffers.keys()].forEach((buffer) => this.free(buffer));
    }

    // The bytes allocated since this was last asked: at each submit.
    takeAllocated() {
        const bytes = this.#sinceSubmit;
        this.#sinceSubmit = 0;
        return bytes;
    }
}
