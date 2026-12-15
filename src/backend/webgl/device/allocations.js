// The buffers of a WebGL device (index.js allocate(), free()): textures (textures.js), each with
// the bytes it takes, which gw.memory() counts, and the bytes allocated since the last submit,
// which an out-of-memory error there says could not be. As webgpu/device/allocations.js keeps a
// WebGPU device's.

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError } from "../../../errors.js";
import { allocateTexture, planTexture } from "./textures.js";

export class Allocations {
    #gl;
    // What shaders are written for (WebGlDevice.target), and the resource, for the counts.
    #target;
    #resource;
    // (texture) -> detaches a texture that a draw left attached (draws.js release()).
    #detach;
    // buffer -> the bytes it takes
    #buffers = new Map();
    // The buffers freed, which no work may use again.
    #freed = new WeakSet();
    #sinceSubmit = 0;

    constructor(gl, target, resource, detach) {
        this.#gl = gl;
        this.#target = target;
        this.#resource = resource;
        this.#detach = detach;
    }

    // A texture of `byteLength` bytes of values, or of a kernel's scratch memory in `layout`
    // (planTexture() in textures.js); throws OutOfMemoryError where it would be larger than the
    // textures can be (saying so), or than the resource's memory limit leaves room for.
    allocate(byteLength, layout = {}) {
        const planned = planTexture(this.#target, byteLength, layout);
        if (planned.refused) {
            throw new OutOfMemoryError(this.#resource, byteLength, { "reason": planned.refused });
        }
        requireRoom(this.#resource, planned.bytes);
        const buffer = allocateTexture(this.#gl, planned);
        this.#buffers.set(buffer, planned.bytes);
        this.#sinceSubmit += planned.bytes;
        trackBytes(this.#resource, planned.bytes);
        return buffer;
    }

    // The bytes a buffer takes, as allocate() made it; 0 for one that is not, or no longer, here.
    bytesOf(buffer) {
        return this.#buffers.get(buffer) ?? 0;
    }

    free(buffer) {
        const bytes = this.#buffers.get(buffer);
        if (bytes !== undefined) {
            this.#buffers.delete(buffer);
            this.#freed.add(buffer);
            untrackBytes(this.#resource, bytes);
            this.#detach(buffer.texture);
            this.#gl.deleteTexture(buffer.texture);
        }
    }

    // Throws if one of `buffers` was freed: its texture is deleted (a tensor disposed while a read
    // of it, or a step it is fed to, had not started yet), as WebGPU's devices refuse it.
    requireLive(buffers) {
        if (buffers.some((buffer) => this.#freed.has(buffer))) {
            throw new Error(`A buffer of resource "${this.#resource}" was used after it was freed: a tensor is disposed only after the work that reads it has ended.`);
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
