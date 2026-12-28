// The buffers of a WebGL device (index.js allocate(), free()): textures (textures.js), each with
// the bytes it takes, which gw.memory() counts, and the bytes allocated since the last submit,
// which an out-of-memory error there says could not be. As webgpu/device/allocations.js keeps a
// WebGPU device's. Textures freed are kept for the next allocations of their kind and size, a
// few of each and KEPT_BYTES in all, the sizes freed longest ago let go first: a texture made
// costs the context an allocation and the clear that WebGL gives every new texture, at each
// allocation of the eager ops and Computations, whose results are made for each run (an add of
// 10^6 values took 235 µs a call in Edge, a texture made for each). Those kept are not counted in
// gw.memory(), which counts what models and tensors hold.

import { requireRoom } from "../../../core/memory-limit.js";
import { trackBytes, untrackBytes } from "../../../core/memory.js";
import { OutOfMemoryError } from "../../../errors.js";
import { allocateTexture, planTexture } from "./textures.js";

// Freed textures of one kind and size kept, at most, and the bytes of all kept.
const KEPT_TEXTURES = 4;
const KEPT_BYTES = 2 ** 26;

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
    // "texels width x height" -> textures freed and kept, in the order their sizes were last freed;
    // the bytes of all.
    #kept = new Map();
    #keptBytes = 0;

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
        const texture = this.#take(planned);
        const { texels, width, height, count } = planned;
        const buffer = texture === undefined ? allocateTexture(this.#gl, planned) : { texture, texels, width, height, count };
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
            this.#keep(buffer, bytes);
        }
    }

    // Throws if one of `buffers` was freed: its texture is deleted (a tensor disposed while a read
    // of it, or a step it is fed to, had not started yet), as WebGPU's devices refuse it.
    requireLive(buffers) {
        if (buffers.some((buffer) => this.#freed.has(buffer))) {
            throw new Error(`A buffer of resource "${this.#resource}" was used after it was freed: a tensor is disposed only after the work that reads it has ended.`);
        }
    }

    // Frees every buffer, and deletes the textures kept.
    freeAll() {
        [...this.#buffers.keys()].forEach((buffer) => this.free(buffer));
        [...this.#kept.values()].flat().forEach(({ texture }) => this.#gl.deleteTexture(texture));
        this.#kept.clear();
        this.#keptBytes = 0;
    }

    // The bytes allocated since this was last asked: at each submit.
    takeAllocated() {
        const bytes = this.#sinceSubmit;
        this.#sinceSubmit = 0;
        return bytes;
    }

    // A kept texture of a planned kind and size, or undefined.
    #take({ texels, width, height }) {
        const key = `${texels} ${width} x ${height}`;
        const kept = this.#kept.get(key);
        if (kept === undefined) {
            return undefined;
        }
        const { texture, bytes } = kept.pop();
        this.#keptBytes -= bytes;
        if (kept.length === 0) {
            this.#kept.delete(key);
        }
        return texture;
    }

    // Keeps the texture of a freed buffer for another allocation, or deletes it; then deletes the
    // textures of the sizes freed longest ago while more than KEPT_BYTES are kept.
    #keep({ texture, texels, width, height }, bytes) {
        const key = `${texels} ${width} x ${height}`;
        const kept = this.#kept.get(key) ?? [];
        if (kept.length >= KEPT_TEXTURES || bytes > KEPT_BYTES) {
            this.#gl.deleteTexture(texture);
            return;
        }
        kept.push({ texture, bytes });
        // Last in the Map's order: the size freed last.
        this.#kept.delete(key);
        this.#kept.set(key, kept);
        this.#keptBytes += bytes;
        while (this.#keptBytes > KEPT_BYTES) {
            const [oldest, textures] = this.#kept.entries().next().value;
            const dropped = textures.shift();
            this.#gl.deleteTexture(dropped.texture);
            this.#keptBytes -= dropped.bytes;
            if (textures.length === 0) {
                this.#kept.delete(oldest);
            }
        }
    }
}
