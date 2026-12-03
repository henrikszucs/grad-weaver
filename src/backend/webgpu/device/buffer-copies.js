// Copies between a tensor's buffer and the application's GPUBuffer on "webgpu" (Tensor.fromBuffer(),
// toBuffer()): copyBufferToBuffer at offsets (the device's copy()), of the values a buffer holds as
// they are, 4 bytes each; and the checks of the application's buffer.

import { USAGE_COPY_DST, USAGE_COPY_SRC } from "./buffers.js";

export class BufferCopies {
    // (source, target, byteLength, sourceOffset, targetOffset): the device's copy().
    #copy;

    constructor(copy) {
        this.#copy = copy;
    }

    // Throws unless `buffer` is a GPUBuffer that holds `byteLength` bytes from `offset` on, a
    // multiple of 4, with the usage a copy needs: COPY_SRC to read it, COPY_DST to `write` it.
    require(buffer, byteLength, offset, write) {
        if (buffer === null || typeof buffer !== "object" || typeof buffer.mapAsync !== "function" || typeof buffer.usage !== "number") {
            throw new TypeError("A tensor on \"webgpu\" is copied from and to a GPUBuffer of its resource's device.");
        }
        if ((buffer.usage & (write ? USAGE_COPY_DST : USAGE_COPY_SRC)) === 0) {
            throw new TypeError(`The GPUBuffer needs the usage ${write ? "COPY_DST" : "COPY_SRC"} for the copy.`);
        }
        if (!Number.isInteger(offset) || offset < 0 || offset % 4 !== 0 || offset + byteLength > buffer.size) {
            throw new RangeError(`${byteLength} bytes from offset ${offset} (a multiple of 4) do not fit a GPUBuffer of ${buffer.size} bytes.`);
        }
    }

    // Copies `count` values of `buffer`, from byte `offset` on, into a tensor's buffer `target`.
    from(buffer, target, count, offset) {
        this.#copy(buffer, target, count * 4, offset, 0);
    }

    // Copies `count` values of a tensor's buffer `source` into `buffer`, from byte `offset` on.
    to(source, buffer, count, offset) {
        this.#copy(source, buffer, count * 4, 0, offset);
    }
}
