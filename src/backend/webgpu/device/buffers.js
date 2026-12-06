// What a device's buffers need: the usage flags they are created with, their sizes, and the
// conversion of values written into them or read back from them (in the type the device stores
// a dtype in, see dtypes/).

import { getDType } from "../../../core/dtype/index.js";
import { layoutOf } from "../dtypes/index.js";

// Flags from the WebGPU specification. Taken from there rather than from the GPUBufferUsage
// and GPUMapMode globals, which Node's "webgpu" package does not install.
export const USAGE_MAP_READ = 0x0001;
export const USAGE_COPY_SRC = 0x0004;
export const USAGE_COPY_DST = 0x0008;
export const USAGE_STORAGE = 0x0080;
export const MAP_MODE_READ = 0x0001;

// Buffer sizes are multiples of 4 bytes, and never 0: a binding cannot be empty.
export const paddedSize = (byteLength) => Math.max(4, Math.ceil(byteLength / 4) * 4);

// The bytes that a write puts into a buffer: host values of a dtype (its typed array) in the
// type the device stores the dtype in.
export function bytesToWrite(values, dtype, target) {
    const { array } = layoutOf(dtype, target);
    let data = values.constructor === array ? values : new array(values);
    data = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    if (data.byteLength % 4 !== 0) {
        // Writes are whole 4-byte words: an odd number of 16-bit values gets a zero after it.
        const padded = new Uint8Array(paddedSize(data.byteLength));
        padded.set(data);
        data = padded;
    }
    return data;
}

// Resolves a queued read ({ staging, dtype, count, resolve }) once its staging buffer is mapped,
// and unmaps the staging buffer, which reads.js keeps for another read or destroys.
export function finishRead(read, target) {
    const layout = layoutOf(read.dtype, target);
    const stored = new layout.array(read.staging.getMappedRange().slice(0, read.count * layout.bytes));
    read.staging.unmap();
    // Into the dtype's own typed array: a bool comes back as a u32 of 0 or 1, an int8 as
    // an i32, an fp8 as an f16. The values fit exactly.
    const { array } = getDType(read.dtype);
    read.resolve(stored.constructor === array ? stored : new array(stored));
}
