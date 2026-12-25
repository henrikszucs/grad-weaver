// Writes a safetensors file (https://github.com/huggingface/safetensors), such as the weights of
// an exported PyTorch module: the length of a JSON header as a 64-bit little-endian integer, the
// header (each tensor's dtype, shape and byte range, and string metadata), padded with spaces
// to a multiple of 8 bytes, then the tensors' bytes, little-endian, in the header's order.

import { sizeOf } from "../../core/graph/shape.js";
import { requireLittleEndian } from "../file/format.js";
import { bytesOf, fileDType, widthOf } from "./dtypes.js";

// Bytes are written in chunks of at most this many.
const CHUNK = 16 * 1024 * 1024;

/**
 * The chunks of a safetensors file, an async generator.
 * - tensors:  [{ key, dtype, shape, values }]: values() resolves to the values in the typed
 *             array that the GradWeaver dtype calculates in; it is asked for when the tensor is
 *             written, so that a large model is never in memory twice
 * - metadata: strings by name
 */
export async function* writeSafetensors(tensors, metadata) {
    requireLittleEndian();
    // Without a prototype, so that a tensor named "__proto__" is a key like any other.
    const header = Object.assign(Object.create(null), { "__metadata__": metadata });
    let offset = 0;
    for (const { key, dtype, shape } of tensors) {
        if (key === "__metadata__") {
            throw new TypeError("A safetensors file keeps its metadata under \"__metadata__\", so no tensor of it can have that name.");
        }
        const code = fileDType(dtype);
        const length = widthOf(code) * sizeOf(shape);
        header[key] = { "dtype": code, "shape": [...shape], "data_offsets": [offset, offset + length] };
        offset += length;
    }
    const json = new TextEncoder().encode(JSON.stringify(header));
    const padded = Math.ceil(json.length / 8) * 8;
    const start = new Uint8Array(8 + padded).fill(0x20, 8);
    new DataView(start.buffer).setBigUint64(0, BigInt(padded), true);
    start.set(json, 8);
    yield start;
    for (const tensor of tensors) {
        const bytes = bytesOf(await tensor.values(), tensor.dtype);
        const [begin, end] = header[tensor.key].data_offsets;
        if (bytes.length !== end - begin) {
            throw new Error(`Tensor "${tensor.key}" came to ${bytes.length} bytes instead of ${end - begin}.`);
        }
        // Copies: the caller may keep them, and the model's own values go on changing.
        for (let first = 0; first < bytes.length; first += CHUNK) {
            yield bytes.slice(first, first + CHUNK);
        }
    }
}
