// The messages between two instances (connection.js, which trains; peer.js, which offers its
// resources): a small JSON header and the raw bytes of tensors, as the saved-model format stores
// them (model/file/): a native dtype's typed array, little-endian, or a packed dtype's codes, so
// that tensors are not converted on the way. Layout: the header's length (a uint32,
// little-endian), the header (UTF-8 JSON), then each tensor's bytes in turn; the header lists the
// tensors, { dtype, shape, length } each. A message from the other side is checked as a file is:
// it may not be what it claims.

import { Tensor } from "../../core/tensor/index.js";

// The version of the protocol: raised whenever a message changes. Both sides must speak the same.
// 2 (2026-12-10): results of a step that stay on the other instance, for a later one.
// 3 (2026-12-14): every answer says how long its request waited and was handled ("waited",
// "seconds"); a channel may send a message in parts (parts.js).
export const PROTOCOL = 3;

/**
 * The bytes of a message: `header` (an object with a `type`, or a function that gives it once the
 * tensors' bytes are read, which on a GPU waits for its work) and `tensors`.
 */
export async function encodeMessage(header, tensors = []) {
    const bytes = await Promise.all(tensors.map((tensor) => tensor.bytes()));
    const listed = tensors.map((tensor, index) => ({ "dtype": tensor.dtype, "shape": tensor.shape, "length": bytes[index].length }));
    const text = new TextEncoder().encode(JSON.stringify({ ...(typeof header === "function" ? header() : header), "tensors": listed }));
    const message = new Uint8Array(4 + text.length + bytes.reduce((sum, part) => sum + part.length, 0));
    new DataView(message.buffer).setUint32(0, text.length, true);
    message.set(text, 4);
    let offset = 4 + text.length;
    for (const part of bytes) {
        message.set(part, offset);
        offset += part.length;
    }
    return message;
}

/**
 * The header and tensors of a message's bytes (new tensors, for the caller to free). Throws
 * where the bytes are not a message.
 */
export function decodeMessage(message) {
    if (message.length < 4) {
        throw new TypeError("A message from the other instance is too short.");
    }
    const length = new DataView(message.buffer, message.byteOffset, message.byteLength).getUint32(0, true);
    if (4 + length > message.length) {
        throw new TypeError("A message from the other instance is shorter than its header says.");
    }
    const header = JSON.parse(new TextDecoder().decode(message.subarray(4, 4 + length)));
    if (header === null || typeof header !== "object" || typeof header.type !== "string" || !Array.isArray(header.tensors ?? [])) {
        throw new TypeError("A message from the other instance has no type.");
    }
    let offset = 4 + length;
    const tensors = [];
    try {
        for (const { dtype, shape, "length": bytes } of header.tensors ?? []) {
            if (!Number.isInteger(bytes) || bytes < 0 || offset + bytes > message.length) {
                throw new TypeError("A message from the other instance lists more bytes than it has.");
            }
            tensors.push(Tensor.fromBytes(message.subarray(offset, offset + bytes), shape, dtype));
            offset += bytes;
        }
        if (offset !== message.length) {
            throw new TypeError("A message from the other instance has bytes that its header does not list.");
        }
    } catch (error) {
        tensors.forEach((tensor) => tensor.dispose());
        throw error;
    }
    return { header, tensors };
}
