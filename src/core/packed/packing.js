// From a codec to what a packed dtype does: rounding numbers to its values (quantize), and
// packing them into bytes (encode), which is how tensors store them, and back (decode).
// Kernels calculate with ordinary numbers; the interpreter quantizes their results, so a
// tensor of a narrow dtype only ever holds values that the format can represent.

/**
 * Builds the quantize/encode/decode functions for a format.
 * - bits:  bits per element, 1 to 32
 * - codec: { codeOf, valueOf }
 * - array: typed array constructor that kernels calculate in for this format
 * - loops: the format's own { quantize, encode, decode }, which give what the codec's loops give,
 *          faster (bfloat16.js); null for the codec's
 *
 * Packed layout: element i occupies bits [i * bits, (i + 1) * bits) of the byte stream, where
 * bit 0 is the lowest bit of the first byte. Multi-byte elements are therefore little-endian.
 */
export function createPacked(bits, codec, array, loops = null) {
    const { codeOf, valueOf } = codec;
    const byteLength = (count) => Math.ceil((count * bits) / 8);

    return Object.freeze({
        bits,

        // Bytes needed to store `count` elements.
        byteLength,

        // Rounds every number to the nearest value of the format. Returns a new array.
        quantize: loops?.quantize ?? function quantize(values) {
            const result = new array(values.length);
            for (let i = 0; i < values.length; i++) {
                result[i] = valueOf(codeOf(values[i]));
            }
            return result;
        },

        // Numbers -> packed bytes.
        encode: loops?.encode ?? function encode(values) {
            const bytes = new Uint8Array(byteLength(values.length));
            for (let i = 0; i < values.length; i++) {
                // Written a piece at a time, each piece filling up one byte. Arithmetic is used
                // instead of shifts, because codes can have 32 bits.
                // The bit position can pass 2^31, so it is not shifted either.
                let code = codeOf(values[i]);
                let index = Math.floor((i * bits) / 8);
                let used = (i * bits) % 8;
                let remaining = bits;
                while (remaining > 0) {
                    const take = Math.min(8 - used, remaining);
                    bytes[index] |= (code % 2 ** take) << used;
                    code = Math.floor(code / 2 ** take);
                    remaining -= take;
                    index++;
                    used = 0;
                }
            }
            return bytes;
        },

        // Packed bytes -> numbers.
        decode(bytes, count) {
            if (bytes.length !== byteLength(count)) {
                throw new RangeError(`${count} elements of ${bits} bits need ${byteLength(count)} bytes, but got ${bytes.length}.`);
            }
            if (loops !== null) {
                return loops.decode(bytes, count);
            }
            const result = new array(count);
            for (let i = 0; i < count; i++) {
                let code = 0;
                let index = Math.floor((i * bits) / 8);
                let used = (i * bits) % 8;
                let read = 0;
                while (read < bits) {
                    const take = Math.min(8 - used, bits - read);
                    code += ((bytes[index] >> used) & (2 ** take - 1)) * 2 ** read;
                    read += take;
                    index++;
                    used = 0;
                }
                result[i] = valueOf(code);
            }
            return result;
        }
    });
}
