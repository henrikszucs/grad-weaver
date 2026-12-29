// bfloat16's loops: rounding numbers to its values (quantize), packing them into bytes (encode) and
// back (decode), through the bits of float32, whose top half bfloat16 is. They give bit for bit
// what the codec of floats (float.js) gives for the format, which takes 77 to 100 ns a value where
// these take 1 to 12 (docs/plans/done/2026-12-29-faster-bfloat16-starts.md):
// - NaN is the quiet NaN, 0x7fc0, whatever its sign; the infinities stay; a finite number beyond
//   the largest value (0x7f7f) saturates there;
// - a number rounds half to even from its full value. A float32 is rounded at bit 16 of its bits.
//   A float64 that float32 does not hold is rounded to odd at float32's 24 bits first (toward zero,
//   its last bit set), which the rounding to 8 bits after it leaves exact, since 24 >= 8 + 2; the
//   two formats share their exponents, subnormals included, so that holds over the whole range;
// - a code decodes to the float32 of its bits shifted up, a NaN code to the quiet NaN.
// Bytes are little-endian, as every packed format's (packing.js).

// The largest value, 0x7f7f.
const LARGEST = 2 ** 127 * (2 - 2 ** -7);
const QUIET_NAN = 0x7fc0;

// The code of a float32's bits.
function codeOfBits(bits) {
    const magnitude = bits & 0x7fffffff;
    if (magnitude < 0x7f7f0000) {
        return (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16;
    }
    if (magnitude > 0x7f800000) {
        return QUIET_NAN;
    }
    // An infinity as it is; what rounds above the largest value saturates.
    return magnitude === 0x7f800000 ? bits >>> 16 : ((bits >>> 16) & 0x8000) | 0x7f7f;
}

const word = new Float32Array(1);
const wordBits = new Uint32Array(word.buffer);

// The code of any number.
function codeOf(value) {
    const magnitude = value < 0 ? -value : value;
    if (!(magnitude < LARGEST)) {
        if (value !== value) {
            return QUIET_NAN;
        }
        return magnitude === Infinity ? (value < 0 ? 0xff80 : 0x7f80) : (value < 0 ? 0xff7f : 0x7f7f);
    }
    word[0] = value;
    let bits = wordBits[0];
    const rounded = word[0];
    if (rounded !== value) {
        // Rounded to odd: toward zero, its last bit set.
        if ((rounded < 0 ? -rounded : rounded) > magnitude) {
            bits -= 1;
        }
        bits |= 1;
    }
    return (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16;
}

// The codes of numbers (a typed array or an array), as a Uint16Array.
function codesOf(values) {
    const codes = new Uint16Array(values.length);
    if (values instanceof Float32Array) {
        const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
        for (let i = 0; i < codes.length; i++) {
            codes[i] = codeOfBits(words[i]);
        }
    } else {
        for (let i = 0; i < codes.length; i++) {
            codes[i] = codeOf(values[i]);
        }
    }
    return codes;
}

// The values of codes, as float32s.
function valuesOf(codes) {
    const words = new Uint32Array(codes.length);
    for (let i = 0; i < codes.length; i++) {
        const code = codes[i];
        words[i] = (code & 0x7fff) > 0x7f80 ? 0x7fc00000 : code << 16;
    }
    return new Float32Array(words.buffer);
}

/** The loops of createPacked() (packing.js) for bfloat16: quantize, encode and decode. */
export const BFLOAT16_LOOPS = Object.freeze({
    // In one pass: a code made here is never a NaN but the quiet one.
    quantize(values) {
        const words = new Uint32Array(values.length);
        if (values instanceof Float32Array) {
            const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
            for (let i = 0; i < words.length; i++) {
                words[i] = codeOfBits(bits[i]) << 16;
            }
        } else {
            for (let i = 0; i < words.length; i++) {
                words[i] = codeOf(values[i]) << 16;
            }
        }
        return new Float32Array(words.buffer);
    },

    encode(values) {
        return new Uint8Array(codesOf(values).buffer);
    },

    // `bytes` holds `count` codes (checked by createPacked()); at an odd offset, they are copied,
    // by Uint8Array's own slice(): a Node Buffer's gives a view of the same bytes.
    decode(bytes, count) {
        const aligned = bytes.byteOffset % 2 === 0 ? bytes : Uint8Array.prototype.slice.call(bytes);
        return valuesOf(new Uint16Array(aligned.buffer, aligned.byteOffset, count));
    }
});
