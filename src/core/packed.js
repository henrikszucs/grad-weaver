// Narrow ("packed") data types: formats with 1 to 32 bits per element that JavaScript has no
// typed array for, such as 4-bit and 8-bit floats, integers of any width, and codebooks.
//
// Every such format is described by a codec, a pair of functions:
// - codeOf(number):  the bit pattern (code) of the nearest value the format can hold;
//                    out-of-range numbers saturate. A number halfway between two values goes
//                    to the even integer, the even mantissa (floats; away from zero if the
//                    format has no mantissa bits), or the even code (tables);
// - valueOf(code):   the value of a bit pattern.
// From a codec, createPacked() derives
// - quantize: round numbers to values the format can hold,
// - encode:   numbers -> codes, packed tightly into bytes (this is how tensors are stored),
// - decode:   packed bytes -> numbers.
// Kernels calculate with ordinary numbers; the interpreter quantizes their results, so a
// tensor of a narrow dtype only ever holds values that the format can represent.
//
// There are three codecs: integers and floats are calculated (any width up to 32 bits);
// everything else is looked up in a table of all values (up to 16 bits).

// Rounds to the nearest integer; halfway cases go to the even one, as in IEEE 754.
export function roundHalfEven(value) {
    const floor = Math.floor(value);
    const fraction = value - floor;
    if (fraction !== 0.5) {
        return fraction < 0.5 ? floor : floor + 1;
    }
    return floor % 2 === 0 ? floor : floor + 1;
}

// --- Integers ---------------------------------------------------------------------------------

// Integers with `bits` bits, in two's complement if signed.
export function integerCodec(bits, signed) {
    const count = 2 ** bits;
    const min = signed ? -count / 2 : 0;
    const max = signed ? count / 2 - 1 : count - 1;
    return {
        codeOf(value) {
            if (Number.isNaN(value)) {
                return 0;
            }
            const rounded = value <= min ? min : (value >= max ? max : roundHalfEven(value));
            // "+ 0" turns a negative zero into zero.
            return rounded < 0 ? rounded + count : rounded + 0;
        },
        valueOf(code) {
            return signed && code >= count / 2 ? code - count : code;
        }
    };
}

// --- Floats -----------------------------------------------------------------------------------

/**
 * Floats with 1 sign bit, `exponentBits` and `mantissaBits`, laid out as in IEEE 754, with
 * subnormal numbers.
 * - ieee true:  the highest exponent is reserved for infinity and NaN.
 * - ieee false: every pattern is a number (as in FP4 E2M1), so the range is twice as large.
 * Ties round to the even mantissa. A format without mantissa bits has no even neighbour; its
 * ties round away from zero, as IEEE 754 prescribes for one digit of precision.
 */
export function floatCodec({ exponentBits, mantissaBits, ieee }) {
    const topExponent = 2 ** exponentBits - 1;
    const largestExponent = ieee ? topExponent - 1 : topExponent;
    const bias = 2 ** (exponentBits - 1) - 1;
    const smallestPower = 1 - bias;
    const mantissas = 2 ** mantissaBits;
    const signBit = 2 ** (exponentBits + mantissaBits);
    const max = 2 ** (largestExponent - bias) * (2 - 1 / mantissas);

    return {
        codeOf(value) {
            if (Number.isNaN(value)) {
                // The quiet NaN of IEEE 754: the highest mantissa bit set (0x7e00 as float16,
                // 0x7fc0 as bfloat16). Formats without NaN store it as zero.
                return ieee ? topExponent * mantissas + mantissas / 2 : 0;
            }
            const sign = value < 0 || Object.is(value, -0) ? signBit : 0;
            let magnitude = Math.abs(value);
            if (magnitude === Infinity && ieee) {
                return sign + topExponent * mantissas;
            }
            // Finite numbers beyond the range saturate at the largest value.
            magnitude = Math.min(magnitude, max);
            if (magnitude === 0) {
                return sign;
            }

            // The power of two at or below the number; Math.log2 can be off by one at the edges.
            let power = Math.floor(Math.log2(magnitude));
            if (2 ** power > magnitude) {
                power--;
            } else if (2 ** (power + 1) <= magnitude) {
                power++;
            }
            power = Math.max(power, smallestPower);

            // In units of the spacing at this power, the number lies in [0, 2 * mantissas].
            let units = roundHalfEven(magnitude / 2 ** (power - mantissaBits));
            if (units < mantissas) {
                // Subnormal: below the smallest power, the exponent field is 0.
                return sign + units;
            }
            if (units === 2 * mantissas) {
                // Rounding carried into the next power of two.
                power++;
                units = mantissas;
            }
            return sign + (power + bias) * mantissas + (units - mantissas);
        },

        valueOf(code) {
            const mantissa = code % mantissas;
            const upper = Math.floor(code / mantissas);
            const exponent = upper % (topExponent + 1);
            const sign = upper > topExponent ? -1 : 1;
            if (ieee && exponent === topExponent) {
                return mantissa === 0 ? sign * Infinity : NaN;
            }
            if (exponent === 0) {
                return sign * 2 ** (smallestPower - mantissaBits) * mantissa;
            }
            return sign * 2 ** (exponent - bias - mantissaBits) * (mantissas + mantissa);
        }
    };
}

// --- Tables -----------------------------------------------------------------------------------

/**
 * The value of every code of a small float format, for formats that floatCodec() does not
 * cover: those with a NaN but no infinity (FP8 E4M3: one NaN pattern, the rest of the highest
 * exponent are numbers). Also used by the tests to check floatCodec() against.
 */
export function minifloatTable({ exponentBits, mantissaBits, infinity = false, nan = false }) {
    const topExponent = 2 ** exponentBits - 1;
    const mantissas = 2 ** mantissaBits;
    const bias = 2 ** (exponentBits - 1) - 1;
    const table = new Float64Array(2 ** (1 + exponentBits + mantissaBits));
    for (let code = 0; code < table.length; code++) {
        const sign = code >> (exponentBits + mantissaBits) ? -1 : 1;
        const exponent = (code >> mantissaBits) & topExponent;
        const mantissa = code & (mantissas - 1);
        if (exponent === topExponent && infinity) {
            table[code] = mantissa === 0 ? sign * Infinity : NaN;
        } else if (exponent === topExponent && nan && mantissa === mantissas - 1) {
            table[code] = NaN;
        } else if (exponent === 0) {
            table[code] = sign * 2 ** (1 - bias) * (mantissa / mantissas);
        } else {
            table[code] = sign * 2 ** (exponent - bias) * (1 + mantissa / mantissas);
        }
    }
    return table;
}

// A codec for any format given as a table: the value of each code (NaN marks a NaN code).
// The table may be shorter than 2^bits (a codebook that does not use every pattern).
export function tableCodec(table) {
    // Codes sorted by value, without NaN, and with a single zero.
    let nanCode;
    let zeroCode;
    let negativeZeroCode;
    const sorted = [];
    table.forEach((value, code) => {
        if (Number.isNaN(value)) {
            nanCode ??= code;
        } else if (Object.is(value, -0)) {
            negativeZeroCode ??= code;
        } else {
            if (value === 0) {
                zeroCode ??= code;
            }
            sorted.push(code);
        }
    });
    if (zeroCode === undefined && negativeZeroCode !== undefined) {
        sorted.push(negativeZeroCode);
    }
    sorted.sort((a, b) => table[a] - table[b]);
    const sortedValues = Float64Array.from(sorted, (code) => table[code]);
    const last = sorted.length - 1;

    return {
        codeOf(value) {
            if (Number.isNaN(value)) {
                // Formats without NaN store it as zero (or their first value).
                return nanCode ?? zeroCode ?? sorted[0];
            }
            if (value === 0 && Object.is(value, -0) && negativeZeroCode !== undefined) {
                return negativeZeroCode;
            }
            if (value <= sortedValues[0]) {
                return sorted[0];
            }
            if (value >= sortedValues[last]) {
                return sorted[last];
            }
            // Binary search for the first value that is not smaller.
            let low = 0;
            let high = last;
            while (low < high) {
                const middle = (low + high) >> 1;
                if (sortedValues[middle] < value) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            const above = sortedValues[low] - value;
            const below = value - sortedValues[low - 1];
            let code;
            if (above !== below) {
                code = above < below ? sorted[low] : sorted[low - 1];
            } else {
                // Exactly halfway: the code with an even last bit.
                code = sorted[low] % 2 === 0 ? sorted[low] : sorted[low - 1];
            }
            // A negative number that rounds to zero keeps its sign, as in IEEE 754.
            return code === zeroCode && value < 0 && negativeZeroCode !== undefined ? negativeZeroCode : code;
        },
        valueOf(code) {
            // Codes beyond a short table read as its last value.
            return table[Math.min(code, table.length - 1)];
        }
    };
}

// --- Packing ----------------------------------------------------------------------------------

/**
 * Builds the quantize/encode/decode functions for a format.
 * - bits:  bits per element, 1 to 32
 * - codec: { codeOf, valueOf }
 * - array: typed array constructor that kernels calculate in for this format
 *
 * Packed layout: element i occupies bits [i * bits, (i + 1) * bits) of the byte stream, where
 * bit 0 is the lowest bit of the first byte. Multi-byte elements are therefore little-endian.
 */
export function createPacked(bits, codec, array) {
    const { codeOf, valueOf } = codec;

    return Object.freeze({
        bits,

        // Bytes needed to store `count` elements.
        byteLength(count) {
            return Math.ceil((count * bits) / 8);
        },

        // Rounds every number to the nearest value of the format. Returns a new array.
        quantize(values) {
            const result = new array(values.length);
            for (let i = 0; i < values.length; i++) {
                result[i] = valueOf(codeOf(values[i]));
            }
            return result;
        },

        // Numbers -> packed bytes.
        encode(values) {
            const bytes = new Uint8Array(this.byteLength(values.length));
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
            if (bytes.length !== this.byteLength(count)) {
                throw new RangeError(`${count} elements of ${bits} bits need ${this.byteLength(count)} bytes, but got ${bytes.length}.`);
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
