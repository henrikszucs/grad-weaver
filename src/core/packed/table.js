// The codec of formats given as a table of the value of every code, up to 16 bits: codebooks,
// and the small floats that the float codec does not cover (minifloatTable()).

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
