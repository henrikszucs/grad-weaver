// The codec of packed floats laid out as in IEEE 754, of any width up to 32 bits: calculated,
// not looked up. Formats with a NaN but no infinity (FP8 E4M3) are tables instead (table.js).

import { roundHalfEven } from "./integer.js";

/**
 * Floats with 1 sign bit, `exponentBits` and `mantissaBits`, laid out as in IEEE 754, with
 * subnormal numbers.
 * - ieee true:  the highest exponent is reserved for infinity and NaN.
 * - ieee false: every pattern is a number (as in FP4 E2M1), so the range is twice as large.
 * Ties round to the even mantissa. A format without mantissa bits has no even neighbour: a tie
 * between two of its powers of two rounds away from zero, and the tie between zero and its
 * smallest number rounds to zero.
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
