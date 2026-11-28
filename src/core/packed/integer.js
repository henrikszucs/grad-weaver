// The codec of packed integers, of any width from 1 to 32 bits, and rounding to the nearest
// integer with ties to even, which the float codec and the quantize op use too.

// Rounds to the nearest integer; halfway cases go to the even one, as in IEEE 754.
export function roundHalfEven(value) {
    const floor = Math.floor(value);
    const fraction = value - floor;
    if (fraction !== 0.5) {
        return fraction < 0.5 ? floor : floor + 1;
    }
    return floor % 2 === 0 ? floor : floor + 1;
}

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
