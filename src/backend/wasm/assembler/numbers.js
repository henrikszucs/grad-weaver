// The number literals of the text format that the assembler takes: integers in decimal or "0x"
// hexadecimal, with an optional sign, and floats in decimal with an optional exponent, or "inf"
// and "nan" (the canonical NaN), with an optional sign. Each reader returns undefined for text
// that is not such a literal, or out of its range, and the caller reports it.

const INTEGER = /^([+-]?)(0x[0-9a-fA-F]+|[0-9]+)$/;
const FLOAT = /^([+-]?)(inf|nan|([0-9]+)(?:\.([0-9]*))?(?:[eE]([+-]?[0-9]+))?)$/;

// An integer as a BigInt, or undefined.
function integer(text) {
    const match = INTEGER.exec(text);
    if (match === null) {
        return undefined;
    }
    const magnitude = BigInt(match[2]);
    return match[1] === "-" ? -magnitude : magnitude;
}

// An unsigned integer below 2^32 (an index, an offset, an alignment, a lane), as a number.
export function readUnsigned(text) {
    const value = text.startsWith("+") || text.startsWith("-") ? undefined : integer(text);
    return value === undefined || value >= 2n ** 32n ? undefined : Number(value);
}

// An integer of `bits` bits, signed or not (as i32.const takes it: from -2^31 to 2^32 - 1), as
// a BigInt wrapped to the signed range.
export function readInteger(text, bits) {
    const value = integer(text);
    const limit = 2n ** BigInt(bits);
    if (value === undefined || value < -limit / 2n || value >= limit) {
        return undefined;
    }
    return BigInt.asIntN(bits, value);
}

// Compares the exact value of a decimal literal (FLOAT's match) with a finite double that is not
// negative: -1, 0 or 1.
function compareDecimal(match, double) {
    const [, , , digits, fraction = "", exponent = "0"] = match;
    let decimal = BigInt(digits + fraction);
    const power = Number(exponent) - fraction.length;
    let mantissa = double;
    let twos = 0;
    while (!Number.isInteger(mantissa)) {
        mantissa *= 2;
        twos -= 1;
    }
    let binary = BigInt(mantissa);
    if (power >= 0) {
        decimal *= 10n ** BigInt(power);
    } else {
        binary *= 10n ** BigInt(-power);
    }
    if (twos < 0) {
        decimal *= 2n ** BigInt(-twos);
    }
    return decimal === binary ? 0 : (decimal > binary ? 1 : -1);
}

// The value of float32 bits that are not negative, with infinity as 2^128, the next value a
// larger exponent would give (a decimal halfway between it and the largest float overflows).
function float32Value(bits) {
    const view = new DataView(new ArrayBuffer(4));
    view.setUint32(0, bits);
    return bits === 0x7f800000 ? 2 ** 128 : view.getFloat32(0);
}

// The bits of the float32 nearest to a decimal literal that is not negative, rounding half to
// even. Its nearest double is rounded to float32, which is right except where that double is
// exactly halfway between two float32s: then the decimal itself decides.
function float32Of(match, double) {
    if (double === Infinity) {
        return 0x7f800000;
    }
    const view = new DataView(new ArrayBuffer(4));
    view.setFloat32(0, double);
    const rounded = view.getUint32(0);
    const other = float32Value(rounded) < double ? rounded + 1 : rounded - 1;
    const halfway = other >= 0 && (float32Value(rounded) + float32Value(other)) / 2 === double;
    const order = halfway ? compareDecimal(match, double) : 0;
    if (order === 0) {
        return rounded;
    }
    return order > 0 === other > rounded ? other : rounded;
}

// The bits of a float literal of `bits` bits (32 or 64), as a BigInt; undefined for a decimal too
// large for the format, which the text format does not allow.
export function readFloatBits(text, bits) {
    const match = FLOAT.exec(text);
    if (match === null) {
        return undefined;
    }
    const sign = match[1] === "-" ? 1n << BigInt(bits - 1) : 0n;
    if (match[2] === "nan") {
        return sign | (bits === 32 ? 0x7fc00000n : 0x7ff8000000000000n);
    }
    const infinite = match[2] === "inf";
    const view = new DataView(new ArrayBuffer(8));
    if (bits === 32) {
        view.setUint32(0, infinite ? 0x7f800000 : float32Of(match, Number(match[2])));
    } else {
        view.setFloat64(0, infinite ? Infinity : Number(match[2]));
    }
    // A decimal too large for the format is not a literal of it.
    if (!infinite && !Number.isFinite(bits === 32 ? view.getFloat32(0) : view.getFloat64(0))) {
        return undefined;
    }
    return sign | (bits === 32 ? BigInt(view.getUint32(0)) : view.getBigUint64(0));
}
