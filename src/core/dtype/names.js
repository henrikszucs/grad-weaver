// Names that state a dtype's whole layout ("int5", "float6_e3m2"). Packed integers and floats
// need no registration: the dtype is created the first time such a name is used (getDType() in
// registry.js). The public classes in src/dtypes/ (Integer, Float, Codebook) produce these names.

/**
 * The definition of a dtype whose name states its layout, or undefined:
 * - "int5", "uint13":        an integer with that many bits (1 to 32);
 * - "float6_e3m2":           a float with 6 bits: 1 sign, 3 exponent, 2 mantissa; every
 *                            pattern is a number (no infinity, no NaN);
 * - "float16_e5m10_ieee":    the same layout with the highest exponent reserved for infinity
 *                            and NaN, as in IEEE 754;
 * - "float8_e4m3_nan":       a single NaN pattern and no infinity (at most 16 bits).
 * Numbers are written without leading zeros, so that a layout has one name of this kind.
 * "float16_e5m10_ieee" and "float32_e8m23_ieee" never get here where the native dtypes of those
 * layouts exist: getDType() gives those (registry.js).
 */
export function definitionFromName(name) {
    if (typeof name !== "string") {
        return undefined;
    }
    const integer = /^(u?)int([1-9]\d?)$/.exec(name);
    if (integer) {
        return { name, "kind": "int", "bits": Number(integer[2]), "signed": integer[1] === "" };
    }
    const float = /^float([1-9]\d*)_e([1-9]\d*)m(0|[1-9]\d*)(_ieee|_nan)?$/.exec(name);
    if (float) {
        const [bits, exponentBits, mantissaBits] = float.slice(1, 4).map(Number);
        if (bits !== 1 + exponentBits + mantissaBits) {
            throw new TypeError(`Dtype "${name}": 1 sign bit, ${exponentBits} exponent bits and ${mantissaBits} mantissa bits make ${1 + exponentBits + mantissaBits} bits, not ${bits}.`);
        }
        return { name, "format": { exponentBits, mantissaBits, "infinity": float[4] === "_ieee", "nan": float[4] !== undefined } };
    }
    return undefined;
}
