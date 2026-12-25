// Public gw.dtypes: classes that describe a data type of any size.
//
// The standard formats are used by name ("float16", "float32", "float64", "int8", "bool", ...).
// Everything else is described with one of these classes, and the object is passed wherever a
// dtype is accepted:
//
//     const int5 = new gw.dtypes.Integer({ "bits": 5 });
//     const tiny = new gw.dtypes.Float({ "exponentBits": 3, "mantissaBits": 2 });
//     new gw.data.Tensor(values, shape, { "dtype": tiny });
//
// Each object has a `name` that states its whole layout ("int5", "float6_e3m2"). The name is
// what graphs and saved models store, and it can be used in place of the object.

import { codebookBits, defineDType, getDType, hasDType } from "../core/dtype/index.js";
import { requireOptions } from "../core/options.js";

// Base class of the dtype descriptions. Not constructed directly.
export class DType {
    constructor(dtype) {
        if (dtype === null || typeof dtype !== "object") {
            throw new TypeError("A dtype is described with gw.dtypes.Integer, Float or Codebook, or given by its name.");
        }
        this.name = dtype.name;
        // "bool", "int" or "float"
        this.kind = dtype.kind;
        // Bits per element as stored.
        this.bits = dtype.bits;
        this.signed = dtype.signed;
    }

    toString() {
        return this.name;
    }
}

function requireInteger(value, what, min, max) {
    if (!Number.isInteger(value) || value < min || value > max) {
        throw new TypeError(`${what} must be an integer from ${min} to ${max}.`);
    }
}

/**
 * An integer with 1 to 32 bits.
 * - bits:   bits per element
 * - signed: default true (two's complement)
 * 8, 16 and 32 bits are the native integers, which wrap on overflow. Every other width is
 * stored packed and saturates at its limits.
 */
export class Integer extends DType {
    constructor(options = {}) {
        const { bits, signed = true } = requireOptions(options, ["bits", "signed"], "The options of an Integer dtype");
        requireInteger(bits, "Integer: bits", 1, 32);
        super(getDType(`${signed ? "" : "u"}int${bits}`));
        Object.freeze(this);
    }
}

/**
 * A float with 1 sign bit, an exponent and a mantissa, laid out as in IEEE 754: at most 32
 * bits in total.
 * - exponentBits: 1 to 10 (2 to 11 with infinity)
 * - mantissaBits: 0 or more
 * - infinity: the highest exponent is reserved for infinity and NaN, as in IEEE 754. Default false.
 * - nan:      there is a NaN. Default: the value of `infinity`. With nan but no infinity, a
 *             single bit pattern is NaN and the format can have at most 16 bits.
 * Without infinity and NaN, every bit pattern is a number, which doubles the range.
 * The layouts of float16 and float32 give those native types, which do not saturate: a number
 * beyond their range becomes infinity.
 */
export class Float extends DType {
    constructor(options = {}) {
        const { exponentBits, mantissaBits, infinity = false, nan = infinity } = requireOptions(options, ["exponentBits", "mantissaBits", "infinity", "nan"], "The options of a Float dtype");
        requireInteger(exponentBits, "Float: exponentBits", 1, 11);
        requireInteger(mantissaBits, "Float: mantissaBits", 0, 30);
        if (infinity && !nan) {
            throw new TypeError("Float: a format with infinity must also have NaN.");
        }
        const layout = `float${1 + exponentBits + mantissaBits}_e${exponentBits}m${mantissaBits}`;
        // The layout of a native type (float16, float32) gives that type: getDType() knows them.
        super(getDType(layout + (infinity ? "_ieee" : (nan ? "_nan" : ""))));
        this.exponentBits = exponentBits;
        this.mantissaBits = mantissaBits;
        this.infinity = infinity;
        this.nan = nan;
        Object.freeze(this);
    }
}

// A short, stable fingerprint of a list of levels (FNV-1a over their float32 bytes).
function fingerprint(levels) {
    const bytes = new Uint8Array(Float32Array.from(levels).buffer);
    let hash = 0x811c9dc5;
    for (const byte of bytes) {
        hash = Math.imul(hash ^ byte, 0x01000193) >>> 0;
    }
    return hash.toString(16).padStart(8, "0");
}

/**
 * A codebook: the dtype holds exactly the listed values, and every number is rounded to the
 * nearest one. This expresses any quantization scheme with fixed values.
 * - levels: up to 65536 finite numbers
 * - bits:   bits per element. Default: the fewest that can tell the levels apart.
 * - name:   default: made from the number of bits and a fingerprint of the levels
 */
export class Codebook extends DType {
    constructor(options = {}) {
        const { levels, bits, name } = requireOptions(options, ["levels", "bits", "name"], "The options of a Codebook dtype");
        // Checked before anything is made of them: a fingerprint, or a comparison with a
        // codebook that exists, would take "1" for 1.
        if (!Array.isArray(levels) || levels.length < 1 || !levels.every((level) => typeof level === "number")) {
            throw new TypeError("Codebook: levels must be a non-empty array of finite numbers.");
        }
        if (name !== undefined && (typeof name !== "string" || name === "")) {
            throw new TypeError("Codebook: name must be a non-empty string.");
        }
        const used = bits ?? codebookBits(levels.length);
        const resolved = name ?? `codebook${used}_${fingerprint(levels)}`;
        // Two codebooks with the same levels and bits are the same dtype, under a given name
        // (described again, or after a saved model defined it) as under a generated one, which
        // holds only a fingerprint of the levels: the levels themselves are compared.
        let dtype;
        if (hasDType(resolved)) {
            dtype = getDType(resolved);
            const same = dtype.bits === used && dtype.levels?.length === levels.length
                && dtype.levels.every((level, index) => Object.is(level, Math.fround(levels[index])));
            if (!same && name !== undefined) {
                throw new Error(`Dtype "${name}" is already defined${dtype.levels === undefined ? "" : ", as a codebook with other levels or bits"}.`);
            }
            if (!same) {
                throw new Error(`Another codebook already has the generated name "${resolved}". Give this one a "name".`);
            }
        } else {
            dtype = defineDType({ "name": resolved, levels, "bits": used });
        }
        super(dtype);
        this.levels = dtype.levels;
        Object.freeze(this);
    }
}
