// The `dtypes` namespace: classes that describe a dtype of any width (an integer, a float or a
// codebook), and the names of the dtypes in use. The top-level `DType` (shared.d.ts) is a
// dtype's name; `DTypeLike` accepts either.

export namespace dtypes {
    /** Base class of the dtype descriptions. Use `Integer`, `Float` or `Codebook`. */
    export class DType {
        protected constructor();
        /** States the whole layout, e.g. "int5" or "float6_e3m2". Graphs and saved models store it. */
        readonly name: string;
        readonly kind: "bool" | "int" | "float";
        /** Bits per element as stored. */
        readonly bits: number;
        readonly signed: boolean;
        toString(): string;
    }

    export interface IntegerOptions {
        /** 1 to 32. */
        bits: number;
        /** Default: true. */
        signed?: boolean;
    }

    /**
     * An integer with 1 to 32 bits. 8, 16 and 32 bits are the native integers, which wrap on
     * overflow; every other width is stored packed and saturates at its limits.
     */
    export class Integer extends DType {
        constructor(options: IntegerOptions);
    }

    export interface FloatOptions {
        /** 1 to 10, or 2 to 11 with `infinity`. */
        exponentBits: number;
        /** 0 or more. With the sign bit and the exponent, at most 32 bits in total. */
        mantissaBits: number;
        /** Reserve the highest exponent for infinity and NaN, as in IEEE 754. Default: false. */
        infinity?: boolean;
        /**
         * There is a NaN. Default: the value of `infinity`. With a NaN but no infinity, a single
         * bit pattern is NaN (as in FP8 E4M3) and the format can have at most 16 bits.
         */
        nan?: boolean;
    }

    /**
     * A float with 1 sign bit, an exponent and a mantissa, laid out as in IEEE 754.
     * Without infinity and NaN every bit pattern is a number, which doubles the range.
     * Numbers are rounded to the nearest value the format can hold, and saturate at its limits.
     * The layouts of the native types are those types ("float16", where the runtime has a
     * Float16Array, and "float32"; also by their layout names, "float16_e5m10_ieee" and
     * "float32_e8m23_ieee"), which do not saturate: a number beyond their range is infinity.
     */
    export class Float extends DType {
        constructor(options: FloatOptions);
        readonly exponentBits: number;
        readonly mantissaBits: number;
        readonly infinity: boolean;
        readonly nan: boolean;
    }

    export interface CodebookOptions {
        /** The values the dtype can hold: up to 65536 finite numbers. */
        levels: number[];
        /** Bits per element. Default: the fewest that can tell the levels apart. */
        bits?: number;
        /**
         * Default: made from the number of bits and a fingerprint of the levels. A name that is
         * already a codebook's may be given again with the same levels and bits (an equal
         * object of the same dtype); with others, or the name of another dtype, it throws.
         */
        name?: string;
    }

    /**
     * A codebook: the dtype holds exactly the listed values, and every number is rounded to
     * the nearest one. This expresses any quantization scheme with fixed values.
     */
    export class Codebook extends DType {
        constructor(options: CodebookOptions);
        readonly levels: readonly number[];
    }

    /** Names of the dtypes in use so far: the built-in ones and those that have been created. */
    export function list(): string[];
}
