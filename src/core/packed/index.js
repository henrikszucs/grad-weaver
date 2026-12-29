// Narrow ("packed") data types: formats with 1 to 32 bits per element that JavaScript has no
// typed array for, such as 4-bit and 8-bit floats, integers of any width, and codebooks. The
// packed dtypes of core/dtype/ are built on what this component makes of a format.
//
// Every such format is described by a codec, a pair of functions:
// - codeOf(number):  the bit pattern (code) of the nearest value the format can hold;
//                    out-of-range numbers saturate. A number halfway between two values goes
//                    to the even integer, the even mantissa (floats; if the format has no
//                    mantissa bits, away from zero between two powers of two and to zero
//                    below the smallest), or the even code (tables);
// - valueOf(code):   the value of a bit pattern.
// There are three codecs: integers (integer.js) and floats (float.js) are calculated, at any
// width up to 32 bits; everything else is looked up in a table of all values, up to 16 bits
// (table.js). From a codec, createPacked() (packing.js) derives quantize, encode and decode, but
// for bfloat16, whose loops of its own go through float32's bits (bfloat16.js).

export { BFLOAT16_LOOPS } from "./bfloat16.js";
export { floatCodec } from "./float.js";
export { integerCodec, roundHalfEven } from "./integer.js";
export { createPacked } from "./packing.js";
export { minifloatTable, tableCodec } from "./table.js";
