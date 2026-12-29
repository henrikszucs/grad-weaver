// How the "vulkan" backend holds each dtype: in its own width where the device has the storage and
// arithmetic for it, else widened as WebGPU widens it (../webgpu/dtypes.js), or only on the host.
// How a result is rounded to a dtype's values is the GPU backends' (../gpu/dtypes.js).
//
// - float32, int32, uint32: themselves. bool: a byte of 0 or 1 where the device has 8-bit
//   storage, else a 32-bit integer.
// - float64, and the packed floats that only float64 holds: float64, where the device has it
//   (most desktop GPUs, at a fraction of float32's speed; not Intel's Arc); else the host's.
// - int8, uint8, int16, uint16: themselves where the device has 8- or 16-bit storage and
//   arithmetic, else 32-bit integers; results wrap.
// - float16 and the packed floats it holds (fp8, fp4): float16 where the device has it, else
//   float32. bfloat16: in 16 bits where the device has 16-bit storage, the top half of a float32's
//   bits as a u16 (bfloat16 is float32 with the bottom half of the mantissa cut), loaded by
//   shifting it up into an f32 and stored by taking the top half of one rounded to bfloat16, so
//   that a model of precision "bfloat16" moves half the bytes; else float32. The other packed
//   floats that float32 holds: float32.
// - Packed integers up to 30 bits: int32; results saturate. Codebooks of up to 256 levels: float16
//   or float32, as their levels need.
//
// A device's `target` says what it has: { float64, float16, int16, int8 } (device/properties.js).

import { getDType } from "../../core/dtype/index.js";
import { overflows, roundingOf } from "../gpu/dtypes.js";
import { floatFormat } from "../gpu/formats.js";

// Packed integers are calculated in 32-bit integers, as on WebGPU.
const PACKED_INT_BITS = 30;

const STORAGE = {
    "f64": [8, Float64Array, "float64"],
    "f32": [4, Float32Array, "float32"],
    "f16": [2, globalThis.Float16Array, "float16"],
    "i32": [4, Int32Array, "int32"],
    "u32": [4, Uint32Array, "uint32"],
    "i16": [2, Int16Array, "int16"],
    "u16": [2, Uint16Array, "uint16"],
    "i8": [1, Int8Array, "int8"],
    "u8": [1, Uint8Array, "uint8"]
};

const NATIVE = { "float32": "f32", "int32": "i32", "uint32": "u32" };

const holdsAsFloat16 = (values) => typeof Math.f16round === "function" && values.every((value) => Object.is(Math.f16round(value), value));

/**
 * The layout of a dtype on a device of `target`, or null where only the host holds it:
 * - storage:  the type of a buffer's elements ("f64", "f32", "f16", "i32", "u32", "i16", "u16",
 *             "i8", "u8"); with `topHalf`, bfloat16's u16 words (encode() and decode() of a
 *             transfer turn host values into them and back)
 * - compute:  the type it is calculated in ("f64", "f32", "i32", "u32"): narrow integers in 32
 *             bits, float16 in float32, as on WebGPU
 * - bytes:    bytes per element
 * - array:    the typed array a transfer uses
 * - dtype:    the dtype the storage is (storageDType())
 * - rounding: null where the compute type holds just the dtype's values; else how a result is
 *             rounded to them (roundingOf() in ../gpu/dtypes.js)
 */
export function layoutOf(dtype, target) {
    const resolved = getDType(dtype);
    const key = `${target.float64 ? 1 : 0}${target.float16 ? 1 : 0}${target.int16 ? 1 : 0}${target.int8 ? 1 : 0}`;
    if (!cache.has(key)) {
        cache.set(key, new WeakMap());
    }
    const layouts = cache.get(key);
    if (!layouts.has(resolved)) {
        layouts.set(resolved, findLayout(resolved, target));
    }
    return layouts.get(resolved);
}

const cache = new Map();

// The type each storage is calculated in: narrow integers in 32 bits, float16 in float32.
const COMPUTE = { "f64": "f64", "f32": "f32", "f16": "f32", "i32": "i32", "u32": "u32", "i16": "i32", "u16": "u32", "i8": "i32", "u8": "u32" };

function layout(storage, rounding = null) {
    const [bytes, array, dtype] = STORAGE[storage];
    return Object.freeze({ storage, "compute": COMPUTE[storage], bytes, array, dtype, rounding });
}

// A bfloat16 code that is a NaN made the quiet NaN, as the host packs NaN.
function quiet(halves, i) {
    if ((halves[i] & 0x7fff) > 0x7f80) {
        halves[i] = 0x7fc0;
    }
}

// bfloat16 in 16 bits (see above): u16 words of the top halves of float32s, calculated in f32. A
// transfer encodes the host's float32 values into them, rounding to the nearest (ties to even;
// NaN as the quiet NaN), and decodes them back.
function topHalfLayout(rounding) {
    // Loops, not TypedArray.from(source, map): with a map, V8 made a list of the whole length first,
    // which a prediction of GPT-2's 205 M scores ran out of memory for.
    const encode = (values) => {
        const bits = new Uint32Array((values instanceof Float32Array ? values : Float32Array.from(values)).slice().buffer);
        const halves = new Uint16Array(bits.length);
        for (let i = 0; i < bits.length; i++) {
            const word = bits[i];
            halves[i] = (word & 0x7fffffff) > 0x7f800000 ? 0x7fc0 | ((word >>> 16) & 0x8000) : (word + 0x7fff + ((word >>> 16) & 1)) >>> 16;
        }
        return halves;
    };
    const decode = (halves) => {
        const words = new Uint32Array(halves.length);
        for (let i = 0; i < halves.length; i++) {
            words[i] = halves[i] << 16;
        }
        return new Float32Array(words.buffer);
    };
    // The words as the codes the host packs bfloat16 in (core/packed/bfloat16.js), a read's whole
    // result taken as a tensor's (read()'s `codes`): a NaN made the quiet NaN, 0x7fc0, as the host
    // has it. In place: `halves` is a read's own copy. Two words at a time, looked at closer only
    // where either has an exponent of all ones: half the iterations, which a read of GPT-2's 103 M
    // scores spends 60 to 125 ms on one at a time (before V8 has optimized the loop, the larger).
    const codes = (halves) => {
        const pairs = halves.byteOffset % 4 === 0 ? new Int32Array(halves.buffer, halves.byteOffset, halves.length >> 1) : null;
        const paired = pairs === null ? 0 : 2 * pairs.length;
        for (let i = 0; i < paired; i += 2) {
            const pair = pairs[i >> 1];
            if ((pair & 0x7f80) === 0x7f80 || (pair & 0x7f800000) === 0x7f800000) {
                quiet(halves, i);
                quiet(halves, i + 1);
            }
        }
        for (let i = paired; i < halves.length; i++) {
            quiet(halves, i);
        }
        return new Uint8Array(halves.buffer, halves.byteOffset, halves.byteLength);
    };
    return Object.freeze({ "storage": "u16", "compute": "f32", "bytes": 2, "array": Uint16Array, "dtype": "bfloat16", rounding, "topHalf": true, encode, decode, codes });
}

function findLayout(dtype, target) {
    const half = target.float16 && STORAGE.f16[1] !== undefined;
    if (Object.hasOwn(NATIVE, dtype.name)) {
        return layout(NATIVE[dtype.name]);
    }
    if (dtype.name === "bool") {
        return Object.freeze({ ...layout(target.int8 ? "u8" : "u32"), "dtype": "bool" });
    }
    if (dtype.name === "float64") {
        return target.float64 ? layout("f64") : null;
    }
    const rounding = roundingOf(dtype, PACKED_INT_BITS);
    if (rounding === undefined) {
        // A packed float that float32 does not hold: float64 holds every one (of up to 32 bits).
        return target.float64 && dtype.packed && dtype.kind === "float" && !dtype.levels ? layout("f64", { "kind": "float", ...floatFormat(dtype) }) : null;
    }
    switch (rounding.kind) {
        case "wrap": {
            const own = rounding.bits === 8 ? target.int8 : target.int16;
            return layout(own ? `${rounding.signed ? "i" : "u"}${rounding.bits}` : (rounding.signed ? "i32" : "u32"), rounding);
        }
        case "clamp":
            return layout("i32", rounding);
        case "table":
            return layout(half && holdsAsFloat16(dtype.levels) ? "f16" : "f32", rounding);
        default: {
            if (dtype.name === "bfloat16" && target.int16) {
                return topHalfLayout(rounding);
            }
            const fitsFloat16 = rounding.max <= 65504 && rounding.smallest >= 2 ** -24 && rounding.mantissaBits <= 10;
            return layout(half && fitsFloat16 ? "f16" : "f32", rounding);
        }
    }
}

/** The dtype a device of `target` stores a dtype in (itself if native), or null if only the host holds it. */
export function storageDTypeOf(dtype, target) {
    return layoutOf(dtype, target)?.dtype ?? null;
}

/** The dtypes a device of `target` calculates in itself; the others are widened to them. */
export function nativeDTypes(target) {
    return Object.freeze(["float32", "int32", "uint32", "bool", ...(target.float64 ? ["float64"] : [])]);
}

// The dtype each compute type stands for, in model.plan() and diagnostics.
const COMPUTE_DTYPES = { "f64": "float64", "f32": "float32", "i32": "int32", "u32": "uint32" };

// The device that kernels are offered for: one with every optional feature. A device without one
// cannot store what needs it (canStore()), so placement keeps that work on the host.
const WIDEST = Object.freeze({ "float64": true, "float16": true, "int16": true, "int8": true });

/** The dtype the GPU calculates a dtype in (itself if native), or null if only the host holds it. */
export function computeDTypeOf(dtype) {
    const found = layoutOf(dtype, WIDEST);
    if (found === null) {
        return null;
    }
    return getDType(dtype).name === "bool" ? "bool" : COMPUTE_DTYPES[found.compute];
}

/**
 * The kernel registry's dtype entry for an op whose result has this dtype on the GPU, or null
 * where the GPU cannot calculate it exactly (the host does): a dtype only the host holds, a packed
 * float held in float64 (whose rounding the kernels lack), or a saturating integer's long sum or
 * wide product, which can wrap in 32 bits (overflows()).
 */
export function supports(op, dtype) {
    const found = layoutOf(dtype, WIDEST);
    if (found === null || overflows(op, found.rounding) || (found.storage === "f64" && found.rounding !== null)) {
        return null;
    }
    const compute = computeDTypeOf(dtype);
    return { "storage": getDType(dtype).name, compute, "accumulate": compute };
}
