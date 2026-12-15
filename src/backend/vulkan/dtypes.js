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
//   float32; bfloat16 and the other packed floats that float32 holds: float32.
// - Packed integers up to 30 bits: int32; results saturate. Codebooks of up to 256 levels: float16
//   or float32, as their levels need.
//
// A device's `target` says what it has: { float64, float16, int16, int8 } (device/properties.js).

import { getDType } from "../../core/dtype/index.js";
import { roundingOf } from "../gpu/dtypes.js";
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
 *             "i8", "u8")
 * - bytes:    bytes per element
 * - array:    the typed array a transfer uses
 * - dtype:    the dtype the storage is (storageDType())
 * - rounding: null where the storage is the dtype itself; else how a result is rounded to the
 *             dtype's values (roundingOf() in ../gpu/dtypes.js)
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

function layout(storage, rounding = null) {
    const [bytes, array, dtype] = STORAGE[storage];
    return Object.freeze({ storage, bytes, array, dtype, rounding });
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
    if (dtype.name === "float16" && half) {
        return layout("f16");
    }
    const rounding = roundingOf(dtype, PACKED_INT_BITS);
    if (rounding === undefined) {
        // A packed float that float32 does not hold: float64 holds every one (of up to 32 bits).
        return target.float64 && dtype.packed && dtype.kind === "float" && !dtype.levels ? layout("f64", { "kind": "float", ...floatFormat(dtype) }) : null;
    }
    switch (rounding.kind) {
        case "wrap": {
            const own = rounding.bits === 8 ? target.int8 : target.int16;
            const storage = own ? `${rounding.signed ? "i" : "u"}${rounding.bits}` : (rounding.signed ? "i32" : "u32");
            return layout(storage, own ? null : rounding);
        }
        case "clamp":
            return layout("i32", rounding);
        case "table":
            return layout(half && holdsAsFloat16(dtype.levels) ? "f16" : "f32", rounding);
        default: {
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
