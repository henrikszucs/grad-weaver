// How the "webgpu" backend holds each dtype: natively, widened (held exactly in a wider type and
// rounded back after each op), or only on the host. layoutOf() gives a dtype's layout on a
// device, supports() whether the GPU calculates an op's result exactly. How narrow floats and
// codebooks round is in ../../gpu/formats.js.

import { getDType } from "../../../core/dtype/index.js";
import { codebookRounding, FLOAT16, floatFormat } from "../../gpu/formats.js";

// Dtypes fall into three groups:
//
// - Native: the GPU calculates in them. float32, int32, uint32, and bool (a u32 of 0 or 1).
// - Widened: the GPU holds every value exactly in a wider type, calculates in f32, i32 or u32,
//   and rounds each result back to the dtype's values, as the host does. This makes them run on
//   the GPU without error, not faster: what it saves is the trip to the host.
//   - int8, int16, uint8, uint16: stored in 32 bits; results wrap.
//   - float16 and the packed floats that float32 holds (fp8, fp4, bfloat16, ...): stored as f16
//     where the device has "shader-f16" and f16 holds every value (float16, fp8, fp4, not
//     bfloat16), as f32 otherwise; results are rounded half to even, and saturate or overflow
//     as the format does. (A GPU may treat float32's own subnormals as zero, which WGSL allows,
//     so bfloat16's subnormals, which are float32 subnormals, can become 0.)
//   - Packed integers up to 30 bits: stored in i32; results saturate.
//   - Codebooks up to 256 levels: stored as f16 or f32; results go to the nearest level.
// - Host-only: what no GPU type holds exactly: float64, packed floats beyond float32, larger
//   packed integers and codebooks. Also work whose exact result can need more than 32 bits
//   on the way (see supports()): a packed integer saturates, so a sum that wraps in i32 would
//   come out wrong. Such work runs on the host (see core/compiler/placement.js).

// The dtypes the GPU calculates in.
export const NATIVE = Object.freeze(["float32", "int32", "uint32", "bool"]);

const CODEBOOK_LEVELS = 256;

// Packed integers are calculated in i32. A sum or difference of two cannot overflow with up to
// 30 bits, a product only with up to 15.
const PACKED_INT_BITS = 30;
const PACKED_INT_PRODUCT_BITS = 15;

const ARRAYS = { "f32": Float32Array, "i32": Int32Array, "u32": Uint32Array };
if (typeof Float16Array === "function") {
    ARRAYS.f16 = Float16Array;
}
const BYTES = { "f32": 4, "f16": 2, "i32": 4, "u32": 4 };

const holdsAsFloat16 = (values) => typeof Math.f16round === "function" && values.every((value) => Object.is(Math.f16round(value), value));

/**
 * The layout of a dtype on a device, or null if only the host can hold it:
 * - storage:  WGSL type of the buffer's elements ("f32", "f16", "i32", "u32")
 * - compute:  WGSL type it is calculated in ("f32", "i32", "u32")
 * - bytes:    bytes per element in a buffer
 * - array:    the typed array a transfer uses
 * - rounding: null for native dtypes; otherwise how a result is rounded to the dtype's values:
 *             { kind: "wrap", bits, signed }, { kind: "clamp", min, max },
 *             { kind: "float", ...format } or { kind: "table", levels, thresholds, ... }
 * `f16` (of the device's target): true if it has "shader-f16" (and the runtime Float16Array).
 */
export function layoutOf(dtype, { f16 = false } = {}) {
    const resolved = getDType(dtype);
    const cache = f16 ? layouts16 : layouts32;
    if (!cache.has(resolved)) {
        cache.set(resolved, findLayout(resolved, f16));
    }
    return cache.get(resolved);
}

const layouts16 = new WeakMap();
const layouts32 = new WeakMap();

function layout(storage, compute, rounding = null) {
    return Object.freeze({ storage, compute, "bytes": BYTES[storage], "array": ARRAYS[storage], rounding });
}

function findLayout(dtype, f16) {
    const floatStorage = (values) => (f16 && ARRAYS.f16 && holdsAsFloat16(values) ? "f16" : "f32");
    switch (dtype.name) {
        case "float32":
            return layout("f32", "f32");
        case "int32":
            return layout("i32", "i32");
        case "uint32":
        case "bool":
            return layout("u32", "u32");
        case "int8":
        case "int16":
            return layout("i32", "i32", { "kind": "wrap", "bits": dtype.bits, "signed": true });
        case "uint8":
        case "uint16":
            return layout("u32", "u32", { "kind": "wrap", "bits": dtype.bits, "signed": false });
        case "float16":
            return layout(f16 && ARRAYS.f16 ? "f16" : "f32", "f32", { "kind": "float", ...FLOAT16 });
        default:
    }
    if (!dtype.packed) {
        return null;   // float64
    }
    if (dtype.levels) {
        if (dtype.levels.length > CODEBOOK_LEVELS) {
            return null;
        }
        return layout(floatStorage(dtype.levels), "f32", { "kind": "table", ...codebookRounding(dtype) });
    }
    if (dtype.kind === "int") {
        if (dtype.bits > PACKED_INT_BITS) {
            return null;
        }
        const count = 2 ** dtype.bits;
        const [min, max] = dtype.signed ? [-count / 2, count / 2 - 1] : [0, count - 1];
        return layout("i32", "i32", { "kind": "clamp", min, max, "bits": dtype.bits });
    }
    if (dtype.widen !== "float32") {
        return null;   // a float wider than float32
    }
    const format = floatFormat(dtype);
    // f16 holds the format if its largest and smallest values and its precision fit.
    const fitsFloat16 = format.max <= 65504 && format.smallest >= 2 ** -24 && format.mantissaBits <= 10;
    return layout(f16 && ARRAYS.f16 && fitsFloat16 ? "f16" : "f32", "f32", { "kind": "float", ...format });
}

// The dtype that a WGSL type stands for, in model.plan() and diagnostics.
const DTYPE_OF = { "f32": "float32", "f16": "float16", "i32": "int32", "u32": "uint32" };

// The dtype the GPU calculates a dtype in (itself if native), or null if only the host holds it.
export function computeDTypeOf(dtype) {
    const found = layoutOf(dtype);
    if (found === null) {
        return null;
    }
    return getDType(dtype).name === "bool" ? "bool" : DTYPE_OF[found.compute];
}

// The dtype a device stores a dtype in (itself if native), or null if only the host holds it.
export function storageDTypeOf(dtype, target) {
    const found = layoutOf(dtype, target);
    if (found === null) {
        return null;
    }
    return getDType(dtype).name === "bool" ? "bool" : DTYPE_OF[found.storage];
}

// The ops whose results are long sums of products or values.
const LONG_SUMS = new Set(["matmul", "reduceSum", "cumulativeSum", "conv2d", "conv2dTranspose", "conv2dKernelGradient", "scatterAdd", "indexAdd", "resample"]);

/**
 * The kernel registry's dtype entry for an op whose result has this dtype on the GPU, or null if
 * the GPU cannot calculate it exactly (it then runs on the host).
 */
export function supports(op, dtype) {
    const found = layoutOf(dtype);
    if (found === null) {
        return null;
    }
    if (found.rounding?.kind === "clamp") {
        // Saturating integers: a sum of many (matmul, reduceSum, cumulativeSum, the convolutions,
        // scatterAdd, indexAdd, resample's transpose) can wrap in i32, and so can a product of
        // wide ones.
        if (LONG_SUMS.has(op) || (op === "mul" && found.rounding.bits > PACKED_INT_PRODUCT_BITS)) {
            return null;
        }
    }
    const compute = computeDTypeOf(dtype);
    return { "storage": dtype, compute, "accumulate": compute };
}
