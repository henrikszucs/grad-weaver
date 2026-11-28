// How the "webgpu" backend holds each dtype. Dtypes fall into three groups:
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

import { getDType } from "../../core/dtype.js";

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

// The bits of a float32, for exact constants in WGSL.
export function bitsOf(value) {
    return new Uint32Array(Float32Array.of(value).buffer)[0];
}

const holdsAsFloat16 = (values) => typeof Math.f16round === "function" && values.every((value) => Object.is(Math.f16round(value), value));

// The parameters of a float format from its layout ("float:e4m3:nan").
function floatFormat(dtype) {
    const match = /^float:e(\d+)m(\d+):(\w+)$/.exec(dtype.layout);
    const exponentBits = Number(match[1]);
    const mantissaBits = Number(match[2]);
    const kind = match[3];
    const bias = 2 ** (exponentBits - 1) - 1;
    const top = 2 ** exponentBits - 1;
    const mantissas = 2 ** mantissaBits;
    // The largest value: IEEE formats reserve the top exponent; formats with a NaN but no
    // infinity (FP8 E4M3) give up only its last pattern; the others use every pattern.
    const max = {
        "ieee": 2 ** (top - 1 - bias) * (2 - 1 / mantissas),
        "nan": 2 ** (top - bias) * (2 - 2 / mantissas),
        "plain": 2 ** (top - bias) * (2 - 1 / mantissas)
    }[kind];
    return {
        mantissaBits,
        "smallestPower": 1 - bias,
        "smallest": 2 ** (1 - bias - mantissaBits),
        max,
        // What NaN becomes, and what happens beyond the largest value.
        "nan": kind === "plain" ? "zero" : "keep",
        "infinity": kind === "ieee" ? "keep" : "saturate",
        "overflow": "saturate"
    };
}

// The rounding of float16 as JavaScript's Float16Array does it: IEEE 754, so numbers beyond the
// largest value overflow to infinity instead of saturating.
const FLOAT16 = {
    "mantissaBits": 10,
    "smallestPower": -14,
    "smallest": 2 ** -24,
    "max": 65504,
    "nan": "keep",
    "infinity": "keep",
    "overflow": "infinity",
    // Halfway between the largest value and the next power of two: from here on, infinity.
    "threshold": 65520
};

// The rounding of a codebook, derived from the host's own quantizer so that the GPU rounds
// every float32 exactly as the host does: the sorted levels, the smallest float32 at which each
// next level takes over, and what NaN, 0 and -0 become.
function codebookRounding(dtype) {
    const quantize = (value) => dtype.packed.quantize(Float64Array.of(value))[0];
    const same = (a, b) => Object.is(a, b);
    // Float32 numbers in order: -0 comes just before +0.
    const words = new Uint32Array(1);
    const floats = new Float32Array(words.buffer);
    const toOrder = (value) => {
        floats[0] = value;
        return words[0] >= 0x80000000 ? -(words[0] - 0x80000000) - 1 : words[0];
    };
    const fromOrder = (order) => {
        words[0] = order < 0 ? -(order + 1) + 0x80000000 : order;
        return floats[0];
    };
    // The distinct levels in order, -0 before 0 (a Set would take them for one).
    const levels = [];
    const negativeFirst = (a, b) => Number(Object.is(b, -0)) - Number(Object.is(a, -0));
    for (const level of dtype.levels.map(quantize).sort((a, b) => a - b || negativeFirst(a, b))) {
        if (!levels.some((known) => same(known, level))) {
            levels.push(level);
        }
    }
    const thresholds = [];
    for (let i = 1; i < levels.length; i++) {
        // The first float32 above the previous level that no longer rounds to it.
        let low = toOrder(levels[i - 1]);
        let high = toOrder(levels[i]);
        while (low + 1 < high) {
            const middle = Math.floor((low + high) / 2);
            if (same(quantize(fromOrder(middle)), levels[i - 1])) {
                low = middle;
            } else {
                high = middle;
            }
        }
        thresholds.push(fromOrder(high));
    }
    return { levels, thresholds, "nan": quantize(NaN), "zero": quantize(0), "negativeZero": quantize(-0) };
}

/**
 * The layout of a dtype on a device, or null if only the host can hold it:
 * - storage:  WGSL type of the buffer's elements ("f32", "f16", "i32", "u32")
 * - compute:  WGSL type it is calculated in ("f32", "i32", "u32")
 * - bytes:    bytes per element in a buffer
 * - array:    the typed array a transfer uses
 * - rounding: null for native dtypes; otherwise how a result is rounded to the dtype's values:
 *             { kind: "wrap", bits, signed }, { kind: "clamp", min, max },
 *             { kind: "float", ...format } or { kind: "table", levels, thresholds, ... }
 * - f16:      true if the device has "shader-f16" (and the runtime has Float16Array)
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

/**
 * The kernel registry's dtype entry for an op whose result has this dtype on the GPU, or null if
 * the GPU cannot calculate it exactly (it then runs on the host).
 */
// The ops whose results are long sums of products or values.
const LONG_SUMS = new Set(["matmul", "reduceSum", "conv2d", "conv2dTranspose", "conv2dKernelGradient", "scatterAdd"]);

export function supports(op, dtype) {
    const found = layoutOf(dtype);
    if (found === null) {
        return null;
    }
    if (found.rounding?.kind === "clamp") {
        // Saturating integers: a sum of many (matmul, reduceSum, the convolutions, scatterAdd)
        // can wrap in i32, and so can a product of wide ones.
        if (LONG_SUMS.has(op) || (op === "mul" && found.rounding.bits > PACKED_INT_PRODUCT_BITS)) {
            return null;
        }
    }
    const compute = computeDTypeOf(dtype);
    return { "storage": dtype, compute, "accumulate": compute };
}
