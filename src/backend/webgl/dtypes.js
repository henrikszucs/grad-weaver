// How the WebGL backends hold each dtype: layoutOf() gives the GLSL type a dtype is calculated in
// and how a result is rounded to it, supports() whether the GPU calculates an op's result exactly,
// and toTexels() and fromTexels() convert host values to what texels hold and back
// (device/textures.js). How narrow floats and codebooks round is in ../gpu/formats.js.
//
// "webgl2" (GLSL ES 3.00, texels of 32-bit words) holds what "webgpu" holds without float16:
// - Native: float32 ("float"), int32 ("int"), uint32 and bool ("uint", bool as 0 or 1).
// - Widened: int8 and int16 in int, uint8 and uint16 in uint, their results wrapped; float16
//   and the packed floats that float32 holds in float, rounded half to even with the format's
//   rules; packed integers of up to 30 bits in int, saturated; codebooks of up to 256 levels.
// "webgl" (GLSL ES 1.00, no integers) holds every dtype whose values float32 holds exactly, as
// float32 values: bool, the 8- and 16-bit integers, float16, the packed floats that float32
// holds, packed integers of up to 24 bits, codebooks. Its arithmetic is float32's, exact below
// 2^24, so supports() leaves on the host what can pass that before it is wrapped: products of
// 16-bit integers, and long sums of integers. uint32 stays on the host there, and so does int32,
// but as indices (indices.js): the GPU holds them as float32 values for the instructions whose
// results are exact from them (a layout with `indices`), and gives them as argMax's result only.
// Everything else (float64, wider packed dtypes) runs on the host on both.

import { getDType } from "../../core/dtype/index.js";
import { codebookRounding, FLOAT16, floatFormat } from "../gpu/formats.js";

const CODEBOOK_LEVELS = 256;

// The widest packed integers each version holds; on "webgl2", the widest whose products cannot
// overflow int (sums of two cannot up to 30 bits). On "webgl", saturating sums and products are
// exact: float32 rounds monotonically, so a result beyond the largest value stays beyond it.
const PACKED_INT_BITS = { "2": 30, "1": 24 };
const PACKED_INT_PRODUCT_BITS = 15;

// On "webgl", the widest wrapping integers whose products float32 holds exactly.
const FLOAT_PRODUCT_BITS = 8;

// The ops whose results are long sums of products or values.
const LONG_SUMS = new Set(["matmul", "matmulTransposed", "reduceSum", "cumulativeSum", "conv2d", "conv2dTranspose", "conv2dKernelGradient", "scatterAdd", "indexAdd", "resample"]);

// The ops that need the bits of a float, which GLSL ES 1.00 does not see.
const BITS = new Set(["isNaN", "isFinite"]);

/**
 * The layout of a dtype on a WebGL version, or null if only the host holds it:
 * - compute:  the GLSL type it is calculated in: "float", "int" or "uint"
 * - kind:     the arithmetic its values follow: "float", "int", "uint" or "bool" (on "webgl",
 *             integers and bools are calculated in float, as integers)
 * - rounding: null for native dtypes; otherwise how a result is rounded to the dtype's values:
 *             { kind: "wrap", bits, signed }, { kind: "clamp", min, max, bits, signed },
 *             { kind: "float", ...format } or { kind: "table", levels, thresholds, ... }
 */
export function layoutOf(dtype, version) {
    const resolved = getDType(dtype);
    const cache = layouts[version];
    if (!cache.has(resolved)) {
        cache.set(resolved, findLayout(resolved, version));
    }
    return cache.get(resolved);
}

const layouts = { "2": new WeakMap(), "1": new WeakMap() };

function layout(compute, kind, rounding = null, indices = false) {
    return Object.freeze({ compute, kind, rounding, indices });
}

function findLayout(dtype, version) {
    const words = version === 2;
    // On "webgl", every value is a float.
    const type = (wanted) => (words ? wanted : "float");
    switch (dtype.name) {
        case "float32":
            return layout("float", "float");
        case "int32":
            return words ? layout("int", "int") : layout("float", "int", null, true);
        case "uint32":
            return words ? layout("uint", "uint") : null;
        case "bool":
            return layout(type("uint"), "bool");
        case "int8":
        case "int16":
            return layout(type("int"), "int", { "kind": "wrap", "bits": dtype.bits, "signed": true });
        case "uint8":
        case "uint16":
            return layout(type("uint"), "uint", { "kind": "wrap", "bits": dtype.bits, "signed": false });
        case "float16":
            return layout("float", "float", { "kind": "float", ...FLOAT16 });
        default:
    }
    if (!dtype.packed) {
        return null;   // float64
    }
    if (dtype.levels) {
        return dtype.levels.length > CODEBOOK_LEVELS ? null : layout("float", "float", { "kind": "table", ...codebookRounding(dtype) });
    }
    if (dtype.kind === "int") {
        if (dtype.bits > PACKED_INT_BITS[version]) {
            return null;
        }
        const count = 2 ** dtype.bits;
        const [min, max] = dtype.signed ? [-count / 2, count / 2 - 1] : [0, count - 1];
        return layout(type("int"), dtype.signed ? "int" : "uint", { "kind": "clamp", min, max, "bits": dtype.bits, "signed": dtype.signed });
    }
    return dtype.widen === "float32" ? layout("float", "float", { "kind": "float", ...floatFormat(dtype) }) : null;
}

// The dtype that a GLSL type stands for, in model.plan() and diagnostics.
const DTYPE_OF = { "float": "float32", "int": "int32", "uint": "uint32" };

// The dtype a version calculates a dtype in (itself if native), or null if only the host holds it.
export function computeDTypeOf(dtype, version) {
    const found = layoutOf(dtype, version);
    if (found === null) {
        return null;
    }
    return found.kind === "bool" ? "bool" : DTYPE_OF[found.compute];
}

/**
 * The kernel registry's dtype entry for an op whose result has this dtype on a WebGL version, or
 * null if the GPU cannot calculate it exactly (it then runs on the host).
 */
export function supports(op, dtype, version) {
    const found = layoutOf(dtype, version);
    if (found === null) {
        return null;
    }
    const { rounding, kind } = found;
    if (found.indices) {
        // Indices, which no op but argMax gives on the GPU (indices.js).
        return op === "argMax" ? { "storage": dtype, "compute": "float32", "accumulate": "float32" } : null;
    }
    if (version === 2) {
        // Saturating integers: a sum of many can wrap in int, and so can a product of wide ones.
        if (rounding?.kind === "clamp" && (LONG_SUMS.has(op) || (op === "mul" && rounding.bits > PACKED_INT_PRODUCT_BITS))) {
            return null;
        }
    } else if (BITS.has(op)) {
        return null;
    } else if (kind !== "float") {
        // Integers in float32: a sum of many can pass 2^24, and so can a product of 16-bit ones.
        if (LONG_SUMS.has(op) || (op === "mul" && rounding?.kind === "wrap" && rounding.bits > FLOAT_PRODUCT_BITS)) {
            return null;
        }
    }
    const compute = computeDTypeOf(dtype, version);
    return { "storage": dtype, compute, "accumulate": compute };
}

/**
 * Host values of a dtype (its typed array) as texels of a kind hold them: words (a Uint32Array:
 * a float's bits, an integer's) or float32 values (a Float32Array).
 */
export function toTexels(values, dtype, texels) {
    if (texels !== "words") {
        return values instanceof Float32Array ? values : Float32Array.from(values);
    }
    const array = ARRAYS[layoutOf(dtype, 2).compute];
    const held = values instanceof array ? values : array.from(values);
    return new Uint32Array(held.buffer, held.byteOffset, held.length);
}

// Values read back from texels of a kind (words or float32 values), in the dtype's typed array.
export function fromTexels(values, dtype, texels) {
    let held = values;
    if (texels === "words") {
        const array = ARRAYS[layoutOf(dtype, 2).compute];
        held = new array(values.buffer, values.byteOffset, values.length);
    }
    const { array } = getDType(dtype);
    return held instanceof array ? held : new array(held);
}

const ARRAYS = { "float": Float32Array, "int": Int32Array, "uint": Uint32Array };
