// What the "js" kernels declare of the dtypes they take (the kernel registry's `dtypes`, see
// backend/kernel-dtypes.js). The general kernels take every dtype and calculate it as the reference
// kernels do: a native dtype in itself, a packed one in its host array's dtype (float32 for small
// floats and codebooks, float64 for packed integers and wide floats; the step rounds the result);
// they sum floats in float64, JavaScript's numbers, and integers in what they calculate in (int32
// and uint32 wrap at every step). The kernels of composite ops and of fused patterns take float32,
// summed in float64, and float64 (composite.js), and round as storing a value of the dtype does
// (roundingOf()).

import { getDType } from "../../../core/dtype/index.js";
import { hostDType } from "../../kernels.js";

/** The entry of a general "js" kernel for a result of `dtype`. */
export function generalDTypes(dtype) {
    const compute = hostDType(dtype);
    return { "storage": dtype, compute, "accumulate": getDType(compute).kind === "float" ? "float64" : compute };
}

/**
 * What storing a value of a float dtype does to a number, for the kernels that round as their
 * decompositions store (composite.js): Math.fround for float32, nothing for float64.
 */
export const roundingOf = (dtype) => (dtype === "float32" ? Math.fround : (value) => value);

/** The dtypes of the "js" kernels that take floats only: float32 summed in float64, and float64. */
export const FLOAT_DTYPES = Object.freeze([{ "storage": "float32", "accumulate": "float64" }, "float64"]);

/** The typed array of each of those dtypes. */
export const FLOAT_ARRAYS = Object.freeze({ "float32": Float32Array, "float64": Float64Array });
