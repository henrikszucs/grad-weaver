// Dtype rules shared by op definitions.

import { getDType, promote } from "../../core/dtype.js";

// Result of arithmetic on two dtypes. Arithmetic on booleans counts them, so it gives int32.
export function arithmetic(a, b) {
    const promoted = promote(a, b);
    return promoted === "bool" ? "int32" : promoted;
}

// Result of an op that only makes sense on real numbers (sqrt, exp, log, division, mean).
export function real(dtype) {
    return getDType(dtype).kind === "float" ? dtype : "float32";
}
