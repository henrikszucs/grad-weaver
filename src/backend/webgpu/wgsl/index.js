// WGSL source for the "webgpu" backend: the Shader class that builds one compute shader
// (shader.js), the helper functions it adds (rounding.js, functions.js, math.js with trig.js),
// index arithmetic (indexing.js), and the element-wise emitter (elementwise.js). Everything here
// only builds source text; the kernels (kernels/) compile and run it.

// Results are not bit-for-bit those of the reference kernels, as on the "js" backend. WGSL
// calculates float32 in float32 (the reference uses doubles and rounds once), its exp, log and
// division are accurate to a few units in the last place, and sums are added in another order.
// Integer arithmetic wraps as on the host and is exact. Rounding to a narrow dtype follows the
// host's rules exactly; the value it rounds may differ as float32 results do. Tests compare
// with tolerances.

export { canEmit, elementwiseOps, elementwiseShader, memberLines } from "./elementwise.js";
export { broadcastSteps, gridFor, offsetExpression, perElement, rowBands, treeCombine, usesOf } from "./indexing.js";
export { exactF32 } from "./rounding.js";
export { BYTES, Shader, shaderFor, WORKGROUP, ZERO } from "./shader.js";
