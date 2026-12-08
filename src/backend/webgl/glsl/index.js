// GLSL for the WebGL backends: the dialects (dialect.js), index arithmetic (indexing.js), helper
// functions (functions.js, numbers.js), texels (texels.js), values of every dtype (values.js,
// rounding.js) and the element-wise emitter (elementwise.js).

export { Glsl, inputsOf } from "./dialect.js";
export { canEmit, elementwiseOps, elementwiseShaders } from "./elementwise.js";
export { offset } from "./indexing.js";
export { exactFloat } from "./rounding.js";
export { boolOf, convert, isTrue, maxOf, minOf, reluOf, round, smallestOf, widen, ZERO, zeroOf } from "./values.js";
