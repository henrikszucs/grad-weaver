// GLSL for the WebGL backends: the dialects (dialect.js), index arithmetic (indexing.js), helper
// functions (functions.js) and the element-wise emitter (elementwise.js).

export { Glsl, inputsOf } from "./dialect.js";
export { canEmit, elementwiseOps, elementwiseShaders } from "./elementwise.js";
export { offset } from "./indexing.js";
