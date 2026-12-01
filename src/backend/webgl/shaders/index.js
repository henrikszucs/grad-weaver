// The fragment shaders of the WebGL backends for the ops that are not element-wise, each written
// once for GLSL ES 3.00 and 1.00 (see glsl/dialect.js). Each function builds the source for one
// node with concrete shapes; `target` is { version, maxTextureSize, maxDrawBuffers } of the device.

export { conv2dKernelGradientShader, conv2dShader, conv2dTransposeShader } from "./conv.js";
export { matmulShader, reduceShader } from "./products.js";
export { broadcastShader, concatShader, sliceShader, transposeShader } from "./shape.js";
