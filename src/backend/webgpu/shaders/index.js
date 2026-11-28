// Compute shaders of the "webgpu" backend for the ops that are not element-wise. Each function
// builds the WGSL source for one node with concrete shapes, and the grid of workgroups to run it
// with; `target` is { f16, maxWorkgroups } of the device. `matmul` is the one hand-tuned kernel
// (tiles in workgroup memory); the others are memory-bound and kept simple. Narrow dtypes are
// read into the type they are calculated in, summed there, and rounded once at the end, as on
// the host.

export { conv2dKernelGradientShader, conv2dShader, conv2dTransposeShader } from "./conv.js";
export { gatherRowsShader, scatterAddShader } from "./gather.js";
export { matmulShader } from "./matmul.js";
export { normalizeGradShader, normalizeShader, varianceShader } from "./normalize.js";
export { randomUniformShader } from "./random.js";
export { reduceSplitShader, splitPays } from "./reduce-split.js";
export { reduceShader } from "./reduce.js";
export { broadcastShader, concatPartShader, sliceShader, transposeShader } from "./shape.js";
export { softmaxShader } from "./softmax.js";
