// Compute shaders of the "webgpu" backend for the ops that are not element-wise. Each function
// builds the WGSL source for one node with concrete shapes, and the grid of workgroups to run it
// with; `target` is { f16, maxWorkgroups, parallelWorkgroups } of the device. `matmul` and the
// convolutions (as products, conv-tiled.js) work in tiles in workgroup memory; the others are
// memory-bound and kept simple, and conv.js keeps the convolutions' first, direct shaders. Narrow
// dtypes are read into the type they are calculated in, summed there, and rounded once at the
// end, as on the host.

export { conv2dKernelGradientTiledShader, convSplitPays, convSplitShader, convTiledShader } from "./conv-tiled.js";
export { attentionShader } from "./attention.js";
export { attentionGradShader } from "./attention-grad.js";
export { conv2dKernelGradientShader, conv2dShader, conv2dTransposeShader } from "./conv.js";
export { gatherRowsShader, scatterAddShader } from "./gather.js";
export { matmulShader, matmulSplitPays, matmulSplitShader } from "./matmul.js";
export { reduceMaxGradShader } from "./max-grad.js";
export { normalizeGradShader, normalizeShader, varianceShader } from "./normalize.js";
export { indexAddShader, indexSelectShader } from "./pick.js";
export { randomUniformShader } from "./random.js";
export { reduceSplitShader, splitPays } from "./reduce-split.js";
export { reduceShader } from "./reduce.js";
export { resampleShader } from "./resample.js";
export { argMaxShader, cumulativeSumShader } from "./scan.js";
export { broadcastShader, concatPartShader, sliceShader, transposeShader } from "./shape.js";
export { softmaxShader } from "./softmax.js";
