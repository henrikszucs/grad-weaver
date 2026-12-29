// Compute shaders of the "webgpu" backend for the ops that are not element-wise, which the
// "vulkan" backend builds too (its Shader through shaderFor()). Each function builds the WGSL
// source for one node with concrete shapes, and the grid of workgroups to run it with; `target`
// is { f16, maxWorkgroups, parallelWorkgroups, splitWorkgroups, largestBlock, largestSplitBlock,
// shuffles, subgroupSize, sharedPerBlock } of the device (the workgroups a product's sums are split
// for, `parallelWorkgroups` where it has none; the largest block of a product's results an
// invocation takes, 4 where it has none: tiled.js, and in a split product's passes, `largestBlock`
// where it has none: products.js; whether its subgroups shuffle, their size and
// the bytes of a workgroup's memory, which attention by tiles needs: attention-tiles.js).
// `matmul` and the convolutions (as products, conv-tiled.js) work in tiles in workgroup memory;
// the others are memory-bound and kept simple, and conv.js keeps the convolutions' first, direct
// shaders. Narrow dtypes are read into the type they are calculated in, summed there, and rounded
// once at the end, as on the host. The convolutions' kernels can be finished by the element-wise
// work that alone reads their result (finish.js).

export { addAlongShader, takeAlongShader } from "./along.js";
export { argSortPasses } from "./sort.js";
export { conv2dKernelGradientTiledPasses, convSplitPasses, convSplitPays, convTiledShader } from "./conv-tiled.js";
export { convPhasesPasses, convPhasesTake } from "./conv-phases.js";
export { logSumExpRowsShader, logSumExpSharedPays, logSumExpSharedShader } from "./logsumexp.js";
export { attentionPasses } from "./attention.js";
export { attentionGradPasses } from "./attention-grad.js";
export { attentionGradTilesPasses, attentionGradTilesTake } from "./attention-grad-tiles.js";
export { attentionTilesPasses, attentionTilesTake } from "./attention-tiles.js";
export { conv2dKernelGradientShader, conv2dShader, conv2dTransposeShader } from "./conv.js";
export { depthwiseConvShader, depthwiseConvTakes } from "./depthwise-conv.js";
export { depthwiseKernelGradientPasses, depthwiseTakes } from "./depthwise.js";
export { finishOf } from "./finish.js";
export { classValueShader, gatherRowsShader, scatterAddListedPasses, scatterAddListsPay, scatterAddShader } from "./gather.js";
export { matmulFewRows, matmulRowsShader, matmulShader, matmulSplitPasses, matmulSplitPays } from "./matmul.js";
export { reduceMaxGradShader } from "./max-grad.js";
export { normalizeGradPasses, normalizePasses, variancePasses } from "./normalize.js";
export { indexAddListedPasses, indexAddListsPay, indexAddShader, indexMaxListedPasses, indexMaxShader, indexSelectShader } from "./pick.js";
export { maxPoolGradPasses, maxPoolShader } from "./pool.js";
export { randomUniformShader } from "./random.js";
export { reduceSplitPasses, splitPays } from "./reduce-split.js";
export { recurrentCost, recurrentPasses } from "./recurrent.js";
export { recurrentGradPasses } from "./recurrent-grad.js";
export { reducePasses } from "./reduce.js";
export { resampleShader } from "./resample.js";
export { argMaxPasses, cumulativeSumPasses } from "./scan.js";
export { broadcastShader, concatPasses, sliceShader, transposeShader } from "./shape.js";
export { softmaxRowsPasses, softmaxSharedPays, softmaxSharedShader } from "./softmax.js";
