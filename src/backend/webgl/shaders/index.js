// The fragment shaders of the WebGL backends for the ops that are not element-wise, each written
// once for GLSL ES 3.00 and 1.00 (see glsl/dialect.js). Each function builds the source for one
// node with concrete shapes; `target` is { version, texels, maxTextureSize, maxDrawBuffers } of the
// device. The device's own shaders (copies.js, pixels.js with sampling.js) are imported by path
// from device/.

export { addAlongShader, takeAlongShader } from "./along.js";
export { argSortPasses } from "./sort.js";
export { attentionPasses } from "./attention.js";
export { attentionGradPasses } from "./attention-grad.js";
export { conv2dShader, conv2dTransposeShader } from "./conv.js";
export { blockedConvPays, conv2dBlockedPasses, conv2dTransposeBlockedPasses } from "./conv-blocked.js";
export { conv2dPackedPasses, conv2dTransposePackedPasses, packedPays } from "./conv-packed.js";
export { gatherShader, scatterAddShader } from "./gather.js";
export { conv2dKernelGradientShader, conv2dKernelGradientSplitPasses, splitPays } from "./kernel-gradient.js";
export { conv2dKernelGradientPackedPasses, packedGradientPays } from "./kernel-gradient-packed.js";
export { blockedGradientPays, conv2dKernelGradientBlockedPasses } from "./kernel-gradient-blocked.js";
export { reduceMaxGradPasses } from "./max-grad.js";
export { normalizeGradPasses, normalizePasses, variancePasses } from "./normalize.js";
export { normalizeGradSplitPasses, normalizeSplitPasses, normalizeSplitPays, varianceSplitPasses } from "./normalize-split.js";
export { indexAddShader, indexMaxShader, indexSelectShader } from "./pick.js";
export { matmulShader } from "./products.js";
export { matmulPackedPasses, matmulPackedPays } from "./products-packed.js";
export { blockedProductPays, matmulBlockedPasses } from "./products-blocked.js";
export { randomUniformShader } from "./random.js";
export { reduceShader } from "./reduce.js";
export { reduceSplitPasses, reduceSplitPays } from "./reduce-split.js";
export { resampleShader } from "./resample.js";
export { argMaxShader, cumulativeSumShader } from "./scan.js";
export { broadcastShader, concatPasses, sliceShader, transposeShader } from "./shape.js";
export { logSumExpPasses } from "./logsumexp.js";
export { softmaxPasses } from "./softmax.js";
