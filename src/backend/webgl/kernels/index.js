// The kernels of the "webgl2" and "webgl" backends, registered when this module loads, the same for
// both (their shaders are written for either dialect) but for the dtypes each holds (dtypes.js):
// the generator of fused element-wise groups, then a kernel for each op that the backends run.
// Composite ops without a kernel here are lowered to their decompositions; ops with values a
// device does not hold run on the host. The ops must exist before kernels can be registered for
// them, hence the import of their definitions.

import "../../../ops/definitions/index.js";
import { rowsCost } from "../../../ops/definitions/composite/attention.js";
import { groupOfOne } from "../../gpu/elementwise.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { computeDTypeOf } from "../dtypes.js";
import { canEmit, elementwiseOps, elementwiseShaders } from "../glsl/index.js";
import { addAlongShader, argMaxShader, argSortPasses, attentionGradPasses, attentionPasses, blockedConvPays, blockedGradientPays, blockedProductPays, broadcastShader, concatPasses, conv2dKernelGradientBlockedPasses, conv2dKernelGradientPackedPasses, conv2dBlockedPasses, conv2dKernelGradientShader, conv2dKernelGradientSplitPasses, conv2dPackedPasses, conv2dShader, conv2dTransposeBlockedPasses, conv2dTransposePackedPasses, conv2dTransposeShader, cumulativeSumShader, gatherShader, indexAddShader, indexMaxShader, indexSelectShader, logSumExpPasses, matmulBlockedPasses, matmulPackedPasses, matmulPackedPays, matmulShader, normalizeGradPasses, normalizeGradSplitPasses, normalizePasses, normalizeSplitPasses, normalizeSplitPays, packedGradientPays, packedPays, randomUniformShader, reduceMaxGradPasses, reduceShader, reduceSplitPasses, reduceSplitPays, resampleShader, scatterAddShader, sliceShader, softmaxPasses, takeAlongShader, splitPays, transposeShader, variancePasses, varianceSplitPasses } from "../shaders/index.js";
import { emitElementwise, passesKernel, shaderKernel, VERSIONS } from "./helpers.js";

// Where a kernel's texels hold four values (the packed kernels': not bytes, which hold one), and
// where its draws write four textures at once too (the blocked kernels').
const packedTexels = (node, device) => device.target?.texels !== "bytes";
const fourOutputs = (node, device) => packedTexels(node, device) && (device.target?.maxDrawBuffers ?? 1) >= 4;
// The packed and blocked convolutions are of one group: a grouped one runs directly.
const packedConvolution = (node, device) => packedTexels(node, device) && node.attrs.groups === 1;
const blockedConvolution = (node, device) => fourOutputs(node, device) && node.attrs.groups === 1;

// Each op with a shader of its own, and the shader. A product of transposes (matmulTransposed,
// which ops/rewrites.js puts where a transpose feeds a matmul) reads its inputs through them.
const SHADERS = {
    "matmul": matmulShader,
    "matmulTransposed": matmulShader,
    "reduceSum": reduceShader,
    "reduceMean": reduceShader,
    "reduceMax": reduceShader,
    "argMax": argMaxShader,
    "cumulativeSum": cumulativeSumShader,
    "transpose": transposeShader,
    "broadcastTo": broadcastShader,
    "slice": sliceShader,
    "conv2d": conv2dShader,
    "conv2dTranspose": conv2dTransposeShader,
    "conv2dKernelGradient": conv2dKernelGradientShader,
    "gather": gatherShader,
    "scatterAdd": scatterAddShader,
    "indexSelect": indexSelectShader,
    "indexAdd": indexAddShader,
    "indexMax": indexMaxShader,
    "takeAlong": takeAlongShader,
    "addAlong": addAlongShader,
    // Its table of taps is a constant, which the plan writes to a texture once.
    "resample": resampleShader
};

// Composite ops with kernels of their own (drawn in passes, shaders/softmax.js, normalize.js and
// max-grad.js), for float32: other dtypes are lowered to their decompositions.
const COMPOSITE = {
    "softmax": ["rows", softmaxPasses],
    "logSoftmax": ["rows", softmaxPasses],
    "variance": ["groups", variancePasses],
    "normalize": ["groups", normalizePasses],
    "normalizeGrad": ["groups", normalizeGradPasses],
    "reduceMaxGrad": ["groups", reduceMaxGradPasses],
    "logSumExp": ["groups", logSumExpPasses]
};

for (const [backend, version] of Object.entries(VERSIONS)) {
    registerGenerator(backend, {
        // GLSL is compiled by the browser, so no content security policy stands in the way.
        "canGenerate": () => true,
        "canEmit": (instruction, program) => canEmit(instruction, program, version),
        "emit": emitElementwise,
        "computeDType": (dtype) => computeDTypeOf(dtype, version)
    });
    // Every element-wise op the emitter knows also has a kernel of its own: a group of one. (One
    // that had none would run on the host: placement needs a kernel that runs it alone.)
    for (const op of elementwiseOps()) {
        registerKernel({
            "name": `${backend}.${op}.generated`,
            ...shaderKernel(backend, op, (node, target) => {
                const { group, values, shapes } = groupOfOne(op, node);
                return elementwiseShaders(group, values, shapes, target).shaders[0].source;
            })
        });
    }
    for (const [op, shader] of Object.entries(SHADERS)) {
        registerKernel({ "name": `${backend}.${op}.direct`, ...shaderKernel(backend, op, shader) });
    }
    // concat in passes of as many inputs as a draw reads (shaders/shape.js).
    registerKernel({ "name": `${backend}.concat.direct`, ...passesKernel(backend, "concat", concatPasses) });
    // A bitonic network, a draw per stage (shaders/sort.js).
    registerKernel({ "name": `${backend}.argSort.bitonic`, ...passesKernel(backend, "argSort", argSortPasses) });
    for (const [op, [kind, build]] of Object.entries(COMPOSITE)) {
        registerKernel({ "name": `${backend}.${op}.${kind}`, ...passesKernel(backend, op, build, { "dtypes": ["float32"] }) });
    }
    // A convolution's kernel gradient of few elements over many positions, split into chunks
    // (shaders/kernel-gradient.js): chosen over the direct kernel by cost where that pays.
    registerKernel({
        "name": `${backend}.conv2dKernelGradient.split`,
        ...passesKernel(backend, "conv2dKernelGradient", conv2dKernelGradientSplitPasses, { "dtypes": ["float32"], "cost": (node) => (splitPays(node) ? 0.5 : 2) })
    });
    // The convolutions with four values per texel (shaders/conv-packed.js), where their sums run over
    // enough channels: chosen over the direct kernels by cost.
    const packedCost = (node, device) => (packedPays(node, device) ? 0.5 : 2);
    for (const [op, build] of [["conv2d", conv2dPackedPasses], ["conv2dBias", conv2dPackedPasses], ["conv2dTranspose", conv2dTransposePackedPasses]]) {
        registerKernel({ "name": `${backend}.${op}.packed`, ...passesKernel(backend, op, build, { "dtypes": ["float32"], "cost": packedCost, "supports": packedConvolution }) });
    }
    // And in blocks of 4 positions x 4 output channels a pixel (shaders/conv-blocked.js), where a
    // draw writes four textures.
    const blockedCost = (node, device) => (blockedConvPays(node, device) ? 0.4 : 2);
    for (const [op, build] of [["conv2d", conv2dBlockedPasses], ["conv2dBias", conv2dBlockedPasses], ["conv2dTranspose", conv2dTransposeBlockedPasses]]) {
        registerKernel({ "name": `${backend}.${op}.blocked`, ...passesKernel(backend, op, build, { "dtypes": ["float32"], "cost": blockedCost, "supports": blockedConvolution }) });
    }
    // The kernel gradient the same way, with chunks (shaders/kernel-gradient-packed.js): chosen
    // over both kernels above where it pays.
    registerKernel({
        "name": `${backend}.conv2dKernelGradient.packed`,
        ...passesKernel(backend, "conv2dKernelGradient", conv2dKernelGradientPackedPasses, { "dtypes": ["float32"], "cost": (node, device) => (packedGradientPays(node, device) ? 0.25 : 2), "supports": packedConvolution })
    });
    // And in blocks of 4 x 4 elements a pixel, for images of 4 channels or more
    // (shaders/kernel-gradient-blocked.js), where a draw writes four textures.
    registerKernel({
        "name": `${backend}.conv2dKernelGradient.blocked`,
        ...passesKernel(backend, "conv2dKernelGradient", conv2dKernelGradientBlockedPasses, { "dtypes": ["float32"], "cost": (node, device) => (blockedGradientPays(node, device) ? 0.2 : 2), "supports": blockedConvolution })
    });
    // Reductions of few long sums, split into chunks (shaders/reduce-split.js), the same way.
    for (const op of ["reduceSum", "reduceMean", "reduceMax"]) {
        registerKernel({ "name": `${backend}.${op}.split`, ...passesKernel(backend, op, reduceSplitPasses, { "dtypes": ["float32"], "cost": (node) => (reduceSplitPays(node) ? 0.5 : 2) }) });
    }
    // And the statistics of a normalization of few long groups (a BatchNormalization's channels;
    // shaders/normalize-split.js).
    for (const [op, build] of [["variance", varianceSplitPasses], ["normalize", normalizeSplitPasses], ["normalizeGrad", normalizeGradSplitPasses]]) {
        registerKernel({ "name": `${backend}.${op}.split`, ...passesKernel(backend, op, build, { "dtypes": ["float32"], "cost": (node) => (normalizeSplitPays(node) ? 0.5 : 2) }) });
    }
    // A Dense or Conv2D layer as one op (ops/rewrites.js): the product with the bias and the
    // activation applied as each result is drawn. float32 only; elsewhere no rewrite happens.
    registerKernel({ "name": `${backend}.dense.direct`, ...shaderKernel(backend, "dense", matmulShader, { "dtypes": ["float32"] }) });
    // The products with four values per texel, split into chunks where their results are few
    // (shaders/products-packed.js): chosen over the direct kernels by cost where packing pays.
    const productCost = (node, device) => (matmulPackedPays(node, device) ? 0.5 : 2);
    for (const op of ["matmul", "dense", "matmulTransposed"]) {
        registerKernel({ "name": `${backend}.${op}.packed`, ...passesKernel(backend, op, matmulPackedPasses, { "dtypes": ["float32"], "cost": productCost, "supports": packedTexels }) });
    }
    // And in blocks of 4 rows x 4 columns a pixel (shaders/products-blocked.js), where a draw
    // writes four textures.
    const blockedProductCost = (node, device) => (blockedProductPays(node, device) ? 0.4 : 2);
    for (const op of ["matmul", "dense", "matmulTransposed"]) {
        registerKernel({ "name": `${backend}.${op}.blocked`, ...passesKernel(backend, op, matmulBlockedPasses, { "dtypes": ["float32"], "cost": blockedProductCost, "supports": fourOutputs }) });
    }
    registerKernel({ "name": `${backend}.conv2dBias.direct`, ...shaderKernel(backend, "conv2dBias", conv2dShader, { "dtypes": ["float32"] }) });
}

// Attention and its gradient as one op each, after FlashAttention (shaders/attention.js and
// attention-grad.js), on WebGL 2; lowered where their decomposition runs faster (rowsCost()).
registerKernel({ "name": "webgl2.attention.rows", ...passesKernel("webgl2", "attention", attentionPasses, { "dtypes": ["float32"], "cost": rowsCost }) });
registerKernel({ "name": "webgl2.attentionGrad.rows", ...passesKernel("webgl2", "attentionGrad", attentionGradPasses, { "dtypes": ["float32"], "cost": rowsCost }) });

// Philox needs 32-bit integers, and its step is a uint32, which "webgl" holds on the host.
registerKernel({ "name": "webgl2.randomUniform.philox", ...shaderKernel("webgl2", "randomUniform", randomUniformShader) });
