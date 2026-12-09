// The kernels of the "webgpu" backend, registered when this module loads: the generator of fused
// element-wise groups, then a kernel for each op that the backend runs. Their shaders are built
// in shaders/ and wgsl/; the kinds of kernel are in helpers.js. The ops must exist before kernels
// can be registered for them, hence the import of their definitions.

import { normalizeAxis } from "../../../core/graph/shape.js";
import "../../../ops/definitions/index.js";
import { registerGenerator, registerKernel } from "../../kernels.js";
import { computeDTypeOf, supports } from "../dtypes/index.js";
import { argMaxShader, attentionGradShader, attentionShader, broadcastShader, concatPartShader, conv2dKernelGradientShader, conv2dKernelGradientTiledShader, conv2dShader, conv2dTransposeShader, convSplitPays, convSplitShader, convTiledShader, cumulativeSumShader, gatherRowsShader, indexAddShader, indexSelectShader, matmulShader, matmulSplitPays, matmulSplitShader, normalizeGradShader, normalizeShader, randomUniformShader, reduceMaxGradShader, reduceShader, reduceSplitShader, resampleShader, scatterAddShader, sliceShader, softmaxShader, splitPays, transposeShader, varianceShader } from "../shaders/index.js";
import { canEmit, elementwiseOps, elementwiseShader } from "../wgsl/index.js";
import { emitElementwise, passesKernel, shaderKernel } from "./helpers.js";

registerGenerator("webgpu", {
    // WGSL is compiled by the device, so no content security policy stands in the way.
    "canGenerate": () => true,
    canEmit,
    "emit": emitElementwise,
    "computeDType": computeDTypeOf
});

// Every element-wise op the emitter knows also has a kernel of its own: a group of one. (One
// that had none would run on the host: placement needs a kernel that runs it alone.)
for (const op of elementwiseOps()) {
    registerKernel({
        "name": `webgpu.${op}.generated`,
        ...shaderKernel(op, (node, target) => {
            // The node as a program of one instruction, so that the emitter can read it.
            const values = [...node.inputs, node.output];
            const group = { "members": [{ op, "inputs": node.inputs.map((_, index) => index), "output": node.inputs.length, "attrs": node.attrs }], "inputs": node.inputs.map((_, index) => index), "outputs": [node.inputs.length] };
            return elementwiseShader(group, values, values.map((value) => value.shape), target);
        })
    });
}

registerKernel({ "name": "webgpu.matmul.tiled", ...shaderKernel("matmul", matmulShader) });
registerKernel({ "name": "webgpu.reduceSum.generated", ...shaderKernel("reduceSum", reduceShader) });
registerKernel({ "name": "webgpu.reduceMean.generated", ...shaderKernel("reduceMean", reduceShader) });
registerKernel({ "name": "webgpu.reduceMax.generated", ...shaderKernel("reduceMax", reduceShader) });
registerKernel({ "name": "webgpu.argMax.rows", ...shaderKernel("argMax", argMaxShader) });
registerKernel({ "name": "webgpu.cumulativeSum.rows", ...shaderKernel("cumulativeSum", cumulativeSumShader) });
// resample: a table of taps, which the plan puts on the GPU once (shaders/resample.js).
registerKernel({ "name": "webgpu.resample.taps", ...shaderKernel("resample", resampleShader) });
// The convolutions as tiled products (shaders/conv-tiled.js) or directly (shaders/conv.js), the
// faster preferred by cost (tests/bench/kernels.mjs measures them): as products, up to 3 times
// faster forward and up to 200 times for the gradients of wide layers; directly only the gradient
// with respect to an image of fewer than 8 channels, whose tiles would be mostly padding. Both
// stay, to compare with (compile.kernels) and for the tests. The products are of one group: a
// grouped convolution runs directly.
const FEW_CHANNELS = 8;
const oneGroup = (node) => node.attrs.groups === 1;
registerKernel({ "name": "webgpu.conv2d.tiled", ...shaderKernel("conv2d", convTiledShader), "supports": oneGroup, "cost": () => 0.5 });
registerKernel({
    "name": "webgpu.conv2dTranspose.tiled",
    ...shaderKernel("conv2dTranspose", convTiledShader),
    "supports": oneGroup,
    "cost": (node) => (node.output.shape[3] < FEW_CHANNELS ? 2 : 0.5)
});
registerKernel({
    "name": "webgpu.conv2dKernelGradient.tiled",
    ...passesKernel("conv2dKernelGradient", conv2dKernelGradientTiledShader, { "cost": () => 0.5 }),
    "supports": oneGroup
});
// A wide layer's sums, split into chunks that run side by side (split-product.js), where that
// pays (convSplitPays()): before the tiled kernels.
const convSplitCost = (node, device) => (convSplitPays(node, device.target) ? 0.25 : 2);
registerKernel({ "name": "webgpu.conv2d.split", ...passesKernel("conv2d", convSplitShader, { "cost": convSplitCost }), "supports": oneGroup });
registerKernel({
    "name": "webgpu.conv2dTranspose.split",
    ...passesKernel("conv2dTranspose", convSplitShader, { "cost": (node, device) => (node.output.shape[3] < FEW_CHANNELS ? 2 : convSplitCost(node, device)) }),
    "supports": oneGroup
});
registerKernel({ "name": "webgpu.conv2d.direct", ...shaderKernel("conv2d", conv2dShader) });
registerKernel({ "name": "webgpu.conv2dTranspose.direct", ...shaderKernel("conv2dTranspose", conv2dTransposeShader) });
registerKernel({ "name": "webgpu.conv2dKernelGradient.direct", ...shaderKernel("conv2dKernelGradient", conv2dKernelGradientShader) });
registerKernel({ "name": "webgpu.transpose.generated", ...shaderKernel("transpose", transposeShader) });
registerKernel({ "name": "webgpu.broadcastTo.generated", ...shaderKernel("broadcastTo", broadcastShader) });
registerKernel({ "name": "webgpu.gather.rows", ...shaderKernel("gather", gatherRowsShader) });
registerKernel({ "name": "webgpu.scatterAdd.direct", ...shaderKernel("scatterAdd", scatterAddShader) });
registerKernel({ "name": "webgpu.indexSelect.direct", ...shaderKernel("indexSelect", indexSelectShader) });
registerKernel({ "name": "webgpu.indexAdd.direct", ...shaderKernel("indexAdd", indexAddShader) });
registerKernel({ "name": "webgpu.slice.copy", ...shaderKernel("slice", sliceShader) });
registerKernel({ "name": "webgpu.randomUniform.philox", ...shaderKernel("randomUniform", randomUniformShader) });

// A dispatch per input, each copying the input into its place in the result.
registerKernel({
    "name": "webgpu.concat.copy",
    ...passesKernel("concat", (node, target) => {
        const along = normalizeAxis(node.attrs.axis, node.output.shape.length);
        let offset = 0;
        const passes = node.inputs.map((input, index) => {
            const part = concatPartShader(input, node.output, along, offset, target);
            offset += input.shape[along];
            return { ...part, "inputs": [index] };
        });
        return { passes, "scratch": 0 };
    })
});

// Composite ops: float32 only. Other dtypes are lowered to their decompositions.
registerKernel({ "name": "webgpu.softmax.rows", ...shaderKernel("softmax", softmaxShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.logSoftmax.rows", ...shaderKernel("logSoftmax", softmaxShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.variance.groups", ...passesKernel("variance", varianceShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.normalize.groups", ...passesKernel("normalize", normalizeShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.normalizeGrad.groups", ...passesKernel("normalizeGrad", normalizeGradShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.reduceMaxGrad.groups", ...shaderKernel("reduceMaxGrad", reduceMaxGradShader), "dtypes": ["float32"] });

// Reductions with few results of long sums: split into chunks (see shaders/reduce-split.js).
// Chosen over the generated reductions by cost where that pays.
for (const op of ["reduceSum", "reduceMean", "reduceMax"]) {
    registerKernel({
        "name": `webgpu.${op}.split`,
        ...passesKernel(op, reduceSplitShader, { "cost": (node) => (splitPays(node) ? 0.5 : 2) })
    });
}

// A Dense or Conv2D layer as one op (ops/rewrites.js): the product with the bias and the
// activation applied as each result is stored. float32 only; elsewhere no rewrite happens.
registerKernel({ "name": "webgpu.dense.tiled", ...shaderKernel("dense", matmulShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.conv2dBias.tiled", ...shaderKernel("conv2dBias", convTiledShader), "dtypes": ["float32"], "supports": oneGroup, "cost": () => 0.5 });
registerKernel({ "name": "webgpu.conv2dBias.direct", ...shaderKernel("conv2dBias", conv2dShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.conv2dBias.split", ...passesKernel("conv2dBias", convSplitShader, { "cost": convSplitCost }), "dtypes": ["float32"], "supports": oneGroup });

// The product of two quantized matrices: the tiled matmul on int32 sums of the codes, rescaled.
registerKernel({ "name": "webgpu.quantizedMatmul.tiled", ...shaderKernel("quantizedMatmul", matmulShader), "dtypes": ["float32"] });

// Products of few tiles with long sums, split into chunks that run side by side (shaders/
// split-product.js): chosen over the tiled kernels by cost where that pays.
const splitCost = (node, device) => (matmulSplitPays(node, device.target) ? 0.5 : 2);
registerKernel({ "name": "webgpu.matmul.split", ...passesKernel("matmul", matmulSplitShader, { "cost": splitCost }) });
registerKernel({ "name": "webgpu.dense.split", ...passesKernel("dense", matmulSplitShader, { "cost": splitCost }), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.quantizedMatmul.split", ...passesKernel("quantizedMatmul", matmulSplitShader, { "cost": splitCost }), "dtypes": ["float32"] });

// attention and its gradient (shaders/attention.js, attention-grad.js), without dropout and with
// (attentionDropout: shaders/attention-dropout.js): float32, where the ops' kernelInputs allow;
// elsewhere they are lowered. Not every pass reads all inputs, and the first pass of a gradient
// writes only statistics (and the dropout's bits) to scratch memory, not the result.
registerKernel({ "name": "webgpu.attention.rows", ...passesKernel("attention", attentionShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.attentionGrad.rows", ...passesKernel("attentionGrad", attentionGradShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.attentionDropout.rows", ...passesKernel("attentionDropout", attentionShader), "dtypes": ["float32"] });
registerKernel({ "name": "webgpu.attentionDropoutGrad.rows", ...passesKernel("attentionDropoutGrad", attentionGradShader), "dtypes": ["float32"] });

// A product of transposes, read as they are (matmulTransposed, which ops/rewrites.js puts where a
// transpose feeds a matmul): in the dtypes that matmul runs in on the device.
const matmulDTypes = (dtype) => supports("matmul", dtype);
registerKernel({ "name": "webgpu.matmulTransposed.tiled", ...shaderKernel("matmulTransposed", matmulShader), "dtypes": matmulDTypes });
registerKernel({ "name": "webgpu.matmulTransposed.split", ...passesKernel("matmulTransposed", matmulSplitShader, { "dtypes": matmulDTypes, "cost": splitCost }) });
