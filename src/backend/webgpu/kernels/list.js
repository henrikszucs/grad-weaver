// The kernels of the ops that are not element-wise, as the GPU backends that write WGSL register
// them: the "webgpu" backend (index.js), and the "vulkan" one, which compiles the same shaders
// (backend/vulkan/kernels/). shaderKernels() gives them for a backend, made with its helpers:
// passesKernel(op, build, options) and shaderKernel(op, shader, options), as helpers.js's are,
// and its name before theirs ("webgpu.matmul.tiled"). Their order is the order of registration.

import { rowsCost } from "../../../ops/definitions/composite/attention.js";
import { addAlongShader, argMaxPasses, argSortPasses, attentionGradPasses, attentionGradTilesPasses, attentionGradTilesTake, attentionPasses, attentionTilesPasses, attentionTilesTake, broadcastShader, classValueShader, concatPasses, conv2dKernelGradientShader, conv2dKernelGradientTiledPasses, conv2dShader, conv2dTransposeShader, convPhasesPasses, convPhasesTake, convSplitPasses, convSplitPays, convTiledShader, cumulativeSumPasses, depthwiseConvShader, depthwiseConvTakes, depthwiseKernelGradientPasses, depthwiseTakes, gatherRowsShader, indexAddListedPasses, indexAddListsPay, indexAddShader, indexMaxListedPasses, indexMaxShader, indexSelectShader, logSumExpRowsShader, logSumExpSharedPays, logSumExpSharedShader, matmulFewRows, matmulRowsShader, matmulShader, matmulSplitPasses, matmulSplitPays, maxPoolGradPasses, maxPoolShader, normalizeGradPasses, normalizePasses, randomUniformShader, recurrentCost, recurrentGradPasses, recurrentPasses, reduceMaxGradShader, reducePasses, reduceSplitPasses, resampleShader, scatterAddListedPasses, scatterAddListsPay, scatterAddShader, sliceShader, softmaxRowsPasses, softmaxSharedPays, softmaxSharedShader, splitPays, takeAlongShader, transposeShader, variancePasses } from "../shaders/index.js";

// reduceWidened (ops/definitions/composite/reduce.js) as the reduction it widens, whose passes read
// x in its own dtype: variance's groups, or the split or the generated sum.
const WIDENED = { "sum": "reduceSum", "mean": "reduceMean", "variance": "variance" };
function widenedPasses(node, target) {
    const reduction = { ...node, "op": WIDENED[node.attrs.reduction] };
    if (reduction.op === "variance") {
        return variancePasses(reduction, target);
    }
    return splitPays(reduction) ? reduceSplitPasses(reduction, target) : reducePasses(reduction, target);
}

/** The kernels of the shaders of ../shaders/ for `backend`, made with its kernel helpers. */
export function shaderKernels({ backend, passesKernel, shaderKernel }) {
    const kernels = [];
    const add = (kernel) => kernels.push(kernel);

    add({ "name": `${backend}.matmul.tiled`, ...shaderKernel("matmul", matmulShader) });
    add({ "name": `${backend}.reduceSum.generated`, ...passesKernel("reduceSum", reducePasses) });
    add({ "name": `${backend}.reduceMean.generated`, ...passesKernel("reduceMean", reducePasses) });
    add({ "name": `${backend}.reduceMax.generated`, ...passesKernel("reduceMax", reducePasses) });
    add({ "name": `${backend}.argMax.rows`, ...passesKernel("argMax", argMaxPasses) });
    add({ "name": `${backend}.cumulativeSum.rows`, ...passesKernel("cumulativeSum", cumulativeSumPasses) });
    // A bitonic network over each row's positions, in workgroup memory and passes (shaders/sort.js).
    add({ "name": `${backend}.argSort.bitonic`, ...passesKernel("argSort", argSortPasses) });
    // resample: a table of taps, which the plan puts on the GPU once (shaders/resample.js).
    add({ "name": `${backend}.resample.taps`, ...shaderKernel("resample", resampleShader) });
    // The convolutions as tiled products (shaders/conv-tiled.js) or directly (shaders/conv.js), the
    // faster preferred by cost (tests/bench/kernels/kernels.mjs measures them): as products, up to 3 times
    // faster forward and up to 200 times for the gradients of wide layers; directly only the gradient
    // with respect to an image of fewer than 8 channels, whose tiles would be mostly padding. Both
    // stay, to compare with (compile.kernels) and for the tests. The products are of one group: a
    // grouped convolution runs directly.
    const FEW_CHANNELS = 8;
    const oneGroup = (node) => node.attrs.groups === 1;
    add({ "name": `${backend}.conv2d.tiled`, ...shaderKernel("conv2d", convTiledShader), "supports": oneGroup, "cost": () => 0.5 });
    add({
        "name": `${backend}.conv2dTranspose.tiled`,
        ...shaderKernel("conv2dTranspose", convTiledShader),
        "supports": oneGroup,
        "cost": (node) => (node.output.shape[3] < FEW_CHANNELS ? 2 : 0.5)
    });
    add({
        "name": `${backend}.conv2dKernelGradient.tiled`,
        ...passesKernel("conv2dKernelGradient", conv2dKernelGradientTiledPasses, { "cost": () => 0.5 }),
        "supports": oneGroup
    });
    // A wide layer's sums, split into chunks that run side by side (split-product.js), where that
    // pays (convSplitPays()): before the tiled kernels.
    const convSplitCost = (node, device) => (convSplitPays(node, device.target) ? 0.25 : 2);
    add({ "name": `${backend}.conv2d.split`, ...passesKernel("conv2d", convSplitPasses, { "cost": convSplitCost }), "supports": oneGroup });
    add({
        "name": `${backend}.conv2dTranspose.split`,
        ...passesKernel("conv2dTranspose", convSplitPasses, { "cost": (node, device) => (node.output.shape[3] < FEW_CHANNELS ? 2 : convSplitCost(node, device)) }),
        "supports": oneGroup
    });
    // The transpose of a strided convolution as a product a phase of its result, each with its own
    // taps (shaders/conv-phases.js), where the others read every tap and find mostly zeros: before
    // the tiled and split kernels.
    add({
        "name": `${backend}.conv2dTranspose.phases`,
        ...passesKernel("conv2dTranspose", convPhasesPasses, { "cost": (node) => (node.output.shape[3] < FEW_CHANNELS ? 2 : 0.2) }),
        "supports": convPhasesTake
    });
    // A depthwise convolution (each group one input channel), and its transpose at a stride of 1:
    // an invocation a channel and a run of positions along a row (shaders/depthwise-conv.js).
    add({ "name": `${backend}.conv2d.depthwise`, ...shaderKernel("conv2d", depthwiseConvShader), "supports": depthwiseConvTakes, "cost": () => 0.5 });
    add({ "name": `${backend}.conv2dTranspose.depthwise`, ...shaderKernel("conv2dTranspose", depthwiseConvShader), "supports": depthwiseConvTakes, "cost": () => 0.5 });
    add({ "name": `${backend}.conv2d.direct`, ...shaderKernel("conv2d", conv2dShader) });
    add({ "name": `${backend}.conv2dTranspose.direct`, ...shaderKernel("conv2dTranspose", conv2dTransposeShader) });
    // A depthwise convolution's kernel gradient: partial sums of every tap over chunks of the
    // positions, then added up (shaders/depthwise.js); a grouped one of more channels a group directly.
    add({
        "name": `${backend}.conv2dKernelGradient.depthwise`,
        ...passesKernel("conv2dKernelGradient", depthwiseKernelGradientPasses, { "cost": () => 0.5 }),
        "supports": depthwiseTakes
    });
    add({ "name": `${backend}.conv2dKernelGradient.direct`, ...shaderKernel("conv2dKernelGradient", conv2dKernelGradientShader) });
    add({ "name": `${backend}.transpose.generated`, ...shaderKernel("transpose", transposeShader) });
    add({ "name": `${backend}.broadcastTo.generated`, ...shaderKernel("broadcastTo", broadcastShader) });
    add({ "name": `${backend}.gather.rows`, ...shaderKernel("gather", gatherRowsShader) });
    // Float values, and integer targets (the op's kernelInputs); other dtypes run the decomposition.
    add({ "name": `${backend}.classValue.rows`, ...shaderKernel("classValue", classValueShader), "dtypes": ["float32", "float16", "bfloat16"] });
    add({ "name": `${backend}.scatterAdd.direct`, ...shaderKernel("scatterAdd", scatterAddShader) });
    // Along lists of each row's indices (shaders/gather.js): chosen by cost for all but small tables.
    add({ "name": `${backend}.scatterAdd.listed`, ...passesKernel("scatterAdd", scatterAddListedPasses, { "cost": (node) => (scatterAddListsPay(node) ? 0.5 : 2) }) });
    add({ "name": `${backend}.indexSelect.direct`, ...shaderKernel("indexSelect", indexSelectShader) });
    add({ "name": `${backend}.indexAdd.direct`, ...shaderKernel("indexAdd", indexAddShader) });
    // Along lists of each slice's indices (shaders/pick.js): chosen by cost for all but few indices.
    add({ "name": `${backend}.indexAdd.listed`, ...passesKernel("indexAdd", indexAddListedPasses, { "cost": (node) => (indexAddListsPay(node) ? 0.5 : 2) }) });
    // indexAdd's kernels, keeping the largest in place of the sum.
    add({ "name": `${backend}.indexMax.direct`, ...shaderKernel("indexMax", indexMaxShader) });
    add({ "name": `${backend}.indexMax.listed`, ...passesKernel("indexMax", indexMaxListedPasses, { "cost": (node) => (indexAddListsPay(node) ? 0.5 : 2) }) });
    // An invocation per result element, each with an index of its own (shaders/along.js).
    add({ "name": `${backend}.takeAlong.direct`, ...shaderKernel("takeAlong", takeAlongShader) });
    add({ "name": `${backend}.addAlong.direct`, ...shaderKernel("addAlong", addAlongShader) });
    add({ "name": `${backend}.slice.copy`, ...shaderKernel("slice", sliceShader) });
    add({ "name": `${backend}.randomUniform.philox`, ...shaderKernel("randomUniform", randomUniformShader) });

    // A dispatch per input, each copying the input into its place in the result.
    add({ "name": `${backend}.concat.copy`, ...passesKernel("concat", concatPasses) });

    // Composite ops: float32 only. Other dtypes are lowered to their decompositions.
    add({ "name": `${backend}.softmax.rows`, ...passesKernel("softmax", softmaxRowsPasses), "dtypes": ["float32"] });
    add({ "name": `${backend}.logSoftmax.rows`, ...passesKernel("logSoftmax", softmaxRowsPasses), "dtypes": ["float32"] });
    add({ "name": `${backend}.variance.groups`, ...passesKernel("variance", variancePasses), "dtypes": ["float32"] });
    add({ "name": `${backend}.reduceWidened.passes`, ...passesKernel("reduceWidened", widenedPasses), "dtypes": ["float32"] });
    add({ "name": `${backend}.normalize.groups`, ...passesKernel("normalize", normalizePasses), "dtypes": ["float32"] });
    add({ "name": `${backend}.normalizeGrad.groups`, ...passesKernel("normalizeGrad", normalizeGradPasses), "dtypes": ["float32"] });
    add({ "name": `${backend}.reduceMaxGrad.groups`, ...shaderKernel("reduceMaxGrad", reduceMaxGradShader), "dtypes": ["float32"] });
    // Max pooling and its gradient, in place of their windows' copies (shaders/pool.js).
    add({ "name": `${backend}.maxPool.windows`, ...shaderKernel("maxPool", maxPoolShader), "dtypes": ["float32"] });
    add({ "name": `${backend}.maxPoolGrad.windows`, ...passesKernel("maxPoolGrad", maxPoolGradPasses), "dtypes": ["float32"] });

    // Reductions with few results of long sums: split into chunks (see shaders/reduce-split.js).
    // Chosen over the generated reductions by cost where that pays.
    for (const op of ["reduceSum", "reduceMean", "reduceMax"]) {
        add({
            "name": `${backend}.${op}.split`,
            ...passesKernel(op, reduceSplitPasses, { "cost": (node) => (splitPays(node) ? 0.5 : 2) })
        });
    }

    // A Dense or Conv2D layer as one op (ops/rewrites.js): the product with the bias and the
    // activation applied as each result is stored. float32 only; elsewhere no rewrite happens.
    add({ "name": `${backend}.dense.tiled`, ...shaderKernel("dense", matmulShader), "dtypes": ["float32"] });
    add({ "name": `${backend}.conv2dBias.tiled`, ...shaderKernel("conv2dBias", convTiledShader), "dtypes": ["float32"], "supports": oneGroup, "cost": () => 0.5 });
    add({ "name": `${backend}.conv2dBias.direct`, ...shaderKernel("conv2dBias", conv2dShader), "dtypes": ["float32"] });
    add({ "name": `${backend}.conv2dBias.depthwise`, ...shaderKernel("conv2dBias", depthwiseConvShader), "dtypes": ["float32"], "supports": depthwiseConvTakes, "cost": () => 0.5 });
    add({ "name": `${backend}.conv2dBias.split`, ...passesKernel("conv2dBias", convSplitPasses, { "cost": convSplitCost }), "dtypes": ["float32"], "supports": oneGroup });

    // The product of two quantized matrices: the tiled matmul on int32 sums of the codes, rescaled.
    add({ "name": `${backend}.quantizedMatmul.tiled`, ...shaderKernel("quantizedMatmul", matmulShader), "dtypes": ["float32"] });

    // Products of few tiles with long sums, split into chunks that run side by side (shaders/
    // split-product.js): chosen over the tiled kernels by cost where that pays.
    const splitCost = (node, device) => (matmulSplitPays(node, device.target) ? 0.5 : 2);
    add({ "name": `${backend}.matmul.split`, ...passesKernel("matmul", matmulSplitPasses, { "cost": splitCost }) });
    add({ "name": `${backend}.dense.split`, ...passesKernel("dense", matmulSplitPasses, { "cost": splitCost }), "dtypes": ["float32"] });
    add({ "name": `${backend}.quantizedMatmul.split`, ...passesKernel("quantizedMatmul", matmulSplitPasses, { "cost": splitCost }), "dtypes": ["float32"] });

    // Products of few rows (at most 4 of A a product: a prediction of a few samples, a token of
    // generation) in a pass of their own (shaders/rows-product.js): chosen over the others by cost.
    const rowsKernel = (op, dtypes) => ({ "name": `${backend}.${op}.rows`, ...shaderKernel(op, matmulRowsShader, { "cost": () => 0.25 }), "supports": matmulFewRows, ...(dtypes ? { dtypes } : {}) });
    add(rowsKernel("matmul"));
    add(rowsKernel("dense", ["float32"]));
    add(rowsKernel("quantizedMatmul", ["float32"]));
    add(rowsKernel("matmulTransposed"));

    // The products of a quantized weight (ops/definitions/composite/dequantized.js): the tiled,
    // split and few-rows products with the weight's codes scaled as they are loaded, read packed where
    // the device holds them so (`packed`, the codes' position: executable/packed-reads.js).
    for (const op of ["dequantizedMatmul", "dequantizedDense"]) {
        const reads = { "dtypes": ["float32"], "packed": [1] };
        add({ "name": `${backend}.${op}.tiled`, ...shaderKernel(op, matmulShader), ...reads });
        add({ "name": `${backend}.${op}.split`, ...passesKernel(op, matmulSplitPasses, { "cost": splitCost }), ...reads });
        add({ ...rowsKernel(op), ...reads });
    }

    // attention and its gradient (shaders/attention.js, attention-grad.js), without dropout and with
    // (attentionDropout: shaders/attention-dropout.js): float32, where the ops' kernelInputs allow;
    // elsewhere they are lowered. Not every pass reads all inputs, and the first pass of a gradient
    // writes only statistics (and the dropout's bits) to scratch memory, not the result. Without
    // dropout, a cost of Infinity where the decomposition runs faster (rowsCost(): heads wider than
    // 32 numbers over short sequences), where a step lowers the ops unless another kernel takes them.
    add({ "name": `${backend}.attention.rows`, ...passesKernel("attention", attentionPasses), "dtypes": ["float32"], "cost": rowsCost });
    add({ "name": `${backend}.attentionGrad.rows`, ...passesKernel("attentionGrad", attentionGradPasses), "dtypes": ["float32"], "cost": rowsCost });
    add({ "name": `${backend}.attentionDropout.rows`, ...passesKernel("attentionDropout", attentionPasses), "dtypes": ["float32"] });
    add({ "name": `${backend}.attentionDropoutGrad.rows`, ...passesKernel("attentionDropoutGrad", attentionGradPasses), "dtypes": ["float32"] });
    // And by tiles (shaders/attention-tiles.js, attention-grad-tiles.js), before the row kernels where
    // they take the op: where the device's subgroups shuffle and it has their workgroup memory.
    add({ "name": `${backend}.attention.tiles`, ...passesKernel("attention", attentionTilesPasses, { "cost": () => 0.1 }), "dtypes": ["float32"], "supports": attentionTilesTake });
    add({ "name": `${backend}.attentionGrad.tiles`, ...passesKernel("attentionGrad", attentionGradTilesPasses, { "cost": () => 0.1 }), "dtypes": ["float32"], "supports": attentionGradTilesTake });

    // lstm and gru, a recurrent layer's whole sequence in one dispatch (shaders/recurrent.js), and
    // their gradients in two passes (shaders/recurrent-grad.js): float32 values, their products in
    // float32 or a precision plan's 16 bits, where the kernels take the node (recurrentCost(): up to
    // 128 units); elsewhere they are lowered.
    add({ "name": `${backend}.lstm.sequence`, ...passesKernel("lstm", recurrentPasses, { "cost": recurrentCost }), "dtypes": ["float32"] });
    add({ "name": `${backend}.gru.sequence`, ...passesKernel("gru", recurrentPasses, { "cost": recurrentCost }), "dtypes": ["float32"] });
    add({ "name": `${backend}.lstmGrad.sequence`, ...passesKernel("lstmGrad", recurrentGradPasses, { "cost": recurrentCost }), "dtypes": ["float32"] });
    add({ "name": `${backend}.gruGrad.sequence`, ...passesKernel("gruGrad", recurrentGradPasses, { "cost": recurrentCost }), "dtypes": ["float32"] });

    // A product of transposes, read as they are (matmulTransposed, which ops/rewrites.js puts where a
    // transpose feeds a matmul).
    add({ "name": `${backend}.matmulTransposed.tiled`, ...shaderKernel("matmulTransposed", matmulShader) });
    add({ "name": `${backend}.matmulTransposed.split`, ...passesKernel("matmulTransposed", matmulSplitPasses, { "cost": splitCost }) });

    // softmax and logSoftmax of long rows, a workgroup per row (shaders/softmax.js): chosen over the
    // kernels of an invocation per row by cost where that pays.
    const sharedCost = (node) => (softmaxSharedPays(node) ? 0.5 : 2);
    add({ "name": `${backend}.softmax.shared`, ...shaderKernel("softmax", softmaxSharedShader, { "cost": sharedCost }), "dtypes": ["float32"] });
    add({ "name": `${backend}.logSoftmax.shared`, ...shaderKernel("logSoftmax", softmaxSharedShader, { "cost": sharedCost }), "dtypes": ["float32"] });
    // logSumExp over any axes, an invocation or a workgroup per result (shaders/logsumexp.js).
    add({ "name": `${backend}.logSumExp.rows`, ...shaderKernel("logSumExp", logSumExpRowsShader), "dtypes": ["float32"] });
    add({ "name": `${backend}.logSumExp.shared`, ...shaderKernel("logSumExp", logSumExpSharedShader, { "cost": (node) => (logSumExpSharedPays(node) ? 0.5 : 2) }), "dtypes": ["float32"] });

    return kernels;
}
