// Vulkan cases, step 3 of the hardening plan: products and convolutions at shapes drawn from a seed
// (shapes.js), in float32, float16 and bfloat16, as the interpreter in float32 of the same values;
// and anchors that reach each variant of their kernels: the tiled, split and few-rows products of
// float32, matmul, its transposes and dense; the matrix units' products of 16-bit values in both of
// their tiles' shapes, whole and with a split sum, and finished by the work after them; the
// convolutions' tiled, split, direct and phased kernels and those of the matrix units (an image of
// 3 channels, a strided transpose by phases). A group fails where its shapes reach none of a
// variant. Run in Node by tests/vulkan/vulkan-shapes-products.test.js and on "cuda" by
// tests/cuda/cuda-shapes-products.test.js.

import { partsOf } from "../../../src/backend/vulkan/kernels/matrix-passes.js";
import { tileShapeOf } from "../../../src/backend/vulkan/kernels/matrix-template.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { caseList } from "../webgpu/checks.js";
import { drawer, onDevice, Reached, ROUNDING, sweepCase } from "./shapes.js";

export const { cases, add } = caseList();

// The most multiply-adds of a case, for the interpreter's time.
const WORK = 3e6;
const DTYPES = ["float32", "float16", "bfloat16"];
const MATRICES = { "float16": "cooperativeMatrix", "bfloat16": "bfloat16Matrix" };

// [dtype, form, M (the batch), K, N, batches]: each kernel of the products of float32 by its
// form, the matrix units' tiles of both shapes, whole and split, and a product finished by a bias
// and ReLU. Forms: "plain", "aT" (A transposed, read as it is), "bT", "bias" (dense or finished).
const PRODUCT_ANCHORS = [
    ...["plain", "aT", "bT", "bias"].flatMap((form) => [
        ["float32", form, 2, 600, 40, 1], ["float32", form, 16, 9000, 16, 1], ["float32", form, 200, 64, 200, 1]
    ]),
    ...["float16", "bfloat16"].flatMap((dtype) => [
        [dtype, "plain", 200, 256, 64, 1], [dtype, "plain", 100, 128, 200, 1],
        [dtype, "plain", 16, 8192, 24, 1], [dtype, "bT", 8, 4096, 72, 1], [dtype, "aT", 130, 96, 40, 1]
    ]),
    ["bfloat16", "bias", 64, 128, 96, 1], ["float32", "batched", 40, 64, 24, 3], ["bfloat16", "batched", 40, 64, 24, 3]
];

function productCase(device, [dtype, form, M, K, N, batches], random, reached) {
    const inputs = {
        "a": form === "aT" ? [K, BATCH] : form === "batched" ? [BATCH, M, K] : [BATCH, K],
        "b": form === "bT" ? [N, K] : [K, N],
        ...(form === "bias" ? { "bias": [N] } : {})
    };
    const build = (ops, { a, b, bias }, as) => {
        const product = ops.matmul(form === "aT" ? ops.transpose(a, [1, 0]) : a, form === "bT" ? ops.transpose(b, [1, 0]) : b);
        if (form !== "bias") {
            return [product];
        }
        // As a model of 16-bit layers has it: the sum in float32, rounded to the layer's dtype.
        const sum = ops.relu(ops.add(as === "float32" ? product : ops.cast(product, "float32"), as === "float32" ? bias : ops.cast(bias, "float32")));
        return [as === "float32" ? sum : ops.cast(sum, as)];
    };
    const label = `${form} product of ${dtype} [${form === "batched" ? `${batches} x ` : ""}${M} x ${K}] x [${K} x ${N}]`;
    const tolerance = (form === "bias" ? 2 : 1) * ROUNDING[dtype];
    return sweepCase(device, { dtype, "batch": form === "batched" ? batches : M, inputs, build, tolerance, label, random }).then((kernels) => {
        reached.add(...kernels.filter((name) => /^(matmul|matmulTransposed|dense)\./.test(name)));
        if (kernels.some((name) => name.endsWith("Matrices"))) {
            const tile = tileShapeOf(N).BN === 64 ? "tall" : "wide";
            const parts = partsOf({ M, N, K, "count": form === "batched" ? batches : 1 });
            reached.add(`matrices: ${tile} tiles`, `matrices: ${parts > 1 ? "split" : "whole"} sums`);
        }
    });
}

add("products of every form, dtype and size, drawn from a seed and anchored at each kernel's variants, as the interpreter", () => onDevice(async (device) => {
    const random = drawer(31, "products");
    const reached = new Reached(`the products on ${device.name}`);
    const drawn = Array.from({ "length": 36 }, () => {
        const [M, N, batches] = [random.size(1, 300), random.size(1, 300), random.size(2, 4)];
        const form = random.pick(["plain", "aT", "bT", "bias", "batched"]);
        const count = form === "batched" ? batches : 1;
        return [random.pick(DTYPES), form, M, Math.max(1, Math.min(random.size(1, 12000), Math.floor(WORK / (M * N * count)))), N, count];
    });
    for (const shape of [...PRODUCT_ANCHORS, ...drawn]) {
        await productCase(device, shape, random, reached);
    }
    const expected = ["matmul", "matmulTransposed", "dense"].flatMap((op) => ["tiled", "split", "rows"].map((kind) => `${op}.${kind}`));
    for (const [dtype, feature] of Object.entries(MATRICES)) {
        if (device.target[feature]) {
            expected.push(`matmul.${dtype}Matrices`, `matmulTransposed.${dtype}Matrices`, "matrices: tall tiles", "matrices: wide tiles", "matrices: whole sums", "matrices: split sums");
        }
    }
    if (device.target.bfloat16Matrix) {
        expected.push("matmul.finished");
    }
    reached.require([...new Set(expected)]);
}));

// [dtype, size, channels in and out, kernel, stride, padding, dilation, groups].
const CONV_ANCHORS = [
    ["float32", 12, 16, 24, 3, 1, "same", 1, 1], ["float32", 9, 4, 6, 3, 1, "same", 2, 1], ["float32", 8, 4, 8, 3, 1, "same", 1, 2],
    ["float32", 9, 128, 16, 3, 1, "same", 1, 1], ["float32", 13, 8, 16, 3, 2, "same", 1, 1], ["float32", 11, 8, 8, 3, 3, "valid", 1, 1],
    // Depthwise: groups of one input channel, of a stride of 1 (its transpose too), and of 2 with a multiplier of 2.
    ["float32", 10, 6, 6, 3, 1, "same", 1, 6], ["bfloat16", 14, 8, 16, 5, 2, "same", 1, 8],
    ...["float16", "bfloat16"].flatMap((dtype) => [
        [dtype, 12, 16, 24, 3, 1, "same", 1, 1], [dtype, 15, 3, 16, 7, 2, "same", 1, 1], [dtype, 14, 16, 16, 3, 2, "same", 1, 1], [dtype, 7, 64, 72, 1, 1, "valid", 1, 1]
    ])
];

function convCase(device, [dtype, size, inChannels, outChannels, kernel, stride, padding, dilation, groups], random, reached) {
    const settings = [[stride, stride], padding, [dilation, dilation], groups, null];
    const span = (kernel - 1) * dilation + 1;
    const out = padding === "same" ? Math.ceil(size / stride) : Math.floor((size - span) / stride) + 1;
    // The result's gradient an input of its own: a plain number times a bfloat16 value is float32
    // (a scalar next to a packed float, src/core/graph/builder.js), which the matrix units do not take.
    const weights = [kernel, kernel, inChannels / groups, outChannels];
    // The bias's convolution of weights of its own: one the step fetches too would not take its bias.
    const inputs = { "x": [BATCH, size, size, inChannels], "w": weights, "u": weights, "bias": [outChannels], "g": [BATCH, out, out, outChannels] };
    const build = (ops, { x, w, u, bias, g }) => [
        ops.conv2d(x, w, ...settings), ops.relu(ops.add(ops.conv2d(x, u, ...settings), bias)),
        ops.conv2dTranspose(g, w, [size, size], ...settings), ops.conv2dKernelGradient(x, g, [kernel, kernel], ...settings)
    ];
    const label = `convolutions of ${dtype}: ${size} x ${size} x ${inChannels} by ${kernel} x ${kernel} to ${outChannels}, stride ${stride}, ${padding}, dilation ${dilation}, ${groups} group(s)`;
    // A bias and ReLU after the sum, rounded once more.
    return sweepCase(device, { dtype, "batch": 2, inputs, build, "tolerance": 2 * ROUNDING[dtype], label, random }).then((kernels) => {
        reached.add(...kernels.filter((name) => name.startsWith("conv2d")));
        if (kernels.some((name) => name.startsWith("conv2d.") && name.endsWith("Matrices")) && inChannels === 3) {
            reached.add("matrices: an image of 3 channels");
        }
        if (kernels.some((name) => name.startsWith("conv2dTranspose.") && name.endsWith("Matrices")) && stride > 1) {
            reached.add("matrices: a strided transpose by phases");
        }
    });
}

add("convolutions, their transposes and kernels' gradients, drawn from a seed and anchored at each kernel's variants, as the interpreter", () => onDevice(async (device) => {
    const random = drawer(37, "convolutions");
    const reached = new Reached(`the convolutions on ${device.name}`);
    const drawn = [];
    while (drawn.length < 24) {
        const [inChannels, outChannels] = [random.pick([3, 4, 8, 12, 16, 33]), random.pick([3, 8, 16, 24, 40])];
        const groups = inChannels % 2 === 0 && outChannels % 2 === 0 && random.coin() ? 2 : 1;
        const [size, kernel, stride, dilation] = [random.size(3, 20), random.pick([1, 2, 3, 5]), random.pick([1, 1, 2, 3]), random.pick([1, 1, 2])];
        const padding = random.pick(["same", "valid"]);
        if (padding === "valid" && (kernel - 1) * dilation + 1 > size) {
            continue;
        }
        drawn.push([random.pick(DTYPES), size, inChannels, outChannels, kernel, stride, padding, dilation, groups]);
    }
    for (const shape of [...CONV_ANCHORS, ...drawn]) {
        await convCase(device, shape, random, reached);
    }
    const expected = ["conv2d.tiled", "conv2d.split", "conv2d.direct", "conv2d.depthwise", "conv2dBias.tiled", "conv2dBias.depthwise", "conv2dTranspose.tiled", "conv2dTranspose.split", "conv2dTranspose.phases", "conv2dTranspose.direct", "conv2dTranspose.depthwise", "conv2dKernelGradient.tiled", "conv2dKernelGradient.direct", "conv2dKernelGradient.depthwise"];
    for (const [dtype, feature] of Object.entries(MATRICES)) {
        if (device.target[feature]) {
            expected.push(...["conv2d", "conv2dTranspose", "conv2dKernelGradient"].map((op) => `${op}.${dtype}Matrices`), "matrices: an image of 3 channels", "matrices: a strided transpose by phases");
        }
    }
    reached.require([...new Set(expected)]);
}));
