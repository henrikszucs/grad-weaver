// The convolutions and the pools in ONNX, whose Conv, MaxPool and AveragePool take images channels
// first ([batch, channels, ...sizes]) where ours are channels last: the image transposed to them
// and back, the kernel [...sizes, in, out] to [out, in, ...sizes], padding written as explicit
// pads from the geometry every backend uses (conv-shapes.js). ONNX Runtime folds the kernel's
// Transpose of an initializer once, and removes transposes that cancel between layers. A pool's
// ceil_mode and an average's count_include_pad are ours (countPadding), with PyTorch's meanings,
// which ONNX's are; max pooling never picks the padding, in both.

import { windowAxes } from "../../../ops/definitions/composite/pool-windows.js";
import { spatialAxes } from "../../../ops/definitions/conv-shapes.js";
import { attribute } from "./graph.js";

// The permutations of an image of `rank` axes to channels first, and back.
const toFirst = (rank) => [0, rank - 1, ...Array.from({ "length": rank - 2 }, (_, axis) => axis + 1)];
const toLast = (rank) => [0, ...Array.from({ "length": rank - 2 }, (_, axis) => axis + 2), 1];

// ONNX's pads: every axis's padding before, then every axis's after.
const padsOf = (axes) => [...axes.map(({ before }) => before), ...axes.map(({ after }) => after)];

// A channels-first node on x (a channels-last value) between two transposes; the result channels last.
function channelsFirst(node, ctx, op, inputs, attributes) {
    const rank = node.inputs[0].shape.length;
    const x = ctx.node("Transpose", [ctx.as(node.inputs[0], node.outputs[0].dtype)], { "perm": attribute.ints(toFirst(rank)) });
    const result = ctx.node(op, [x, ...inputs], attributes);
    return ctx.node("Transpose", [result], { "perm": attribute.ints(toLast(rank)) });
}

function convolution(node, ctx) {
    const [x, kernel] = node.inputs;
    const sizes = x.shape.slice(1, -1);
    const kernelSizes = kernel.shape.slice(0, -2);
    const { strides, dilations, groups } = node.attrs;
    const axes = spatialAxes(sizes, kernelSizes, node.attrs);
    const rank = kernel.shape.length;
    const weights = ctx.node("Transpose", [ctx.as(kernel, node.outputs[0].dtype)], { "perm": attribute.ints([rank - 1, rank - 2, ...Array.from({ "length": rank - 2 }, (_, axis) => axis)]) });
    return channelsFirst(node, ctx, "Conv", [weights], {
        "kernel_shape": attribute.ints(kernelSizes),
        "strides": attribute.ints(strides),
        "dilations": attribute.ints(dilations),
        "group": attribute.int(groups),
        "pads": attribute.ints(padsOf(axes))
    });
}

// The windows of a pooling along each spatial axis, as pool.js places them.
function pooling(op) {
    return (node, ctx) => {
        const { window, padding, pads, ceilMode, countPadding = false } = node.attrs;
        const strides = node.attrs.strides ?? window;
        const axes = windowAxes(node.inputs[0].shape, window, strides, padding, pads, ceilMode);
        return channelsFirst(node, ctx, op, [], {
            "kernel_shape": attribute.ints(window),
            "strides": attribute.ints(strides),
            "pads": attribute.ints(padsOf(axes)),
            ...(ceilMode ? { "ceil_mode": attribute.int(1) } : {}),
            ...(op === "AveragePool" ? { "count_include_pad": attribute.int(countPadding ? 1 : 0) } : {})
        });
    };
}

// A transposed convolution, ONNX's ConvTranspose: the same geometry, the padding of the convolution
// it transposes (from its result's sizes back to x's), and the positions left over at the end of the
// result (output_padding). The kernel [...sizes, out, in] is [in, out, ...sizes] there.
function transposedConvolution(node, ctx) {
    const [x, kernel] = node.inputs;
    const { size, strides, dilations, groups } = node.attrs;
    const kernelSizes = kernel.shape.slice(0, -2);
    const axes = spatialAxes(size, kernelSizes, node.attrs);
    const inputs = x.shape.slice(1, -1);
    const leftOver = size.map((out, axis) => out - ((inputs[axis] - 1) * strides[axis] + (kernelSizes[axis] - 1) * dilations[axis] + 1 - axes[axis].before - axes[axis].after));
    const rank = kernel.shape.length;
    const weights = ctx.node("Transpose", [ctx.as(kernel, node.outputs[0].dtype)], { "perm": attribute.ints([rank - 1, rank - 2, ...Array.from({ "length": rank - 2 }, (_, axis) => axis)]) });
    return channelsFirst(node, ctx, "ConvTranspose", [weights], {
        "kernel_shape": attribute.ints(kernelSizes),
        "strides": attribute.ints(strides),
        "dilations": attribute.ints(dilations),
        "group": attribute.int(groups),
        "pads": attribute.ints(padsOf(axes)),
        "output_padding": attribute.ints(leftOver)
    });
}

export const SPATIAL = {
    "conv2d": convolution,
    "conv2dTranspose": transposedConvolution,
    "maxPool": pooling("MaxPool"),
    "avgPool": pooling("AveragePool")
};
