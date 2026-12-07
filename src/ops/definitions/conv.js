// Convolution ops. Images are NHWC: [batch, height, width, channels]. Kernels are
// [height, width, input channels / groups, output channels]. Their shape rules, which the
// convolutions of volumes share (composite/conv3d.js), are in conv-shapes.js.
//
// The gradient of conv2d with respect to its input is conv2dTranspose, and with respect to its
// kernel conv2dKernelGradient. Each of the three is linear in each of its inputs, and the
// gradients of each are the other two, so every gradient of any order is made of these three.
//
// Tap (i, j) of the kernel reads the image at (oh * down + i * dilationDown - top,
// ow * across + j * dilationAcross - left) for result position (oh, ow); a tap that falls in the
// padding adds nothing. With groups, the input channels are split into `groups` runs, the output
// channels too, and each output channel sums over its own run of input channels only.

import { formatShape } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { checkGroups, checkInput, checkKernel, checkSettings, checkSize, resultOf, spatialAxes } from "./conv-shapes.js";
import { arithmetic } from "./rules.js";

// The attributes of the three ops, and of conv2dBias (composite/layer-ops.js).
export const CONVOLUTION_ATTRS = {
    // The step between two positions of the kernel: [down, across].
    "strides": { "type": "ints", "default": [1, 1] },
    // "valid": the kernel stays inside the image, which shrinks. "same": the image is padded
    // with zeros so that, with strides of 1, the result has its size.
    "padding": { "type": "string", "default": "valid" },
    // The zeros around the image, [top, bottom, left, right], in place of what `padding` gives;
    // null: `padding` decides.
    "pads": { "type": "ints", "default": null },
    // The step between two taps of the kernel, [down, across]: 1 for neighbouring pixels.
    "dilations": { "type": "ints", "default": [1, 1] },
    // The runs the channels are split into, each convolved on its own.
    "groups": { "type": "int", "default": 1 }
};
const SETTINGS = ["strides", "padding", "dilations", "groups", "pads"];

// convolved() along the height and the width of an image [height, width] that a kernel of
// [kernelHeight, kernelWidth] convolves with these attributes.
export function convolutionAxes(height, width, kernel, attrs) {
    return spatialAxes([height, width], kernel, attrs);
}

// The padding before the first row and column of the image: where the kernel starts for the
// first result position. Every backend's kernels use it.
export function convolutionPadding(height, width, kernelSize, attrs) {
    const [down, across] = convolutionAxes(height, width, kernelSize, attrs);
    return [down.before, across.before];
}

// The attributes of a node, as the arguments its gradients take after their inputs.
const settingsOf = (attrs) => SETTINGS.map((name) => attrs[name]);

// The result of convolving [batch, height, width] with this kernel: [batch, outHeight, outWidth].
defineOp({
    "name": "conv2d",
    "inputs": ["x", "kernel"],
    "attrs": CONVOLUTION_ATTRS,
    "args": SETTINGS,
    "shape": ([x, kernel], attrs) => {
        checkSettings("conv2d", attrs, 2);
        checkInput("conv2d", x, "an image", 2);
        checkKernel("conv2d", kernel, 2);
        if (kernel[2] * attrs.groups !== x[3]) {
            throw new RangeError(`"conv2d": the kernel ${formatShape(kernel)} in ${attrs.groups} group(s) takes ${kernel[2] * attrs.groups} channels, but the image ${formatShape(x)} has ${x[3]}.`);
        }
        checkGroups("conv2d", kernel[3], attrs.groups, "the kernel's");
        return [x[0], ...resultOf("conv2d", x, kernel, attrs, 2), kernel[3]];
    },
    "dtype": ([x, kernel]) => arithmetic(x, kernel),
    "grad": (ops, [x, kernel], outputs, [g], attrs) => [
        ops.conv2dTranspose(g, kernel, [x.shape[1], x.shape[2]], ...settingsOf(attrs)),
        ops.conv2dKernelGradient(x, g, [kernel.shape[0], kernel.shape[1]], ...settingsOf(attrs))
    ]
});

/**
 * The transpose of conv2d, which spreads each element of `x` back over the positions the kernel
 * covered: the gradient of conv2d with respect to its input, and the layer that makes images
 * larger in decoders. `size` is the [height, width] of the result, which a stride above 1 does
 * not fix by itself; convolving the result gives the shape of `x`. The result has
 * kernel[2] * groups channels.
 */
defineOp({
    "name": "conv2dTranspose",
    "inputs": ["x", "kernel"],
    "attrs": { "size": { "type": "ints" }, ...CONVOLUTION_ATTRS },
    "args": ["size", ...SETTINGS],
    "shape": ([x, kernel], attrs) => {
        checkSettings("conv2dTranspose", attrs, 2);
        checkInput("conv2dTranspose", x, "an input", 2);
        checkKernel("conv2dTranspose", kernel, 2);
        checkSize("conv2dTranspose", attrs.size, "the size of its result", 2);
        checkGroups("conv2dTranspose", kernel[3], attrs.groups, "the kernel's");
        const result = [x[0], attrs.size[0], attrs.size[1], kernel[2] * attrs.groups];
        const convolvedBack = resultOf("conv2dTranspose", result, kernel, attrs, 2);
        if (kernel[3] !== x[3] || convolvedBack[0] !== x[1] || convolvedBack[1] !== x[2]) {
            throw new RangeError(`"conv2dTranspose": convolving ${formatShape(result)} with the kernel ${formatShape(kernel)} gives [batch, ${convolvedBack.join(", ")}, ${kernel[3]}], not the input's ${formatShape(x)}.`);
        }
        return result;
    },
    "dtype": ([x, kernel]) => arithmetic(x, kernel),
    "grad": (ops, [x, kernel], outputs, [g], attrs) => [
        ops.conv2d(g, kernel, ...settingsOf(attrs)),
        ops.conv2dKernelGradient(g, x, [kernel.shape[0], kernel.shape[1]], ...settingsOf(attrs))
    ]
});

/**
 * The gradient of conv2d with respect to its kernel: each kernel element is the sum, over the
 * batch and every position, of the image element it multiplied times the gradient of the
 * result there. `size` is the kernel's [height, width]; the result is
 * [height, width, x's channels / groups, gradient's channels].
 */
defineOp({
    "name": "conv2dKernelGradient",
    "inputs": ["x", "gradient"],
    "attrs": { "size": { "type": "ints" }, ...CONVOLUTION_ATTRS },
    "args": ["size", ...SETTINGS],
    "shape": ([x, gradient], attrs) => {
        checkSettings("conv2dKernelGradient", attrs, 2);
        checkInput("conv2dKernelGradient", x, "an image", 2);
        checkInput("conv2dKernelGradient", gradient, "a gradient", 2);
        checkSize("conv2dKernelGradient", attrs.size, "the kernel's size", 2);
        checkGroups("conv2dKernelGradient", x[3], attrs.groups, "the image's");
        checkGroups("conv2dKernelGradient", gradient[3], attrs.groups, "the gradient's");
        const kernel = [attrs.size[0], attrs.size[1], x[3] / attrs.groups, gradient[3]];
        const convolvedShape = [x[0], ...resultOf("conv2dKernelGradient", x, kernel, attrs, 2), gradient[3]];
        if (gradient[0] !== x[0] || convolvedShape[1] !== gradient[1] || convolvedShape[2] !== gradient[2]) {
            throw new RangeError(`"conv2dKernelGradient": convolving ${formatShape(x)} with a ${attrs.size.join(" x ")} kernel gives ${formatShape(convolvedShape)}, not the gradient's ${formatShape(gradient)}.`);
        }
        return kernel;
    },
    "dtype": ([x, gradient]) => arithmetic(x, gradient),
    "grad": (ops, [x, gradient], outputs, [g], attrs) => [
        ops.conv2dTranspose(gradient, g, [x.shape[1], x.shape[2]], ...settingsOf(attrs)),
        ops.conv2d(x, g, ...settingsOf(attrs))
    ]
});
