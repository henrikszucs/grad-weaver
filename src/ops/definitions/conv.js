// Convolution ops. Images are NHWC: [batch, height, width, channels]. Kernels are
// [height, width, input channels, output channels].
//
// The gradient of conv2d with respect to its input is conv2dTranspose, and with respect to its
// kernel conv2dKernelGradient. Each of the three is linear in each of its inputs, and the
// gradients of each are the other two, so every gradient of any order is made of these three.

import { BATCH } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { defineOp } from "../registry.js";
import { arithmetic } from "./rules.js";

const PADDINGS = ["valid", "same"];

const attrs = {
    // The step between two positions of the kernel: [down, across].
    "strides": { "type": "ints", "default": [1, 1] },
    // "valid": the kernel stays inside the image, which shrinks. "same": the image is padded
    // with zeros so that, with strides of 1, the result has its size.
    "padding": { "type": "string", "default": "valid" }
};

/**
 * Where a convolution goes along one axis: the size of its result, and the padding before the
 * first element. "same" pads as TensorFlow and Keras do: the result has ceil(size / stride)
 * positions, and an odd total padding puts the extra zero after the image.
 */
export function convolved(size, kernel, stride, padding) {
    if (padding === "same") {
        const out = Math.ceil(size / stride);
        return { out, "before": Math.floor(Math.max((out - 1) * stride + kernel - size, 0) / 2) };
    }
    return { "out": Math.floor((size - kernel) / stride) + 1, "before": 0 };
}

// The padding before the first row and column of an image [height, width] that a kernel of
// [kernelHeight, kernelWidth] convolves with these strides and padding: where the kernel starts
// for the first result position. Every backend's kernels use it.
export function convolutionPadding(height, width, [kernelHeight, kernelWidth], { strides, padding }) {
    return [convolved(height, kernelHeight, strides[0], padding).before, convolved(width, kernelWidth, strides[1], padding).before];
}

function checkSettings(op, { strides, padding }) {
    if (strides.length !== 2 || strides.some((stride) => stride < 1)) {
        throw new RangeError(`"${op}" needs two strides of at least 1, [down, across], but got [${strides.join(", ")}].`);
    }
    if (!PADDINGS.includes(padding)) {
        throw new TypeError(`"${op}" takes the padding "valid" or "same", not "${padding}".`);
    }
}

// An image [batch, height, width, channels]: the batch may be the batch dimension, the rest are
// sizes.
function checkImage(op, shape, what) {
    if (shape.length !== 4 || shape.slice(1).some((dimension) => dimension === BATCH)) {
        throw new RangeError(`"${op}" needs ${what} of shape [batch, height, width, channels], but got ${formatShape(shape)}.`);
    }
}

function checkKernel(op, shape) {
    if (shape.length !== 4 || shape.some((dimension) => dimension === BATCH || dimension < 1)) {
        throw new RangeError(`"${op}" needs a kernel of shape [height, width, input channels, output channels], but got ${formatShape(shape)}.`);
    }
}

// The size of a convolution's result, after checking that it has one.
function resultOf(op, [, height, width], [kernelHeight, kernelWidth], { strides, padding }) {
    const down = convolved(height, kernelHeight, strides[0], padding);
    const across = convolved(width, kernelWidth, strides[1], padding);
    if (down.out < 1 || across.out < 1) {
        throw new RangeError(`"${op}": a ${kernelHeight} x ${kernelWidth} kernel does not fit a ${height} x ${width} image without padding.`);
    }
    return [down.out, across.out];
}

// The result of convolving [batch, height, width] with this kernel: [batch, outHeight, outWidth].
defineOp({
    "name": "conv2d",
    "inputs": ["x", "kernel"],
    attrs,
    "args": ["strides", "padding"],
    "shape": ([x, kernel], nodeAttrs) => {
        checkSettings("conv2d", nodeAttrs);
        checkImage("conv2d", x, "an image");
        checkKernel("conv2d", kernel);
        if (kernel[2] !== x[3]) {
            throw new RangeError(`"conv2d": the kernel ${formatShape(kernel)} takes ${kernel[2]} channels, but the image ${formatShape(x)} has ${x[3]}.`);
        }
        return [x[0], ...resultOf("conv2d", x, kernel, nodeAttrs), kernel[3]];
    },
    "dtype": ([x, kernel]) => arithmetic(x, kernel),
    "grad": (ops, [x, kernel], outputs, [g], { strides, padding }) => [
        ops.conv2dTranspose(g, kernel, [x.shape[1], x.shape[2]], strides, padding),
        ops.conv2dKernelGradient(x, g, [kernel.shape[0], kernel.shape[1]], strides, padding)
    ]
});

/**
 * The transpose of conv2d, which spreads each element of `x` back over the positions the kernel
 * covered: the gradient of conv2d with respect to its input, and the layer that makes images
 * larger in decoders. `size` is the [height, width] of the result, which a stride above 1 does
 * not fix by itself; convolving the result gives the shape of `x`.
 */
defineOp({
    "name": "conv2dTranspose",
    "inputs": ["x", "kernel"],
    "attrs": { "size": { "type": "ints" }, ...attrs },
    "args": ["size", "strides", "padding"],
    "shape": ([x, kernel], nodeAttrs) => {
        checkSettings("conv2dTranspose", nodeAttrs);
        checkImage("conv2dTranspose", x, "an input");
        checkKernel("conv2dTranspose", kernel);
        const { size } = nodeAttrs;
        if (size.length !== 2 || size.some((dimension) => dimension < 1)) {
            throw new RangeError(`"conv2dTranspose" needs the size of its result, [height, width], but got [${size.join(", ")}].`);
        }
        const result = [x[0], size[0], size[1], kernel[2]];
        const convolvedBack = resultOf("conv2dTranspose", result, kernel, nodeAttrs);
        if (kernel[3] !== x[3] || convolvedBack[0] !== x[1] || convolvedBack[1] !== x[2]) {
            throw new RangeError(`"conv2dTranspose": convolving ${formatShape(result)} with the kernel ${formatShape(kernel)} gives [batch, ${convolvedBack.join(", ")}, ${kernel[3]}], not the input's ${formatShape(x)}.`);
        }
        return result;
    },
    "dtype": ([x, kernel]) => arithmetic(x, kernel),
    "grad": (ops, [x, kernel], outputs, [g], { strides, padding }) => [
        ops.conv2d(g, kernel, strides, padding),
        ops.conv2dKernelGradient(g, x, [kernel.shape[0], kernel.shape[1]], strides, padding)
    ]
});

/**
 * The gradient of conv2d with respect to its kernel: each kernel element is the sum, over the
 * batch and every position, of the image element it multiplied times the gradient of the
 * result there. `size` is the kernel's [height, width]; the result is
 * [height, width, x's channels, gradient's channels].
 */
defineOp({
    "name": "conv2dKernelGradient",
    "inputs": ["x", "gradient"],
    "attrs": { "size": { "type": "ints" }, ...attrs },
    "args": ["size", "strides", "padding"],
    "shape": ([x, gradient], nodeAttrs) => {
        checkSettings("conv2dKernelGradient", nodeAttrs);
        checkImage("conv2dKernelGradient", x, "an image");
        checkImage("conv2dKernelGradient", gradient, "a gradient");
        const { size } = nodeAttrs;
        if (size.length !== 2 || size.some((dimension) => dimension < 1)) {
            throw new RangeError(`"conv2dKernelGradient" needs the kernel's size, [height, width], but got [${size.join(", ")}].`);
        }
        const kernel = [size[0], size[1], x[3], gradient[3]];
        const convolvedShape = [x[0], ...resultOf("conv2dKernelGradient", x, kernel, nodeAttrs), gradient[3]];
        if (gradient[0] !== x[0] || convolvedShape[1] !== gradient[1] || convolvedShape[2] !== gradient[2]) {
            throw new RangeError(`"conv2dKernelGradient": convolving ${formatShape(x)} with a ${size.join(" x ")} kernel gives ${formatShape(convolvedShape)}, not the gradient's ${formatShape(gradient)}.`);
        }
        return kernel;
    },
    "dtype": ([x, gradient]) => arithmetic(x, gradient),
    "grad": (ops, [x, gradient], outputs, [g], { strides, padding }) => [
        ops.conv2dTranspose(gradient, g, [x.shape[1], x.shape[2]], strides, padding),
        ops.conv2d(x, g, strides, padding)
    ]
});
