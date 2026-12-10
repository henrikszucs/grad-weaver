// What the CPU kernels of the convolutions, "js" (js/kernels/conv.js, conv-groups.js,
// kernel-gradient.js, kernel-gradient-groups.js) and "wasm" (wasm/kernels/conv.js), work out alike from their
// shapes: how many multiply-adds an op is, for the choice between one thread and several, and which
// result positions a tap of a kernel gradient sees inside the image.

import { sizeOf } from "../../core/graph/shape.js";

/**
 * The multiply-adds of a convolution op (conv2d, conv2dBias, conv2dTranspose or
 * conv2dKernelGradient) of these input shapes, result shape and attributes: each element of the
 * larger side times the terms a tap gives it, times the taps. A group's terms are its own channels.
 */
export function convolutionWork(op, [x, second], output, { groups }) {
    switch (op) {
        case "conv2dTranspose":
            return sizeOf(output) * second[0] * second[1] * (second[3] / groups);
        case "conv2dKernelGradient":
            return sizeOf(second) * output[0] * output[1] * (x[3] / groups);
        default:
            return sizeOf(output) * sizeOf(second.slice(0, 3));
    }
}

// The positions [start, end) of a result axis of `count` whose input, position * stride + offset,
// is inside [0, size).
function inside(count, stride, offset, size) {
    return [Math.max(0, Math.ceil(-offset / stride)), Math.min(count, Math.floor((size - 1 - offset) / stride) + 1)];
}

/**
 * The result positions of a kernel gradient whose input under tap (i, j) is inside the image x
 * [batch, height, width, channels], for a gradient [batch, outHeight, outWidth, channels] and the
 * padding [top, left]: { rowOffset, columnOffset, ohStart, ohEnd, owStart, owEnd }, the tap's
 * input of result (oh, ow) being (oh * down + rowOffset, ow * across + columnOffset), and the
 * rows [ohStart, ohEnd) and columns [owStart, owEnd) those inside (an end may be below its start).
 */
export function tapWindow(i, j, [, height, width], [, outHeight, outWidth], [top, left], { strides, dilations }) {
    const rowOffset = i * dilations[0] - top;
    const columnOffset = j * dilations[1] - left;
    const [ohStart, ohEnd] = inside(outHeight, strides[0], rowOffset, height);
    const [owStart, owEnd] = inside(outWidth, strides[1], columnOffset, width);
    return { rowOffset, columnOffset, ohStart, ohEnd, owStart, owEnd };
}
