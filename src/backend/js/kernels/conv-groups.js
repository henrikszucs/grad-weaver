// The "js" kernels' loops for convolutions of several groups, a depthwise convolution (one input
// channel a group) above all. Each result element gets its terms in the reference's order and
// precision (doubles from +0; conv2d's taps by kernel row, then column, then the group's
// channels), and a tap that falls outside the input is skipped, never added as a zero: bit for
// bit the reference. The taps a result position sees are found once for all its channels, which
// are the inner loop: a depthwise convolution of one output a channel sums every channel of a
// position at once, tap by tap, reading the input and the weights in order; other groupings sum
// each element in a local variable. On the device's threads where it has several: a unit is a
// result row (conv2d, conv2dTranspose), or a tap's block of output channels for one channel of
// the group (conv2dKernelGradient). Dtypes that wrap at 32 bits run the reference's loop.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import "../../../ops/definitions/index.js";
import { getReferenceKernel } from "../../../ops/reference/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { defineJob } from "../threads/jobs.js";
import { runJob } from "../threads/run.js";
import { epilogueOf, put } from "./blocks.js";

// The output channels of a unit of a kernel gradient.
const BLOCK = 16;

// The taps of conv2d that result position (b, oh, ow) sees, into `inputs` (the index of each
// one's first input channel) and `weights` (of its first weight); returns their number.
function convolutionTaps(inputs, weights, b, oh, ow, x, kernel, top, left, attrs) {
    const [, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels, outChannels] = kernel.shape;
    let taps = 0;
    for (let i = 0; i < kernelHeight; i++) {
        const ih = oh * attrs.strides[0] + i * attrs.dilations[0] - top;
        if (ih < 0 || ih >= height) {
            continue;
        }
        for (let j = 0; j < kernelWidth; j++) {
            const iw = ow * attrs.strides[1] + j * attrs.dilations[1] - left;
            if (iw < 0 || iw >= width) {
                continue;
            }
            inputs[taps] = ((b * height + ih) * width + iw) * inChannels;
            weights[taps++] = (i * kernelWidth + j) * groupChannels * outChannels;
        }
    }
    return taps;
}

// The taps of conv2dTranspose that result position (b, h, w) gets terms from: the index of the
// first channel of the convolution's result each one reads, and of its first weight.
function transposeTaps(inputs, weights, b, h, w, x, kernel, top, left, attrs) {
    const [, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels] = kernel.shape;
    const [down, across] = attrs.strides;
    let taps = 0;
    for (let i = 0; i < kernelHeight; i++) {
        const shiftedH = h + top - i * attrs.dilations[0];
        if (shiftedH < 0 || shiftedH % down !== 0 || shiftedH / down >= inHeight) {
            continue;
        }
        for (let j = 0; j < kernelWidth; j++) {
            const shiftedW = w + left - j * attrs.dilations[1];
            if (shiftedW < 0 || shiftedW % across !== 0 || shiftedW / across >= inWidth) {
                continue;
            }
            inputs[taps] = ((b * inHeight + shiftedH / down) * inWidth + shiftedW / across) * outChannels;
            weights[taps++] = (i * kernelWidth + j) * groupChannels * outChannels;
        }
    }
    return taps;
}

// A depthwise convolution of one output a channel, or its transpose: sums[c] for every channel c
// of a position, tap by tap.
function channelwise(sums, xs, ks, inputs, weights, taps, count) {
    sums.fill(0);
    for (let t = 0; t < taps; t++) {
        for (let c = 0, xi = inputs[t], ki = weights[t]; c < count; c++) {
            sums[c] += xs[xi + c] * ks[ki + c];
        }
    }
}

// conv2d and conv2dBias: the result rows [start, end) of [batch · outHeight].
function convolveGroups(x, kernel, output, attrs, epilogue, start, end) {
    const [, height, width] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels, outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const groupOutputs = outChannels / attrs.groups;
    const xs = x.data, ks = kernel.data, result = output.data;
    const inputs = new Int32Array(kernelHeight * kernelWidth), weights = new Int32Array(kernelHeight * kernelWidth);
    const sums = new Float64Array(outChannels);
    for (let row = start; row < end; row++) {
        const oh = row % outHeight, b = (row - oh) / outHeight;
        for (let ow = 0; ow < outWidth; ow++) {
            const taps = convolutionTaps(inputs, weights, b, oh, ow, x, kernel, top, left, attrs);
            const index = (row * outWidth + ow) * outChannels;
            if (groupChannels === 1 && groupOutputs === 1) {
                channelwise(sums, xs, ks, inputs, weights, taps, outChannels);
                for (let o = 0; o < outChannels; o++) {
                    put(result, index + o, o, sums[o], epilogue);
                }
                continue;
            }
            for (let g = 0, o = 0; g < attrs.groups; g++) {
                const first = g * groupChannels;
                for (let m = 0; m < groupOutputs; m++, o++) {
                    let sum = 0;
                    for (let t = 0; t < taps; t++) {
                        for (let c = 0, xi = inputs[t] + first, ki = weights[t] + o; c < groupChannels; c++, ki += outChannels) {
                            sum += xs[xi + c] * ks[ki];
                        }
                    }
                    put(result, index + o, o, sum, epilogue);
                }
            }
        }
    }
}

// conv2dTranspose: the result rows [start, end) of [batch · height]. x is what the convolution
// gave; each result element sums, tap by tap, the group's output channels.
function transposeGroups(x, kernel, output, attrs, start, end) {
    const [, , , outChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels] = kernel.shape;
    const [, height, width, channels] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const groupOutputs = outChannels / attrs.groups;
    const xs = x.data, ks = kernel.data, result = output.data;
    const inputs = new Int32Array(kernelHeight * kernelWidth), weights = new Int32Array(kernelHeight * kernelWidth);
    const sums = new Float64Array(channels);
    for (let row = start; row < end; row++) {
        const h = row % height, b = (row - h) / height;
        for (let w = 0; w < width; w++) {
            const taps = transposeTaps(inputs, weights, b, h, w, x, kernel, top, left, attrs);
            const index = (row * width + w) * channels;
            if (groupChannels === 1 && groupOutputs === 1) {
                channelwise(sums, xs, ks, inputs, weights, taps, channels);
                result.set(sums, index);
                continue;
            }
            for (let g = 0, c = 0; g < attrs.groups; g++) {
                const first = g * groupOutputs;
                for (let own = 0; own < groupChannels; own++, c++) {
                    const kernelChannel = own * outChannels + first;
                    let sum = 0;
                    for (let t = 0; t < taps; t++) {
                        for (let o = 0, xi = inputs[t] + first, ki = weights[t] + kernelChannel; o < groupOutputs; o++) {
                            sum += xs[xi + o] * ks[ki + o];
                        }
                    }
                    result[index + c] = sum;
                }
            }
        }
    }
}

// The positions [start, end) of a result axis of `count` whose input, position * stride +
// offset, is inside [0, size).
function inside(count, stride, offset, size) {
    return [Math.max(0, Math.ceil(-offset / stride)), Math.min(count, Math.floor((size - 1 - offset) / stride) + 1)];
}

// The units of a kernel gradient: for each tap and channel of the group, its blocks of output
// channels.
function kernelGradientUnits({ x, gradient, attrs }) {
    return attrs.size[0] * attrs.size[1] * (x.shape[3] / attrs.groups) * Math.ceil(gradient.shape[3] / BLOCK);
}

// conv2dKernelGradient: the units [start, end) (kernelGradientUnits()). Each result element sums
// over the batch and the result positions whose input is inside the image, in that order.
function kernelGradientGroups(x, gradient, output, attrs, start, end) {
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [, kernelWidth, groupChannels] = output.shape;
    const [top, left] = convolutionPadding(height, width, attrs.size, attrs);
    const [down, across] = attrs.strides;
    const groupOutputs = outChannels / attrs.groups;
    const blocks = Math.ceil(outChannels / BLOCK);
    const xs = x.data, gs = gradient.data, result = output.data;
    // The first input channel of each output channel's group; in a depthwise convolution of one
    // output a channel, the output channel itself.
    const channelwise = groupChannels === 1 && groupOutputs === 1;
    const firsts = Int32Array.from({ "length": outChannels }, (_, o) => Math.floor(o / groupOutputs) * groupChannels);
    const sums = new Float64Array(BLOCK);
    for (let unit = start; unit < end; unit++) {
        const block = unit % blocks, rest = (unit - block) / blocks;
        const cl = rest % groupChannels, tap = (rest - cl) / groupChannels;
        const j = tap % kernelWidth, i = (tap - j) / kernelWidth;
        const first = block * BLOCK, count = Math.min(BLOCK, outChannels - first);
        const [ohStart, ohEnd] = inside(outHeight, down, i * attrs.dilations[0] - top, height);
        const [owStart, owEnd] = inside(outWidth, across, j * attrs.dilations[1] - left, width);
        sums.fill(0);
        for (let b = 0; b < batch; b++) {
            for (let oh = ohStart; oh < ohEnd; oh++) {
                const ih = oh * down + i * attrs.dilations[0] - top;
                for (let ow = owStart; ow < owEnd; ow++) {
                    const iw = ow * across + j * attrs.dilations[1] - left;
                    const xi = ((b * height + ih) * width + iw) * inChannels + cl;
                    const gi = ((b * outHeight + oh) * outWidth + ow) * outChannels + first;
                    if (channelwise) {
                        for (let n = 0, xn = xi + first; n < count; n++) {
                            sums[n] += xs[xn + n] * gs[gi + n];
                        }
                    } else {
                        for (let n = 0; n < count; n++) {
                            sums[n] += xs[xi + firsts[first + n]] * gs[gi + n];
                        }
                    }
                }
            }
        }
        const index = (tap * groupChannels + cl) * outChannels + first;
        for (let n = 0; n < count; n++) {
            result[index + n] = sums[n];
        }
    }
}

defineJob("convolveGroups", {
    "units": (job) => job.output.shape[0] * job.output.shape[1],
    "work": (job) => sizeOf(job.output.shape) * sizeOf(job.kernel.shape.slice(0, 3)),
    "run": (job, start, end) => convolveGroups(job.x, job.kernel, job.output, job.attrs, epilogueOf(job), start, end)
});
defineJob("transposeGroups", {
    "units": (job) => job.output.shape[0] * job.output.shape[1],
    "work": (job) => sizeOf(job.output.shape) * job.kernel.shape[0] * job.kernel.shape[1] * (job.kernel.shape[3] / job.attrs.groups),
    "run": (job, start, end) => transposeGroups(job.x, job.kernel, job.output, job.attrs, start, end)
});
defineJob("kernelGradientGroups", {
    "units": kernelGradientUnits,
    "work": (job) => sizeOf(job.gradient.shape) * job.attrs.size[0] * job.attrs.size[1] * (job.x.shape[3] / job.attrs.groups),
    "run": (job, start, end) => kernelGradientGroups(job.x, job.gradient, job.output, job.attrs, start, end)
});

// An operand of a job (threads/jobs.js): its data and shape.
const plain = ({ data, shape }) => ({ data, shape });

/**
 * A convolution of several groups (`op` conv2d, conv2dBias, conv2dTranspose or
 * conv2dKernelGradient) on the device's threads; for dtypes that wrap at 32 bits (`wrapped`), the
 * reference kernel's loop. Returns the result's data, or a Promise of it (threads/run.js).
 */
export function runGroups(op, inputs, output, attrs, wrapped, device) {
    if (wrapped) {
        return getReferenceKernel(op)(inputs, attrs, output);
    }
    const [a, b] = inputs.map(plain);
    const out = plain(output);
    switch (op) {
        case "conv2dTranspose":
            return runJob(device, "transposeGroups", { "x": a, "kernel": b, "output": out, attrs }, output.data);
        case "conv2dKernelGradient":
            return runJob(device, "kernelGradientGroups", { "x": a, "gradient": b, "output": out, attrs }, output.data);
        default: {
            const epilogue = op === "conv2dBias" ? { "bias": inputs[2].data, "dtype": output.dtype, "relu": attrs.activation === "relu" } : null;
            return runJob(device, "convolveGroups", { "x": a, "kernel": b, "output": out, attrs, epilogue }, output.data);
        }
    }
}
