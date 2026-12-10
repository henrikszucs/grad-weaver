// conv2dKernelGradient of several groups, for the "js" kernels (conv-groups.js has the rule and the
// other two convolutions): each result element sums over the batch and the result positions
// whose input is inside the image, in the reference's order, in doubles from +0, so the results
// are bit for bit the reference's. A block of 16 output channels of one tap and one channel of
// the group is summed together, position by position; in a depthwise convolution of one output a
// channel, each output channel reads its own input channel. On the device's threads where it has
// several: a unit is such a block.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { defineJob } from "../threads/jobs.js";

// The output channels of a unit of a kernel gradient.
const BLOCK = 16;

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

defineJob("kernelGradientGroups", {
    "units": kernelGradientUnits,
    "work": (job) => sizeOf(job.gradient.shape) * job.attrs.size[0] * job.attrs.size[1] * (job.x.shape[3] / job.attrs.groups),
    "run": (job, start, end) => kernelGradientGroups(job.x, job.gradient, job.output, job.attrs, start, end)
});
