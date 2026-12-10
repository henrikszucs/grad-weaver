// conv2dKernelGradient of several groups, for the "js" kernels (conv-groups.js has the rule and the
// other two convolutions): each result element sums over the batch and the result positions
// whose input is inside the image, in the reference's order, in doubles from +0, so the results
// are bit for bit the reference's. A block of 16 output channels of one tap and one channel of
// the group is summed together, position by position; in a depthwise convolution of one output a
// channel, each output channel reads its own input channel. On the device's threads where it has
// several: a unit is such a block.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { defineJob } from "../../cpu/threads/jobs.js";
import { convolutionWork, tapWindow } from "../../cpu/conv-work.js";

// The output channels of a unit of a kernel gradient.
const BLOCK = 16;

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
    const padding = convolutionPadding(height, width, attrs.size, attrs);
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
        const { rowOffset, columnOffset, ohStart, ohEnd, owStart, owEnd } = tapWindow(i, j, x.shape, gradient.shape, padding, attrs);
        sums.fill(0);
        for (let b = 0; b < batch; b++) {
            for (let oh = ohStart; oh < ohEnd; oh++) {
                const ih = oh * down + rowOffset;
                for (let ow = owStart; ow < owEnd; ow++) {
                    const iw = ow * across + columnOffset;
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
    "work": (job) => convolutionWork("conv2dKernelGradient", [job.x.shape, job.gradient.shape], job.output.shape, job.attrs),
    "run": (job, start, end) => kernelGradientGroups(job.x, job.gradient, job.output, job.attrs, start, end)
});
