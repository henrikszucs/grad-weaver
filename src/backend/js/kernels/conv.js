// "js" kernels of the three convolution ops, and of the composite conv2dBias. They sum blocks of
// 4 results by 4 channels in local variables (conv-blocks.js, kernel-gradient.js), on the
// device's threads where it has several (threads/); for dtypes that wrap at 32 bits, a row of
// channels at a time, wrapping as they go (Math.imul). Each result element gets its additions in
// the order and precision of the reference kernel, so the results are bit for bit the same.
// A convolution of several groups runs the reference's loop (grouped()).

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import "../../../ops/definitions/index.js";
import { getReferenceKernel } from "../../../ops/reference/index.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { registerKernel } from "../../kernels.js";
import { defineJob } from "../threads/jobs.js";
import { runJob } from "../threads/run.js";
import { epilogueOf, put } from "./blocks.js";
import { convolveBlocks, transposeBlocks } from "./conv-blocks.js";
import { kernelGradientBlocks, kernelGradientUnits } from "./kernel-gradient.js";

// The work of the convolutions that the device's threads share. conv2d and conv2dBias: { x,
// kernel, output: { data, shape }, attrs, epilogue }, a unit a result row.
defineJob("convolve", {
    "units": (job) => job.output.shape[0] * job.output.shape[1],
    "work": (job) => sizeOf(job.output.shape) * sizeOf(job.kernel.shape.slice(0, 3)),
    "run": (job, start, end) => convolveBlocks(job.x, job.kernel, job.output, job.attrs, epilogueOf(job), start, end)
});
// conv2dTranspose: { x, kernel, output, attrs }, a unit a result row.
defineJob("convolveTranspose", {
    "units": (job) => job.output.shape[0] * job.output.shape[1],
    "work": (job) => sizeOf(job.output.shape) * job.kernel.shape[0] * job.kernel.shape[1] * job.kernel.shape[3],
    "run": (job, start, end) => transposeBlocks(job.x, job.kernel, job.output, job.attrs, start, end)
});
// conv2dKernelGradient: { x, gradient, output, attrs }, a unit a tap's block of 4 input channels.
defineJob("kernelGradient", {
    "units": (job) => kernelGradientUnits(job.x, job.attrs),
    "work": (job) => sizeOf(job.gradient.shape) * job.attrs.size[0] * job.attrs.size[1] * job.x.shape[3],
    "run": (job, start, end) => kernelGradientBlocks(job.x, job.gradient, job.output, job.attrs, start, end)
});

// Adds scale times values[offset, offset + sums.length) into sums, wrapping at 32 bits.
function addScaled(sums, scale, values, offset) {
    for (let k = 0; k < sums.length; k++) {
        sums[k] = (sums[k] + Math.imul(scale, values[offset + k])) | 0;
    }
}

// conv2d, wrapping: for each result pixel, the output channels; adds in the order kernel row,
// kernel column, input channel.
function convolveRows(x, kernel, output, attrs) {
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const sums = new Float64Array(outChannels);
    for (let b = 0; b < batch; b++) {
        for (let oh = 0; oh < outHeight; oh++) {
            for (let ow = 0; ow < outWidth; ow++) {
                sums.fill(0);
                for (let i = 0; i < kernelHeight; i++) {
                    const ih = oh * down + i * dilationDown - top;
                    if (ih < 0 || ih >= height) {
                        continue;
                    }
                    for (let j = 0; j < kernelWidth; j++) {
                        const iw = ow * across + j * dilationAcross - left;
                        if (iw < 0 || iw >= width) {
                            continue;
                        }
                        const xOffset = ((b * height + ih) * width + iw) * inChannels;
                        const kernelOffset = (i * kernelWidth + j) * inChannels * outChannels;
                        for (let c = 0; c < inChannels; c++) {
                            addScaled(sums, x.data[xOffset + c], kernel.data, kernelOffset + c * outChannels);
                        }
                    }
                }
                output.data.set(sums, ((b * outHeight + oh) * outWidth + ow) * outChannels);
            }
        }
    }
    return output.data;
}

// conv2dTranspose, wrapping: for each result pixel, the input channels; adds in the order kernel
// row, kernel column, output channel.
function transposeRows(x, kernel, output, attrs) {
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const sums = new Float64Array(channels);
    for (let b = 0; b < batch; b++) {
        for (let h = 0; h < height; h++) {
            for (let w = 0; w < width; w++) {
                sums.fill(0);
                for (let i = 0; i < kernelHeight; i++) {
                    const shiftedH = h + top - i * dilationDown;
                    const oh = shiftedH / down;
                    if (shiftedH < 0 || !Number.isInteger(oh) || oh >= inHeight) {
                        continue;
                    }
                    for (let j = 0; j < kernelWidth; j++) {
                        const shiftedW = w + left - j * dilationAcross;
                        const ow = shiftedW / across;
                        if (shiftedW < 0 || !Number.isInteger(ow) || ow >= inWidth) {
                            continue;
                        }
                        const xOffset = ((b * inHeight + oh) * inWidth + ow) * outChannels;
                        const kernelOffset = (i * kernelWidth + j) * channels * outChannels;
                        for (let o = 0; o < outChannels; o++) {
                            const scale = x.data[xOffset + o];
                            for (let c = 0; c < channels; c++) {
                                sums[c] = (sums[c] + Math.imul(scale, kernel.data[kernelOffset + c * outChannels + o])) | 0;
                            }
                        }
                    }
                }
                output.data.set(sums, ((b * height + h) * width + w) * channels);
            }
        }
    }
    return output.data;
}

// conv2dKernelGradient, wrapping: for each kernel position and input channel, the output
// channels; adds in the order batch, result row, result column.
function kernelGradientRows(x, gradient, output, attrs) {
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = attrs.size;
    const [top, left] = convolutionPadding(height, width, attrs.size, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const sums = new Float64Array(outChannels);
    for (let i = 0; i < kernelHeight; i++) {
        for (let j = 0; j < kernelWidth; j++) {
            for (let c = 0; c < inChannels; c++) {
                sums.fill(0);
                for (let b = 0; b < batch; b++) {
                    for (let oh = 0; oh < outHeight; oh++) {
                        const ih = oh * down + i * dilationDown - top;
                        if (ih < 0 || ih >= height) {
                            continue;
                        }
                        for (let ow = 0; ow < outWidth; ow++) {
                            const iw = ow * across + j * dilationAcross - left;
                            if (iw < 0 || iw >= width) {
                                continue;
                            }
                            const scale = x.data[((b * height + ih) * width + iw) * inChannels + c];
                            addScaled(sums, scale, gradient.data, ((b * outHeight + oh) * outWidth + ow) * outChannels);
                        }
                    }
                }
                output.data.set(sums, ((i * kernelWidth + j) * inChannels + c) * outChannels);
            }
        }
    }
    return output.data;
}

// A convolution of several groups: the reference kernel's loop; for conv2dBias, conv2d's, then
// the bias added and the activation applied as put() stores them.
function grouped(op, inputs, output, attrs) {
    const result = getReferenceKernel(op === "conv2dBias" ? "conv2d" : op)(inputs.slice(0, 2), attrs, output);
    if (op === "conv2dBias") {
        const epilogue = epilogueOf({ "epilogue": { "bias": inputs[2].data, "dtype": output.dtype, "relu": attrs.activation === "relu" } });
        const channels = output.shape[3];
        for (let index = 0; index < result.length; index++) {
            put(result, index, index % channels, result[index], epilogue);
        }
    }
    return result;
}

// A kernel of a convolution: run(inputs, output, attrs, wrapped, device) for one group.
function convolutionKernel(op, name, run, dtypes = undefined) {
    registerKernel({
        op,
        "backend": "js",
        name,
        dtypes,
        "cost": () => 0.25,
        "create": (node, device) => {
            const wrapped = wrapsAt32Bits(node.output.dtype);
            return { "run": (inputs, output) => (node.attrs.groups > 1 ? grouped(op, inputs, output, node.attrs) : run(inputs, output, node.attrs, wrapped, device)) };
        }
    });
}

// An operand of a convolution job (threads/jobs.js): its data and shape.
const plain = ({ data, shape }) => ({ data, shape });

convolutionKernel("conv2d", "js.conv2d.rows", ([x, kernel], output, attrs, wrapped, device) => (wrapped
    ? convolveRows(x, kernel, output, attrs)
    : runJob(device, "convolve", { "x": plain(x), "kernel": plain(kernel), "output": plain(output), attrs, "epilogue": null }, output.data)));

// conv2dBias, a composite op: conv2d as js.conv2d.rows computes it, rounded as conv2d stores it,
// then the bias added and rounded as add stores it, then relu; bit for bit its decomposition.
convolutionKernel("conv2dBias", "js.conv2dBias.rows", ([x, kernel, bias], output, attrs, wrapped, device) => runJob(device, "convolve", {
    "x": plain(x),
    "kernel": plain(kernel),
    "output": plain(output),
    attrs,
    "epilogue": { "bias": bias.data, "dtype": output.dtype, "relu": attrs.activation === "relu" }
}, output.data), ["float32", "float64"]);

convolutionKernel("conv2dTranspose", "js.conv2dTranspose.rows", ([x, kernel], output, attrs, wrapped, device) => (wrapped
    ? transposeRows(x, kernel, output, attrs)
    : runJob(device, "convolveTranspose", { "x": plain(x), "kernel": plain(kernel), "output": plain(output), attrs }, output.data)));

convolutionKernel("conv2dKernelGradient", "js.conv2dKernelGradient.rows", ([x, gradient], output, attrs, wrapped, device) => (wrapped
    ? kernelGradientRows(x, gradient, output, attrs)
    : runJob(device, "kernelGradient", { "x": plain(x), "gradient": plain(gradient), "output": plain(output), attrs }, output.data)));
