// "js" kernels of the three convolution ops, and of the composite conv2dBias, a row of channels
// at a time: each sums a row of channels at once in a row of doubles that is then stored, with
// memory walked in order. Each result element still gets its additions in the order and
// precision of the reference kernel, so the results are bit-for-bit the same.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import "../../../ops/definitions/index.js";
import { wrapsAt32Bits } from "../../../ops/reference/util.js";
import { registerKernel } from "../../kernels.js";

// Adds scale times values[offset, offset + sums.length) into sums.
function addScaled(sums, scale, values, offset, wrapped) {
    if (wrapped) {
        for (let k = 0; k < sums.length; k++) {
            sums[k] = (sums[k] + Math.imul(scale, values[offset + k])) | 0;
        }
    } else {
        for (let k = 0; k < sums.length; k++) {
            sums[k] += scale * values[offset + k];
        }
    }
}

// conv2d: for each result pixel, the output channels; adds in the order kernel row, kernel
// column, input channel. `store(sums, offset)` stores the channels of a pixel.
function convolveRows(x, kernel, output, attrs, wrapped, store) {
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const sums = new Float64Array(outChannels);
    for (let b = 0; b < batch; b++) {
        for (let oh = 0; oh < outHeight; oh++) {
            for (let ow = 0; ow < outWidth; ow++) {
                sums.fill(0);
                for (let i = 0; i < kernelHeight; i++) {
                    const ih = oh * down + i - top;
                    if (ih < 0 || ih >= height) {
                        continue;
                    }
                    for (let j = 0; j < kernelWidth; j++) {
                        const iw = ow * across + j - left;
                        if (iw < 0 || iw >= width) {
                            continue;
                        }
                        const xOffset = ((b * height + ih) * width + iw) * inChannels;
                        const kernelOffset = (i * kernelWidth + j) * inChannels * outChannels;
                        for (let c = 0; c < inChannels; c++) {
                            addScaled(sums, x.data[xOffset + c], kernel.data, kernelOffset + c * outChannels, wrapped);
                        }
                    }
                }
                store(sums, ((b * outHeight + oh) * outWidth + ow) * outChannels);
            }
        }
    }
    return output.data;
}

registerKernel({
    "op": "conv2d",
    "backend": "js",
    "name": "js.conv2d.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        return { "run": ([x, kernel], output) => convolveRows(x, kernel, output, node.attrs, wrapped, (sums, offset) => output.data.set(sums, offset)) };
    }
});

// conv2dBias, a composite op: conv2d as js.conv2d.rows computes it, rounded as conv2d stores it,
// then the bias added and rounded as add stores it, then relu; bit for bit its decomposition.
registerKernel({
    "op": "conv2dBias",
    "backend": "js",
    "name": "js.conv2dBias.rows",
    "dtypes": ["float32", "float64"],
    "cost": () => 0.25,
    "create": (node) => {
        const round = node.output.dtype === "float32" ? Math.fround : (value) => value;
        const relu = node.attrs.activation === "relu";
        return {
            "run": ([x, kernel, bias], output) => convolveRows(x, kernel, output, node.attrs, false, (sums, offset) => {
                for (let c = 0; c < sums.length; c++) {
                    const value = round(round(sums[c]) + bias.data[c]);
                    output.data[offset + c] = relu && value < 0 ? 0 : value;
                }
            })
        };
    }
});

// conv2dTranspose: for each result pixel, the input channels; adds in the order kernel row,
// kernel column, output channel.
registerKernel({
    "op": "conv2dTranspose",
    "backend": "js",
    "name": "js.conv2dTranspose.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        return {
            "run": ([x, kernel], output) => {
                const [batch, inHeight, inWidth, outChannels] = x.shape;
                const [kernelHeight, kernelWidth, channels] = kernel.shape;
                const [, height, width] = output.shape;
                const [top, left] = convolutionPadding(height, width, kernel.shape, node.attrs);
                const [down, across] = node.attrs.strides;
                const sums = new Float64Array(channels);
                const result = output.data;
                for (let b = 0; b < batch; b++) {
                    for (let h = 0; h < height; h++) {
                        for (let w = 0; w < width; w++) {
                            sums.fill(0);
                            for (let i = 0; i < kernelHeight; i++) {
                                const shiftedH = h + top - i;
                                const oh = shiftedH / down;
                                if (shiftedH < 0 || !Number.isInteger(oh) || oh >= inHeight) {
                                    continue;
                                }
                                for (let j = 0; j < kernelWidth; j++) {
                                    const shiftedW = w + left - j;
                                    const ow = shiftedW / across;
                                    if (shiftedW < 0 || !Number.isInteger(ow) || ow >= inWidth) {
                                        continue;
                                    }
                                    const xOffset = ((b * inHeight + oh) * inWidth + ow) * outChannels;
                                    const kernelOffset = (i * kernelWidth + j) * channels * outChannels;
                                    for (let o = 0; o < outChannels; o++) {
                                        const scale = x.data[xOffset + o];
                                        for (let c = 0; c < channels; c++) {
                                            const k = kernel.data[kernelOffset + c * outChannels + o];
                                            sums[c] = wrapped ? (sums[c] + Math.imul(scale, k)) | 0 : sums[c] + scale * k;
                                        }
                                    }
                                }
                            }
                            result.set(sums, ((b * height + h) * width + w) * channels);
                        }
                    }
                }
                return result;
            }
        };
    }
});

// conv2dKernelGradient: for each kernel position and input channel, the output channels; adds
// in the order batch, result row, result column.
registerKernel({
    "op": "conv2dKernelGradient",
    "backend": "js",
    "name": "js.conv2dKernelGradient.rows",
    "cost": () => 0.25,
    "create": (node) => {
        const wrapped = wrapsAt32Bits(node.output.dtype);
        return {
            "run": ([x, gradient], output) => {
                const [batch, height, width, inChannels] = x.shape;
                const [, outHeight, outWidth, outChannels] = gradient.shape;
                const [kernelHeight, kernelWidth] = node.attrs.size;
                const [top, left] = convolutionPadding(height, width, node.attrs.size, node.attrs);
                const [down, across] = node.attrs.strides;
                const sums = new Float64Array(outChannels);
                const result = output.data;
                for (let i = 0; i < kernelHeight; i++) {
                    for (let j = 0; j < kernelWidth; j++) {
                        for (let c = 0; c < inChannels; c++) {
                            sums.fill(0);
                            for (let b = 0; b < batch; b++) {
                                for (let oh = 0; oh < outHeight; oh++) {
                                    const ih = oh * down + i - top;
                                    if (ih < 0 || ih >= height) {
                                        continue;
                                    }
                                    for (let ow = 0; ow < outWidth; ow++) {
                                        const iw = ow * across + j - left;
                                        if (iw < 0 || iw >= width) {
                                            continue;
                                        }
                                        const scale = x.data[((b * height + ih) * width + iw) * inChannels + c];
                                        addScaled(sums, scale, gradient.data, ((b * outHeight + oh) * outWidth + ow) * outChannels, wrapped);
                                    }
                                }
                            }
                            result.set(sums, ((i * kernelWidth + j) * inChannels + c) * outChannels);
                        }
                    }
                }
                return result;
            }
        };
    }
});
