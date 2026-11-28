// Reference kernels of the convolutions (ops/definitions/conv.js). Images are
// [batch, height, width, channels], kernels [height, width, in, out]. Each result element is
// summed in double precision, in a fixed order, and rounded once when stored; padding adds
// nothing. 32-bit integers wrap as they go, as in matmul.

import { convolutionPadding } from "../definitions/conv.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { wrapsAt32Bits } from "./util.js";

// Order: kernel row, kernel column, input channel.
defineReferenceKernel("conv2d", ([x, kernel], attrs, output) => {
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let b = 0; b < batch; b++) {
        for (let oh = 0; oh < outHeight; oh++) {
            for (let ow = 0; ow < outWidth; ow++) {
                for (let o = 0; o < outChannels; o++) {
                    let sum = 0;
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
                            const kernelOffset = (i * kernelWidth + j) * inChannels * outChannels + o;
                            for (let c = 0; c < inChannels; c++) {
                                const a = x.data[xOffset + c];
                                const w = kernel.data[kernelOffset + c * outChannels];
                                sum = wrapped ? (sum + Math.imul(a, w)) | 0 : sum + a * w;
                            }
                        }
                    }
                    result[index++] = sum;
                }
            }
        }
    }
    return result;
});

// x is what a convolution gave, [batch, outHeight, outWidth, out]; the result has the
// convolution's input shape. Order: kernel row, kernel column, output channel.
defineReferenceKernel("conv2dTranspose", ([x, kernel], attrs, output) => {
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let b = 0; b < batch; b++) {
        for (let h = 0; h < height; h++) {
            for (let w = 0; w < width; w++) {
                for (let c = 0; c < channels; c++) {
                    let sum = 0;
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
                            const kernelOffset = ((i * kernelWidth + j) * channels + c) * outChannels;
                            for (let o = 0; o < outChannels; o++) {
                                const a = x.data[xOffset + o];
                                const k = kernel.data[kernelOffset + o];
                                sum = wrapped ? (sum + Math.imul(a, k)) | 0 : sum + a * k;
                            }
                        }
                    }
                    result[index++] = sum;
                }
            }
        }
    }
    return result;
});

// x is the convolution's input, gradient its result's; the result has the kernel's shape.
// Order: batch, result row, result column.
defineReferenceKernel("conv2dKernelGradient", ([x, gradient], attrs, output) => {
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = attrs.size;
    const [top, left] = convolutionPadding(height, width, attrs.size, attrs);
    const [down, across] = attrs.strides;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let i = 0; i < kernelHeight; i++) {
        for (let j = 0; j < kernelWidth; j++) {
            for (let c = 0; c < inChannels; c++) {
                for (let o = 0; o < outChannels; o++) {
                    let sum = 0;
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
                                const a = x.data[((b * height + ih) * width + iw) * inChannels + c];
                                const g = gradient.data[((b * outHeight + oh) * outWidth + ow) * outChannels + o];
                                sum = wrapped ? (sum + Math.imul(a, g)) | 0 : sum + a * g;
                            }
                        }
                    }
                    result[index++] = sum;
                }
            }
        }
    }
    return result;
});
