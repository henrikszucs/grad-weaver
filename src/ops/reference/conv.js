// Reference kernels of the convolutions (ops/definitions/conv.js). Images are
// [batch, height, width, channels], kernels [height, width, in / groups, out]. Each result
// element is summed in double precision, in a fixed order, and rounded once when stored; padding
// adds nothing. 32-bit integers wrap as they go, as in matmul. Tap (i, j) is i * dilationDown
// rows and j * dilationAcross columns from the kernel's first; with groups, output channel o sums
// over the input channels of its group only, the group's own channel cl being kernel channel cl.

import { convolutionPadding } from "../definitions/conv.js";
import { sumsInFloat32 } from "../definitions/linalg.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { wrapsAt32Bits } from "./util.js";

// Order: kernel row, kernel column, input channel (of the group).
defineReferenceKernel("conv2d", ([x, kernel], attrs, output) => {
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels, outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const groupOutputs = outChannels / attrs.groups;
    const wrapped = wrapsAt32Bits(output.dtype);
    // accumulate "float32": each product and each addition rounded to float32 (linalg.js ACCUMULATE).
    const single = sumsInFloat32(attrs, output.dtype);
    const round = Math.fround;
    const result = allocate(output);
    let index = 0;
    for (let b = 0; b < batch; b++) {
        for (let oh = 0; oh < outHeight; oh++) {
            for (let ow = 0; ow < outWidth; ow++) {
                for (let o = 0; o < outChannels; o++) {
                    const first = Math.floor(o / groupOutputs) * groupChannels;
                    let sum = 0;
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
                            const xOffset = ((b * height + ih) * width + iw) * inChannels + first;
                            const kernelOffset = (i * kernelWidth + j) * groupChannels * outChannels + o;
                            for (let c = 0; c < groupChannels; c++) {
                                const a = x.data[xOffset + c];
                                const w = kernel.data[kernelOffset + c * outChannels];
                                if (single) {
                                    sum = round(sum + round(a * w));
                                } else {
                                    sum = wrapped ? (sum + Math.imul(a, w)) | 0 : sum + a * w;
                                }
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
// convolution's input shape. Order: kernel row, kernel column, output channel (of the group).
defineReferenceKernel("conv2dTranspose", ([x, kernel], attrs, output) => {
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels] = kernel.shape;
    const [, height, width, channels] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const groupOutputs = outChannels / attrs.groups;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let b = 0; b < batch; b++) {
        for (let h = 0; h < height; h++) {
            for (let w = 0; w < width; w++) {
                for (let c = 0; c < channels; c++) {
                    const own = c % groupChannels;
                    const first = Math.floor(c / groupChannels) * groupOutputs;
                    let sum = 0;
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
                            const xOffset = ((b * inHeight + oh) * inWidth + ow) * outChannels + first;
                            const kernelOffset = ((i * kernelWidth + j) * groupChannels + own) * outChannels + first;
                            for (let o = 0; o < groupOutputs; o++) {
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
    const [kernelHeight, kernelWidth, groupChannels] = output.shape;
    const [top, left] = convolutionPadding(height, width, attrs.size, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const groupOutputs = outChannels / attrs.groups;
    const wrapped = wrapsAt32Bits(output.dtype);
    const result = allocate(output);
    let index = 0;
    for (let i = 0; i < kernelHeight; i++) {
        for (let j = 0; j < kernelWidth; j++) {
            for (let cl = 0; cl < groupChannels; cl++) {
                for (let o = 0; o < outChannels; o++) {
                    const c = Math.floor(o / groupOutputs) * groupChannels + cl;
                    let sum = 0;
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
