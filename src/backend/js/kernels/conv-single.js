// conv2d and conv2dBias with sums in float32 (their `accumulate` "float32", the compile option of
// that name): every product and every addition rounded to float32, from +0, in the reference's
// order (kernel row, kernel column, input channel of the group), so the results are the
// reference's bit for bit. One element at a time, for any number of groups: "js" is the reference
// here, not the fast backend ("wasm" sums four channels to a SIMD value: wasm/kernels/conv.js).

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { put } from "./blocks.js";

/**
 * The result rows [rowStart, rowEnd) (a row is one image's result row, batch after batch) of
 * conv2d of x by kernel ({ data, shape }) into output.data; `epilogue` null, or conv2dBias's
 * { bias, round, relu } (blocks.js).
 */
export function convolveSingle(x, kernel, output, attrs, epilogue, rowStart, rowEnd) {
    const [, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels, outChannels] = kernel.shape;
    const [, outHeight, outWidth] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const groupOutputs = outChannels / attrs.groups;
    const round = Math.fround;
    for (let row = rowStart; row < rowEnd; row++) {
        const b = Math.floor(row / outHeight);
        const oh = row - b * outHeight;
        let index = row * outWidth * outChannels;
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
                            sum = round(sum + round(x.data[xOffset + c] * kernel.data[kernelOffset + c * outChannels]));
                        }
                    }
                }
                put(output.data, index++, o, sum, epilogue);
            }
        }
    }
    return output.data;
}
