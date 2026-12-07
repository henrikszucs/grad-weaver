// conv2dKernelGradient of the "js" kernels in register blocks: for each tap, up to 4 input
// channels by 4 output channels of the result summed in 16 local variables over the batch and
// every result position whose input is inside the image, in the reference's order (batch, result
// row, result column), in doubles from +0. Positions whose input falls outside are skipped, as
// the reference skips them, so the results are bit for bit the reference's. Not for dtypes that
// wrap at 32 bits, nor for more than one group.

import { convolutionPadding } from "../../../ops/definitions/conv.js";

// The positions [start, end) of a result axis of `count` whose input, position * stride + offset,
// is inside [0, size).
function inside(count, stride, offset, size) {
    return [Math.max(0, Math.ceil(-offset / stride)), Math.min(count, Math.floor((size - 1 - offset) / stride) + 1)];
}

// Stores the first `count` of a block row's four sums.
function storeRow(result, index, count, a, b, c, d) {
    result[index] = a;
    if (count > 1) {
        result[index + 1] = b;
    }
    if (count > 2) {
        result[index + 2] = c;
    }
    if (count > 3) {
        result[index + 3] = d;
    }
}

// The units of work of a kernel gradient: each tap's blocks of 4 input channels.
export function kernelGradientUnits(x, attrs) {
    return attrs.size[0] * attrs.size[1] * Math.ceil(x.shape[3] / 4);
}

/**
 * The gradient of conv2d with respect to its kernel: x [batch, height, width, in] and gradient
 * [batch, outHeight, outWidth, out] into output.data [kh, kw, in, out]. Channels past the last of
 * a block read the last one again, and are not stored. Only the units [unitStart, unitEnd) are
 * computed (see kernelGradientUnits()), so that threads can share them.
 */
export function kernelGradientBlocks(x, gradient, output, attrs, unitStart = 0, unitEnd = kernelGradientUnits(x, attrs)) {
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [, kernelWidth] = attrs.size;
    const [top, left] = convolutionPadding(height, width, attrs.size, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const xs = x.data;
    const gs = gradient.data;
    const result = output.data;
    // From one position to the next, and from one result row to the next.
    const xStep = across * inChannels;
    const xRowStep = down * width * inChannels;
    const gRowStep = outWidth * outChannels;
    const channelBlocks = Math.ceil(inChannels / 4);
    for (let unit = unitStart; unit < unitEnd; unit++) {
        const tap = Math.floor(unit / channelBlocks);
        const i = Math.floor(tap / kernelWidth);
        const j = tap % kernelWidth;
        const c = (unit % channelBlocks) * 4;
        // Tap (i, j)'s input of result (oh, ow), offset from (oh * down, ow * across).
        const rowOffset = i * dilationDown - top;
        const columnOffset = j * dilationAcross - left;
        const [ohStart, ohEnd] = inside(outHeight, down, rowOffset, height);
        const [owStart, owEnd] = inside(outWidth, across, columnOffset, width);
        const rows = Math.min(4, inChannels - c);
        const x1 = Math.min(1, rows - 1), x2 = Math.min(2, rows - 1), x3 = Math.min(3, rows - 1);
        for (let o = 0; o < outChannels; o += 4) {
            const columns = Math.min(4, outChannels - o);
            const g1 = Math.min(1, columns - 1), g2 = Math.min(2, columns - 1), g3 = Math.min(3, columns - 1);
            let s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
            let s20 = 0, s21 = 0, s22 = 0, s23 = 0, s30 = 0, s31 = 0, s32 = 0, s33 = 0;
            for (let b = 0; b < batch; b++) {
                let xRow = ((b * height + ohStart * down + rowOffset) * width + owStart * across + columnOffset) * inChannels + c;
                let gRow = ((b * outHeight + ohStart) * outWidth + owStart) * outChannels + o;
                for (let oh = ohStart; oh < ohEnd; oh++, xRow += xRowStep, gRow += gRowStep) {
                    for (let ow = owStart, xi = xRow, gi = gRow; ow < owEnd; ow++, xi += xStep, gi += outChannels) {
                        const v0 = xs[xi], v1 = xs[xi + x1], v2 = xs[xi + x2], v3 = xs[xi + x3];
                        const y0 = gs[gi], y1 = gs[gi + g1], y2 = gs[gi + g2], y3 = gs[gi + g3];
                        s00 += v0 * y0; s01 += v0 * y1; s02 += v0 * y2; s03 += v0 * y3;
                        s10 += v1 * y0; s11 += v1 * y1; s12 += v1 * y2; s13 += v1 * y3;
                        s20 += v2 * y0; s21 += v2 * y1; s22 += v2 * y2; s23 += v2 * y3;
                        s30 += v3 * y0; s31 += v3 * y1; s32 += v3 * y2; s33 += v3 * y3;
                    }
                }
            }
            const index = ((i * kernelWidth + j) * inChannels + c) * outChannels + o;
            storeRow(result, index, columns, s00, s01, s02, s03);
            if (rows > 1) {
                storeRow(result, index + outChannels, columns, s10, s11, s12, s13);
            }
            if (rows > 2) {
                storeRow(result, index + 2 * outChannels, columns, s20, s21, s22, s23);
            }
            if (rows > 3) {
                storeRow(result, index + 3 * outChannels, columns, s30, s31, s32, s33);
            }
        }
    }
    return result;
}
