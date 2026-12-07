// conv2d and conv2dTranspose of the "js" kernels in register blocks: 4 neighbouring results of a
// row by 4 channels, summed in 16 local variables, so that each value read feeds four
// multiply-adds. Each result element gets its terms in the reference's order (taps by kernel row,
// then column; then channels ascending), in doubles from +0, and a tap that falls outside the
// input is skipped, never added as a zero (zero times an infinity is NaN): bit for bit the
// reference. Where only some of a block's results see a tap (at a border, or with strides), each
// of them sums that tap on its own. Not for dtypes that wrap at 32 bits, nor for more than one
// group.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { put } from "./blocks.js";

// Stores the first `count` of a block row's four sums.
function putRow(result, index, column, count, a, b, c, d, epilogue) {
    put(result, index, column, a, epilogue);
    if (count > 1) {
        put(result, index + 1, column + 1, b, epilogue);
    }
    if (count > 2) {
        put(result, index + 2, column + 2, c, epilogue);
    }
    if (count > 3) {
        put(result, index + 3, column + 3, d, epilogue);
    }
}

// A block of up to 4 results by up to 4 channels. For each of its taps t, inputs[4t + p] is the
// index of result p's first input term, or -1 where result p does not see the tap (or is past
// the end of the row), and weights[t] + offset the index of the tap's first weight. A tap's terms
// n < count read inputs at x + n and weights at w + n * kStep; the channels' weights are wStep
// apart. Channels past the last read the last one's weights again and are not stored.
function block(xs, ks, taps, inputs, weights, offset, count, kStep, wStep, pixels, channels, result, index, pixelStep, epilogue, column) {
    let s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    let s20 = 0, s21 = 0, s22 = 0, s23 = 0, s30 = 0, s31 = 0, s32 = 0, s33 = 0;
    const w1 = Math.min(1, channels - 1) * wStep, w2 = Math.min(2, channels - 1) * wStep, w3 = Math.min(3, channels - 1) * wStep;
    for (let t = 0; t < taps; t++) {
        const x0 = inputs[4 * t], x1 = inputs[4 * t + 1], x2 = inputs[4 * t + 2], x3 = inputs[4 * t + 3];
        const w = weights[t] + offset;
        if (x0 >= 0 && x1 >= 0 && x2 >= 0 && x3 >= 0) {
            for (let n = 0, k = w; n < count; n++, k += kStep) {
                const v0 = xs[x0 + n], v1 = xs[x1 + n], v2 = xs[x2 + n], v3 = xs[x3 + n];
                const y0 = ks[k], y1 = ks[k + w1], y2 = ks[k + w2], y3 = ks[k + w3];
                s00 += v0 * y0; s01 += v0 * y1; s02 += v0 * y2; s03 += v0 * y3;
                s10 += v1 * y0; s11 += v1 * y1; s12 += v1 * y2; s13 += v1 * y3;
                s20 += v2 * y0; s21 += v2 * y1; s22 += v2 * y2; s23 += v2 * y3;
                s30 += v3 * y0; s31 += v3 * y1; s32 += v3 * y2; s33 += v3 * y3;
            }
            continue;
        }
        // The results that see this tap sum it on their own.
        if (x0 >= 0) {
            for (let n = 0, k = w; n < count; n++, k += kStep) {
                const v = xs[x0 + n];
                s00 += v * ks[k]; s01 += v * ks[k + w1]; s02 += v * ks[k + w2]; s03 += v * ks[k + w3];
            }
        }
        if (x1 >= 0) {
            for (let n = 0, k = w; n < count; n++, k += kStep) {
                const v = xs[x1 + n];
                s10 += v * ks[k]; s11 += v * ks[k + w1]; s12 += v * ks[k + w2]; s13 += v * ks[k + w3];
            }
        }
        if (x2 >= 0) {
            for (let n = 0, k = w; n < count; n++, k += kStep) {
                const v = xs[x2 + n];
                s20 += v * ks[k]; s21 += v * ks[k + w1]; s22 += v * ks[k + w2]; s23 += v * ks[k + w3];
            }
        }
        if (x3 >= 0) {
            for (let n = 0, k = w; n < count; n++, k += kStep) {
                const v = xs[x3 + n];
                s30 += v * ks[k]; s31 += v * ks[k + w1]; s32 += v * ks[k + w2]; s33 += v * ks[k + w3];
            }
        }
    }
    putRow(result, index, column, channels, s00, s01, s02, s03, epilogue);
    if (pixels > 1) {
        putRow(result, index + pixelStep, column, channels, s10, s11, s12, s13, epilogue);
    }
    if (pixels > 2) {
        putRow(result, index + 2 * pixelStep, column, channels, s20, s21, s22, s23, epilogue);
    }
    if (pixels > 3) {
        putRow(result, index + 3 * pixelStep, column, channels, s30, s31, s32, s33, epilogue);
    }
}

// Every block of the rows [rowStart, rowEnd) of a result [batch, height, width, channels], a row
// being b * height + h. For each 4 results of a row (fewer at its end), `locate(b, h, w, pixels)`
// finds the taps they see and returns their number; `run(taps, pixels, c, channels, index)` then
// computes each block of their channels.
function eachBlock([, height, width, channels], locate, run, rowStart, rowEnd) {
    for (let row = rowStart; row < rowEnd; row++) {
        const b = Math.floor(row / height);
        const h = row % height;
        for (let w = 0; w < width; w += 4) {
            const pixels = Math.min(4, width - w);
            const taps = locate(b, h, w, pixels);
            for (let c = 0; c < channels; c += 4) {
                run(taps, pixels, c, Math.min(4, channels - c), (row * width + w) * channels + c);
            }
        }
    }
}

/**
 * conv2d of x [batch, height, width, in] with kernel [kh, kw, in, out] into output.data, whose
 * shape is output.shape. `epilogue` is null, or { bias, round, relu } for conv2dBias. Only the
 * result rows [rowStart, rowEnd) are computed, a row being b * outHeight + oh.
 */
export function convolveBlocks(x, kernel, output, attrs, epilogue, rowStart = 0, rowEnd = output.shape[0] * output.shape[1]) {
    const [, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const inputs = new Int32Array(4 * kernelHeight * kernelWidth);
    const weights = new Int32Array(kernelHeight * kernelWidth);
    // Result (oh, ow + p) reads the input at (oh * down + i * dilationDown - top,
    // (ow + p) * across + j * dilationAcross - left).
    const locate = (b, oh, ow, pixels) => {
        let taps = 0;
        for (let i = 0; i < kernelHeight; i++) {
            const ih = oh * down + i * dilationDown - top;
            if (ih < 0 || ih >= height) {
                continue;
            }
            for (let j = 0; j < kernelWidth; j++) {
                let seen = false;
                for (let p = 0; p < 4; p++) {
                    const iw = (ow + p) * across + j * dilationAcross - left;
                    const inside = p < pixels && iw >= 0 && iw < width;
                    inputs[4 * taps + p] = inside ? ((b * height + ih) * width + iw) * inChannels : -1;
                    seen ||= inside;
                }
                if (seen) {
                    weights[taps++] = (i * kernelWidth + j) * inChannels * outChannels;
                }
            }
        }
        return taps;
    };
    eachBlock(output.shape, locate, (taps, pixels, o, channels, index) => {
        block(x.data, kernel.data, taps, inputs, weights, o, inChannels, outChannels, 1, pixels, channels, output.data, index, outChannels, epilogue, o);
    }, rowStart, rowEnd);
    return output.data;
}

/**
 * conv2dTranspose of x [batch, inHeight, inWidth, out] with kernel [kh, kw, channels, out] into
 * output.data [batch, height, width, channels]: result (h, w, c) sums, over the taps (i, j) whose
 * input ((h + top - i) / down, (w + left - j) / across) is a whole position inside x, and the
 * out channels o, x times kernel[i, j, c, o] (with dilations, (h + top - i * dilationDown) and
 * (w + left - j * dilationAcross)). Only the result rows [rowStart, rowEnd) are computed, a row
 * being b * height + h.
 */
export function transposeBlocks(x, kernel, output, attrs, rowStart = 0, rowEnd = output.shape[0] * output.shape[1]) {
    const [, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = output.shape;
    const [top, left] = convolutionPadding(height, width, kernel.shape, attrs);
    const [down, across] = attrs.strides;
    const [dilationDown, dilationAcross] = attrs.dilations;
    const inputs = new Int32Array(4 * kernelHeight * kernelWidth);
    const weights = new Int32Array(kernelHeight * kernelWidth);
    const locate = (b, h, w, pixels) => {
        let taps = 0;
        for (let i = 0; i < kernelHeight; i++) {
            const shiftedH = h + top - i * dilationDown;
            if (shiftedH < 0 || shiftedH % down !== 0 || shiftedH / down >= inHeight) {
                continue;
            }
            const row = (b * inHeight + shiftedH / down) * inWidth;
            for (let j = 0; j < kernelWidth; j++) {
                let seen = false;
                for (let p = 0; p < 4; p++) {
                    const shiftedW = w + p + left - j * dilationAcross;
                    const inside = p < pixels && shiftedW >= 0 && shiftedW % across === 0 && shiftedW / across < inWidth;
                    inputs[4 * taps + p] = inside ? (row + shiftedW / across) * outChannels : -1;
                    seen ||= inside;
                }
                if (seen) {
                    weights[taps++] = (i * kernelWidth + j) * channels * outChannels;
                }
            }
        }
        return taps;
    };
    eachBlock(output.shape, locate, (taps, pixels, c, count, index) => {
        block(x.data, kernel.data, taps, inputs, weights, c * outChannels, outChannels, 1, outChannels, pixels, count, output.data, index, channels, null, c);
    }, rowStart, rowEnd);
    return output.data;
}
