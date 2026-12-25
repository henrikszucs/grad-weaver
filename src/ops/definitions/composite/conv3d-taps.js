// The parts of the decompositions of the convolutions of volumes (conv3d.js): which depths each
// depth tap of a kernel reads and writes, picking those depths and putting them into the batch for
// a 2-D op, and putting a 2-D op's results back at their depths.

import { batchFactor, batchTimes, isBatch } from "../../../core/graph/batch.js";
import { spatialAxes } from "../conv-shapes.js";
import { indexConstant } from "../pick.js";
import { zerosOf } from "../rules.js";

/**
 * The depth taps of a convolution along an axis of `depth`, whose result has `outDepth`: for each
 * tap t of the kernel's `kernelDepth`, in order, the first result depth whose input depth is
 * inside the volume (`first`), how many follow it (`count`), and that input depth (`input`; the
 * next ones are `stride` apart). A tap that reaches no depth is left out.
 */
export function depthTaps(depth, kernelDepth, { out, before }, stride, dilation) {
    const taps = [];
    for (let t = 0; t < kernelDepth; t++) {
        // The input depth of result depth 0, which may be in the padding.
        const offset = t * dilation - before;
        const first = Math.max(0, Math.ceil(-offset / stride));
        const end = Math.min(out, Math.floor((depth - 1 - offset) / stride) + 1);
        if (end > first) {
            taps.push({ t, first, "count": end - first, "input": first * stride + offset });
        }
    }
    return taps;
}

// Where a convolution with these attributes goes along the depth of a volume [depth, ...] that a
// kernel of these sizes convolves.
export const depthAxis = (sizes, kernel, attrs) => spatialAxes(sizes, kernel, attrs)[0];

// The attributes of the 2-D op of a tap, after its inputs (or its size): those of the height and
// the width.
export const planar = ({ strides, padding, dilations, groups, pads }) => [strides.slice(1), padding, dilations.slice(1), groups, pads === null ? null : pads.slice(2)];

// Tap t of a kernel [depth, height, width, in / groups, out]: [height, width, in / groups, out].
export const tapOf = (ops, kernel, t) => ops.reshape(kernel.shape[0] === 1 ? kernel : ops.slice(kernel, 0, t, 1), kernel.shape.slice(1));

// A number of samples (a number, or the batch dimension or a multiple of it) times `factor`, or
// divided by a `divisor` that divides it (a division, since 49 * (1 / 49) is not 1). A reshape gets it written out: next to an axis of size 0 (an
// empty image that the padding makes a result of), a -1 would stay open.
const samplesTimes = (samples, factor, divisor = 1) => (isBatch(samples) ? batchTimes(batchFactor(samples) * factor / divisor) : samples * factor / divisor);

/**
 * `count` depths of a volume [batch, depth, ...] from depth `start`, `stride` apart, as images:
 * [batch * count, ...], the depths of a sample one after another.
 */
export function imagesOf(ops, x, start, count, stride) {
    let depths = x;
    if (stride > 1 && count > 1) {
        depths = ops.indexSelect(x, indexConstant(ops, Array.from({ "length": count }, (_, k) => start + k * stride)), 1);
    } else if (start > 0 || count < x.shape[1]) {
        depths = ops.slice(x, 1, start, count);
    }
    return ops.reshape(depths, [samplesTimes(x.shape[0], count), ...x.shape.slice(2)]);
}

/**
 * The results of a tap's 2-D op, images [batch * count, ...], as depths `start`, `start + stride`
 * and on of a volume [batch, size, ...], zeros at the others.
 */
export function placed(ops, images, count, start, stride, size) {
    const depths = ops.reshape(images, [samplesTimes(images.shape[0], 1, count), count, ...images.shape.slice(1)]);
    if (stride > 1 && count > 1) {
        const indices = Array.from({ "length": size }, (_, depth) => {
            const k = (depth - start) / stride;
            return Number.isInteger(k) && k >= 0 && k < count ? k : -1;
        });
        return ops.indexSelect(depths, indexConstant(ops, indices), 1);
    }
    const after = size - start - count;
    if (start === 0 && after === 0) {
        return depths;
    }
    return ops.pad(depths, [0, 0, start, after, ...depths.shape.slice(2).flatMap(() => [0, 0])]);
}

/**
 * The taps' volumes added up in order, each rounded to the dtype before the next is added; zeros
 * of `shape` (which may hold the batch dimension) and `dtype` where no tap reaches any depth.
 */
export function summed(ops, parts, shape, dtype) {
    if (parts.length === 0) {
        return zerosOf(ops, shape, dtype);
    }
    return parts.reduce((total, part) => ops.add(total, part));
}
