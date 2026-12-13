// ONNX's convolutions and pools, on images channels first ([batch, channels, ...sizes]), as ours,
// which take them channels last: the image channels last (as a convolution before gave it, or
// transposed), the result channels last with the file's layout as its perm (layout.js), so that
// the ops after it keep it until one needs the file's; the kernel [out, in, ...sizes] made our
// [...sizes, in, out] once, as its variable is made (ConvTranspose's [in, out, ...sizes] our
// [...sizes, out, in]). Padding is explicit pads, ours too; auto_pad worked out as ONNX does. A
// 1-D convolution is a 2-D one of height 1, as Conv1D's. Our pools take "valid" or "same": pads
// that are neither become a pad before a "valid" pool (of the lowest value for MaxPool, of zeros
// for an AveragePool that counts them); ceil_mode pads MaxPool's last window to fit.

import { getDType } from "../../../../core/dtype/index.js";
import { spatialAxes } from "../../../../ops/definitions/conv-shapes.js";

import { toFirst } from "../layout.js";

const range = (from, to) => Array.from({ "length": to - from }, (_, index) => from + index);

// Interleaved pads ([before, after] per axis, ours) of an ONNX node over `sizes`.
function padsOf(ctx, sizes, kernel, strides, dilations) {
    const autoPad = ctx.attr("auto_pad", "NOTSET");
    if (autoPad === "VALID") {
        return sizes.flatMap(() => [0, 0]);
    }
    if (autoPad === "SAME_UPPER" || autoPad === "SAME_LOWER") {
        return sizes.flatMap((size, axis) => {
            const total = Math.max((Math.ceil(size / strides[axis]) - 1) * strides[axis] + (kernel[axis] - 1) * dilations[axis] + 1 - size, 0);
            const small = Math.floor(total / 2);
            return autoPad === "SAME_UPPER" ? [small, total - small] : [total - small, small];
        });
    }
    const given = ctx.attr("pads", null) ?? sizes.flatMap(() => [0, 0]);
    return sizes.flatMap((_, axis) => [given[axis], given[axis + sizes.length]]);
}

// The settings of a convolution or pool: { sizes, kernel, strides, dilations, pads }.
function settingsOf(ctx, x, kernel) {
    const sizes = x.shape.slice(2);
    const ones = sizes.map(() => 1);
    const strides = ctx.attr("strides", ones);
    const dilations = ctx.attr("dilations", ones);
    return { sizes, kernel, strides, dilations, "pads": padsOf(ctx, sizes, kernel, strides, dilations) };
}

// A 1-D image and its settings as 2-D ones of height 1; others as they are.
const asImage = (ops, x, settings) => (settings.sizes.length !== 1 ? { x, settings } : {
    "x": ops.reshape(x, [x.shape[0], 1, ...x.shape.slice(1)]),
    "settings": { ...settings, "kernel": [1, ...settings.kernel], "strides": [1, ...settings.strides], "dilations": [1, ...settings.dilations], "pads": [0, 0, ...settings.pads] }
});
const fromImage = (ops, y, sizes) => (sizes.length !== 1 ? y : ops.reshape(y, [y.shape[0], ...y.shape.slice(2)]));

function convolution(transposed) {
    return (ctx) => {
        const { ops } = ctx;
        const x = ctx.tensor(0);
        const rank = x.shape.length;
        const record = ctx.record(1);
        const kernelDims = record.kind === "tensor" ? record.tensor.shape : (record.permutation ?? range(0, rank)).map((axis) => (record.dims ?? record.shape)[axis]);
        const settings = settingsOf(ctx, x, ctx.attr("kernel_shape", null) ?? kernelDims.slice(2));
        const groups = ctx.attr("group", 1);
        let kernel = ctx.laidOut(1, [...range(2, rank), 1, 0]);
        const image = asImage(ops, ctx.channelsLast(0), settings);
        const { strides, dilations, pads } = image.settings;
        if (settings.sizes.length === 1) {
            kernel = ops.reshape(kernel, [1, ...kernel.shape]);
        }
        let y;
        if (transposed) {
            const outputPadding = ctx.attr("output_padding", settings.sizes.map(() => 0));
            const given = ctx.attr("output_shape", null);
            const size = image.settings.kernel.map((k, axis) => {
                const input = image.x.shape[axis + 1];
                return (input - 1) * strides[axis] + (k - 1) * dilations[axis] + 1 - pads[2 * axis] - pads[2 * axis + 1] + (axis === 0 && settings.sizes.length === 1 ? 0 : outputPadding[axis - image.settings.kernel.length + outputPadding.length]);
            });
            if (given !== null) {
                throw ctx.fail("gives output_shape, where pads and output_padding are read");
            }
            y = (settings.sizes.length === 3 ? ops.conv3dTranspose : ops.conv2dTranspose)(image.x, kernel, size, strides, "valid", dilations, groups, pads);
        } else {
            y = (settings.sizes.length === 3 ? ops.conv3d : ops.conv2d)(image.x, kernel, strides, "valid", dilations, groups, pads);
        }
        y = fromImage(ops, y, settings.sizes);
        if (ctx.has(2)) {
            y = ops.add(y, ctx.tensor(2));
        }
        return ctx.permuted(y, toFirst(rank));
    };
}

// A channels-last image with `pads` (interleaved, per spatial axis) of `fill` around it, which may
// be -Infinity (the pad op takes finite values): blocks of it joined to each side.
function paddedBy(ops, image, pads, fill) {
    return pads.reduce((x, size, index) => {
        if (size === 0) {
            return x;
        }
        const axis = Math.floor(index / 2) + 1;
        const block = ops.broadcastTo(ops.constant(fill, [], x.dtype), x.shape.map((each, at) => (at === axis ? size : each)));
        return ops.concat(index % 2 === 0 ? [block, x] : [x, block], axis);
    }, image);
}

// The pads "same" and "valid" give a pool of `settings`, interleaved.
const samePads = ({ sizes, kernel, strides }) => spatialAxes(sizes, kernel, { strides, "padding": "same" }).flatMap(({ before, after }) => [before, after]);

function pool(op) {
    return (ctx) => {
        const { ops } = ctx;
        const x = ctx.tensor(0);
        const rank = x.shape.length;
        if (ctx.node.outputs.length > 1 && ctx.node.outputs[1] !== "") {
            throw ctx.fail("gives the indices of its maxima, which are not read");
        }
        const settings = settingsOf(ctx, x, ctx.attr("kernel_shape"));
        if (settings.dilations.some((dilation) => dilation !== 1)) {
            throw ctx.fail("pools with dilations, which our pools lack");
        }
        const { sizes, kernel, strides } = settings;
        const pads = [...settings.pads];
        // ceil_mode: a last window that starts inside the input or its padding before is kept.
        if (ctx.attr("ceil_mode", 0)) {
            sizes.forEach((size, axis) => {
                const span = size + pads[2 * axis] + pads[2 * axis + 1] - kernel[axis];
                let count = Math.ceil(span / strides[axis]) + 1;
                if ((count - 1) * strides[axis] >= size + pads[2 * axis]) {
                    count--;
                }
                pads[2 * axis + 1] += Math.max((count - 1) * strides[axis] + kernel[axis] - (size + pads[2 * axis] + pads[2 * axis + 1]), 0);
            });
        }
        const counted = op === "maxPool" || ctx.attr("count_include_pad", 0);
        const changed = pads.some((each, index) => each !== settings.pads[index]);
        let padding = pads.every((each) => each === 0) ? "valid" : !changed && pads.every((each, index) => each === samePads(settings)[index]) && !(op === "avgPool" && counted) ? "same" : null;
        let image = ctx.channelsLast(0);
        if (padding === null) {
            if (op === "avgPool" && (!counted || changed)) {
                throw ctx.fail("averages over pads that our pools do not place (count_include_pad 0, or ceil_mode)");
            }
            image = op === "maxPool" ? paddedBy(ops, image, pads, getDType(x.dtype).kind === "float" ? -Infinity : getDType(x.dtype).range?.min ?? -(2 ** 31)) : ops.pad(image, [0, 0, ...pads, 0, 0]);
            padding = "valid";
        }
        return ctx.permuted(ops[op](image, kernel, strides, padding), toFirst(rank));
    };
}

// Over every spatial axis, kept: of a channels-last value, its axes between the batch and the channels.
const globalPool = (op) => (ctx) => {
    const { tensor, perm } = ctx.layout(0);
    return ctx.permuted(ctx.ops[op](tensor, range(2, tensor.shape.length).map((axis) => (perm ? perm[axis] : axis)), true), perm);
};

export const SPATIAL = {
    "Conv": convolution(false),
    "ConvTranspose": convolution(true),
    "MaxPool": pool("maxPool"),
    "AveragePool": pool("avgPool"),
    "GlobalAveragePool": globalPool("reduceMean"),
    "GlobalMaxPool": globalPool("reduceMax")
};
