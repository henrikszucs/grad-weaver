// ONNX's convolutions and pools, on images channels first ([batch, channels, ...sizes]), as ours,
// which take them channels last: the image channels last (as a convolution before gave it, or
// transposed), the result channels last with the file's layout as its perm (layout.js), so that
// the ops after it keep it until one needs the file's; the kernel [out, in, ...sizes] made our
// [...sizes, in, out] once, as its variable is made (ConvTranspose's [in, out, ...sizes] our
// [...sizes, out, in]). Padding is explicit pads, ours too; auto_pad worked out as ONNX does. A
// 1-D convolution is a 2-D one of height 1, as Conv1D's. The pools take the pads, ceil_mode and
// count_include_pad as ours do (PyTorch's meanings, which ONNX's are).

import { toFirst } from "../layout.js";

const range = (from, to) => Array.from({ "length": to - from }, (_, index) => from + index);

// Interleaved pads ([before, after] per axis, ours) of an ONNX node over `sizes`. With auto_pad
// "SAME_*" a convolution's result has ceil(size / stride) positions, and a `transposed` one's
// size * stride, for which ONNX gives another sum of the pads.
function padsOf(ctx, sizes, kernel, strides, dilations, transposed) {
    const autoPad = ctx.attr("auto_pad", "NOTSET");
    if (autoPad === "VALID") {
        return sizes.flatMap(() => [0, 0]);
    }
    if (autoPad === "SAME_UPPER" || autoPad === "SAME_LOWER") {
        return sizes.flatMap((size, axis) => {
            const span = (kernel[axis] - 1) * dilations[axis] + 1;
            const total = Math.max(transposed
                ? strides[axis] * (size - 1) + ctx.attr("output_padding", sizes.map(() => 0))[axis] + span - size * strides[axis]
                : (Math.ceil(size / strides[axis]) - 1) * strides[axis] + span - size, 0);
            const small = Math.floor(total / 2);
            return autoPad === "SAME_UPPER" ? [small, total - small] : [total - small, small];
        });
    }
    const given = ctx.attr("pads", null) ?? sizes.flatMap(() => [0, 0]);
    return sizes.flatMap((_, axis) => [given[axis], given[axis + sizes.length]]);
}

// The settings of a convolution or pool: { sizes, kernel, strides, dilations, pads }.
function settingsOf(ctx, x, kernel, transposed = false) {
    const sizes = x.shape.slice(2);
    const ones = sizes.map(() => 1);
    const strides = ctx.attr("strides", ones);
    const dilations = ctx.attr("dilations", ones);
    return { sizes, kernel, strides, dilations, "pads": padsOf(ctx, sizes, kernel, strides, dilations, transposed) };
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
        const settings = settingsOf(ctx, x, ctx.attr("kernel_shape", null) ?? kernelDims.slice(2), transposed);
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

// MaxPool and AveragePool: the file's pads (none: "valid"), ceil_mode, and an average's
// count_include_pad, as the op's own.
function pool(op) {
    return (ctx) => {
        const { ops } = ctx;
        const x = ctx.tensor(0);
        const rank = x.shape.length;
        if (ctx.node.outputs.length > 1 && ctx.node.outputs[1] !== "") {
            throw ctx.fail("gives the indices of its maxima, which are not read");
        }
        const { kernel, strides, dilations, pads } = settingsOf(ctx, x, ctx.attr("kernel_shape"));
        if (dilations.some((dilation) => dilation !== 1)) {
            throw ctx.fail("pools with dilations, which our pools lack");
        }
        const counting = op === "avgPool" ? [ctx.attr("count_include_pad", 0) === 1] : [];
        const given = pads.some((pad) => pad !== 0) ? pads : null;
        return ctx.permuted(ops[op](ctx.channelsLast(0), kernel, strides, "valid", given, ctx.attr("ceil_mode", 0) === 1, ...counting), toFirst(rank));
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
