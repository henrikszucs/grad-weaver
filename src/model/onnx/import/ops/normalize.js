// ONNX's normalizations as ours: BatchNormalization in inference form over channels first (its
// averages variables that do not train), LayerNormalization, and the two over groups of channels,
// GroupNormalization (its scale and bias per group in opsets 18 to 20, per channel from 21) and
// InstanceNormalization (every channel a group), as one `normalize` of the value with its channels
// split into [groups, size], in the layout it is carried in (layout.js), which it keeps.
// PyTorch's exporter writes a GroupNorm as Reshape to [batch, groups, -1], InstanceNormalization,
// Reshape back: that is read as the normalization of the value before the first Reshape, in its
// layout (channels last after a convolution), so that no transpose is made for it: the result
// says what it is a reshape of (`grouped`), and the Reshape back (shape.js) takes that.

import { castValues } from "../../../../core/dtype/index.js";
import { fileShape } from "../layout.js";

const positive = (axis, rank) => (axis < 0 ? axis + rank : axis);

// Inference form: (x - mean) · scale / sqrt(variance + epsilon) + bias, per channel (the file's
// axis 1; of a channels-last value, its last).
function batchNormalization(ctx) {
    const { ops } = ctx;
    const { "tensor": x, perm } = ctx.layout(0);
    const axis = perm ? perm[1] : 1;
    if (ctx.node.outputs.length > 1 && ctx.node.outputs.slice(1).some((name) => name !== "")) {
        throw ctx.fail("is in training form (it gives its batch's averages), where the inference form is read");
    }
    const channels = (value) => ops.reshape(value, x.shape.map((size, each) => (each === axis ? value.shape[0] : 1)));
    const [scale, bias] = [ctx.tensor(1), ctx.tensor(2)];
    const [mean, variance] = [3, 4].map((index) => ctx.laidOut(index, [0], { "state": true }));
    const factor = ops.div(scale, ops.sqrt(ops.add(variance, ctx.attr("epsilon", 1e-5))));
    return ctx.permuted(ops.add(ops.mul(ops.sub(x, channels(mean)), channels(factor)), channels(bias)), perm);
}

function layerNormalization(ctx) {
    const { ops } = ctx;
    const x = ctx.tensor(0);
    const axis = positive(ctx.attr("axis", -1), x.shape.length);
    const scale = ctx.tensor(1);
    const offset = ctx.has(2) ? ctx.tensor(2) : ops.constant(castValues(new Float64Array(scale.shape.reduce((a, b) => a * b, 1)), scale.dtype), scale.shape, scale.dtype);
    const axes = x.shape.slice(axis).map((_, index) => axis + index);
    return ops.normalize(x, scale, offset, axes, ctx.attr("epsilon", 1e-5));
}

// `x`, whose axis `along` holds the file's channels, normalized over each of `groups` groups of
// them and every axis but the batch's, then times `scale` plus `offset`, which are per group
// (`perGroup`) or per channel. The result has x's shape.
function overGroups(ctx, x, along, groups, perGroup, epsilon) {
    const { ops } = ctx;
    const channels = x.shape[along];
    if (!Number.isInteger(channels) || channels % groups !== 0) {
        throw ctx.fail(`splits ${String(channels)} channels into ${groups} groups, which does not divide them`);
    }
    const size = channels / groups;
    const grouped = [...x.shape.slice(0, along), groups, size, ...x.shape.slice(along + 1)];
    const axes = grouped.map((_, axis) => axis).filter((axis) => axis !== 0 && axis !== along);
    const parameter = (index) => ops.reshape(ctx.tensor(index), [groups, perGroup ? 1 : size, ...new Array(x.shape.length - 1 - along).fill(1)]);
    return ops.reshape(ops.normalize(ops.reshape(x, grouped), parameter(1), parameter(2), axes, epsilon), x.shape);
}

function groupNormalization(ctx) {
    const { "tensor": x, perm } = ctx.layout(0);
    return ctx.permuted(overGroups(ctx, x, perm ? perm[1] : 1, ctx.attr("num_groups"), ctx.opset < 21, ctx.attr("epsilon", 1e-5)), perm);
}

// A value [batch, groups, rest] that is a Reshape of a value carried in a layout of its own, its
// channels in whole groups: { record, shape (the file's, of that value), groups }; null otherwise.
function groupsOf(record) {
    const source = record.kind === "tensor" ? record.reshapeOf : undefined;
    if (!source) {
        return null;
    }
    const [shape, from] = [fileShape(record), fileShape(source)];
    const whole = shape.length === 3 && from.length >= 3 && shape[0] === from[0] && Number.isInteger(shape[1]) && Number.isInteger(from[1]) && from[1] % shape[1] === 0;
    return whole ? { "record": source, "shape": from, "groups": shape[1] } : null;
}

function instanceNormalization(ctx) {
    const epsilon = ctx.attr("epsilon", 1e-5);
    const record = ctx.record(0);
    const groups = groupsOf(record);
    if (groups === null) {
        const { "tensor": x, perm } = ctx.layout(0);
        const along = perm ? perm[1] : 1;
        return ctx.permuted(overGroups(ctx, x, along, x.shape[along], false, epsilon), perm);
    }
    // The file's [batch, groups, rest] is a reshape of the result's file layout: made for whoever
    // reads it, and never where a Reshape back to the value's shape does.
    const { tensor, perm } = groups.record;
    const normalized = overGroups(ctx, tensor, perm[1], groups.groups, true, epsilon);
    const result = { "kind": "tensor", "tensor": normalized, perm };
    return [{ "kind": "tensor", "tensor": ctx.ops.reshape(ctx.transpose(normalized, perm), fileShape(record)), "grouped": { "shape": groups.shape, "record": result } }];
}

export const NORMALIZE = {
    "BatchNormalization": batchNormalization,
    "LayerNormalization": layerNormalization,
    "GroupNormalization": groupNormalization,
    "InstanceNormalization": instanceNormalization
};
