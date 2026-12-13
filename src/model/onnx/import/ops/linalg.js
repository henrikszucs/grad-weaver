// The ONNX ops of products, reductions and normalization: MatMul (a vector operand made a matrix
// and back), Gemm (its transposed operand an initializer laid out as our matrix once), the
// reductions (axes an attribute before opset 18, ReduceSum's before 13), Softmax and LogSoftmax
// (before opset 13 over the input flattened to two dimensions at `axis`), ArgMax and ArgMin,
// CumSum, DequantizeLinear (its codes a variable of their own), BatchNormalization in inference
// form over channels first (its averages variables that do not train), LayerNormalization.

import { castValues } from "../../../../core/dtype/index.js";
import { dropAxes } from "../layout.js";

const positive = (axis, rank) => (axis < 0 ? axis + rank : axis);

// A product along the last axis of a value with a view (layout.js): of its tensor, the view kept.
function viewed(ctx, product) {
    const record = ctx.record(0);
    if (record.kind !== "tensor" || !record.view || record.tensor.shape.at(-1) !== record.view.at(-1)) {
        return null;
    }
    const result = product(record.tensor);
    return { "kind": "tensor", "tensor": result, "view": [...record.view.slice(0, -1), result.shape.at(-1)] };
}

function matmul(ctx) {
    const { ops } = ctx;
    if (ctx.record(0).view && fileRank(ctx.record(1)) === 2) {
        return [viewed(ctx, (a) => ops.matmul(a, ctx.tensor(1))) ?? ops.matmul(ctx.tensor(0), ctx.tensor(1))];
    }
    let [a, b] = [ctx.tensor(0), ctx.tensor(1)];
    const [vectorA, vectorB] = [a.shape.length === 1, b.shape.length === 1];
    a = vectorA ? ops.reshape(a, [1, a.shape[0]]) : a;
    b = vectorB ? ops.reshape(b, [b.shape[0], 1]) : b;
    const product = ops.matmul(a, b);
    if (!vectorA && !vectorB) {
        return product;
    }
    const shape = product.shape.filter((_, axis, all) => !(vectorA && axis === all.length - 2) && !(vectorB && axis === all.length - 1));
    return ops.reshape(product, shape);
}

// alpha · A' · B' + beta · C, A' and B' transposed where transA and transB say.
function gemm(ctx) {
    const { ops } = ctx;
    const b = ctx.laidOut(1, ctx.attr("transB", 0) ? [1, 0] : [0, 1]);
    const [alpha, beta] = [ctx.attr("alpha", 1), ctx.attr("beta", 1)];
    const product = (a) => {
        const result = alpha === 1 ? ops.matmul(a, b) : ops.mul(ops.matmul(a, b), alpha);
        if (!ctx.has(2) || beta === 0) {
            return result;
        }
        const c = ctx.tensor(2);
        return ops.add(result, beta === 1 ? c : ops.mul(c, beta));
    };
    // A value with a view, its sequence before its batch, multiplies as its tensor.
    const kept = ctx.attr("transA", 0) ? null : viewed(ctx, product);
    return [kept ?? product(ctx.attr("transA", 0) ? ctx.transpose(ctx.tensor(0), [1, 0]) : ctx.tensor(0))];
}

// The rank of a record as the file has it.
const fileRank = (record) => (record.kind === "tensor" ? (record.view ?? record.tensor.shape).length : (record.dims ?? record.shape).length);

// A reduction of ours by its ONNX form: axes an input from `opset`; none means all (or, with
// noop_with_empty_axes, x as it is).
// A permuted input reduces along its own axes, and keeps its perm (less the axes gone).
const reduction = (op, opset = 18) => (ctx) => {
    const { tensor: x, perm } = ctx.layout(0);
    const given = ctx.opset >= opset ? (ctx.has(1) ? ctx.known(1, "axes") : null) : ctx.attr("axes", null);
    if ((given === null || given.length === 0) && ctx.attr("noop_with_empty_axes", 0)) {
        return [ctx.record(0)];
    }
    const axes = given === null || given.length === 0 ? null : given.map((axis) => positive(axis, x.shape.length));
    const keep = Boolean(ctx.attr("keepdims", 1));
    const result = op(ctx.ops, x, axes && perm ? axes.map((axis) => perm[axis]) : axes, keep);
    return axes === null && !keep ? result : ctx.permuted(result, perm && (keep ? perm : dropAxes(perm, axes)));
};

// Softmax or LogSoftmax: over `axis` from opset 13; before it over everything from `axis` on.
const softmax = (op) => (ctx) => {
    const { ops } = ctx;
    const { tensor, perm } = ctx.layout(0);
    const rank = tensor.shape.length;
    const axis = positive(ctx.attr("axis", ctx.opset >= 13 ? -1 : 1), rank);
    if (ctx.opset >= 13 || axis === rank - 1) {
        return ctx.permuted(ops[op](tensor, perm ? perm[axis] : axis), perm);
    }
    const x = ctx.tensor(0);
    const inner = x.shape.slice(axis);
    if (inner.some((size) => typeof size !== "number")) {
        throw ctx.fail("flattens the batch into its softmax");
    }
    const flat = ops.reshape(x, [...x.shape.slice(0, axis), inner.reduce((a, b) => a * b, 1)]);
    return ops.reshape(ops[op](flat, axis), x.shape);
};

const pick = (op) => (ctx) => {
    if (ctx.attr("select_last_index", 0)) {
        throw ctx.fail("picks the last of equal values (select_last_index), where the first is read");
    }
    const x = ctx.tensor(0);
    return ctx.ops[op](x, positive(ctx.attr("axis", 0), x.shape.length), Boolean(ctx.attr("keepdims", 1)));
};

// (codes - zero point) · scale, per tensor or along `axis`; our dequantize where the scale is one
// or along the last axis and the zero point 0, as the export writes it.
function dequantizeLinear(ctx) {
    const { ops } = ctx;
    const codes = ctx.laidOut(0, null, { "state": true });
    const scale = ctx.tensor(1);
    const rank = codes.shape.length;
    const axis = positive(ctx.attr("axis", 1), rank);
    const zero = ctx.has(2) ? ctx.record(2) : null;
    const noZero = zero === null || zero.kind === "constant" && zero.values.every((value) => value === 0);
    if (noZero && (scale.shape.length === 0 || axis === rank - 1)) {
        return ops.dequantize(codes, scale);
    }
    const along = (value) => (value.shape.length === 0 ? value : ops.reshape(value, codes.shape.map((size, each) => (each === axis ? size : 1))));
    const shifted = noZero ? ops.cast(codes, scale.dtype) : ops.sub(ops.cast(codes, scale.dtype), along(ops.cast(ctx.tensor(2), scale.dtype)));
    return ops.mul(shifted, along(scale));
}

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

export const LINALG = {
    "MatMul": matmul,
    "Gemm": gemm,
    "ReduceSum": reduction((ops, x, axes, keep) => ops.reduceSum(x, axes, keep), 13),
    "ReduceMean": reduction((ops, x, axes, keep) => ops.reduceMean(x, axes, keep)),
    "ReduceMax": reduction((ops, x, axes, keep) => ops.reduceMax(x, axes, keep)),
    "ReduceMin": reduction((ops, x, axes, keep) => ops.reduceMin(x, axes, keep)),
    "ReduceSumSquare": reduction((ops, x, axes, keep) => ops.reduceSum(ops.mul(x, x), axes, keep)),
    "ReduceL2": reduction((ops, x, axes, keep) => ops.sqrt(ops.reduceSum(ops.mul(x, x), axes, keep))),
    "ReduceL1": reduction((ops, x, axes, keep) => ops.reduceSum(ops.abs(x), axes, keep)),
    "ReduceLogSumExp": reduction((ops, x, axes, keep) => ops.logSumExp(x, axes, keep)),
    "Softmax": softmax("softmax"),
    "LogSoftmax": softmax("logSoftmax"),
    "ArgMax": pick("argMax"),
    "ArgMin": pick("argMin"),
    "CumSum": (ctx) => ctx.ops.cumulativeSum(ctx.tensor(0), ctx.known(1, "axis")[0], Boolean(ctx.attr("exclusive", 0)), Boolean(ctx.attr("reverse", 0))),
    "DequantizeLinear": dequantizeLinear,
    "BatchNormalization": batchNormalization,
    "LayerNormalization": layerNormalization
};
