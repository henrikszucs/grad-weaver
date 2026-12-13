// The ONNX nodes of each op of a saved graph's inference pass (emit.js writes them in order): a
// primitive mostly one node, its operands cast to the dtype it calculates in, since ONNX's ops take
// operands of one dtype where ours promote them; ONNX's int64 where it asks for it (shapes, axes,
// slices). A composite op without an entry is written as its decomposition. spatial.js has the
// convolutions and the pools; NOT_EXPORTED the ops of training alone.

import { promote } from "../../../core/dtype/index.js";
import { isBatch } from "../../../core/graph/batch.js";
import { attribute } from "./graph.js";
import { SPATIAL } from "./spatial.js";

// One node of `op` on the operands cast to the result's dtype (arithmetic: the result is their
// promoted dtype, a true division's a float).
const arithmetic = (op) => (node, ctx) => ctx.node(op, node.inputs.map((input) => ctx.as(input, node.outputs[0].dtype)));
// One node of `op` on the operands cast to their promoted dtype, which gives bool (comparisons).
const comparison = (op) => (node, ctx) => {
    const dtype = promote(node.inputs[0].dtype, node.inputs[1].dtype);
    return ctx.node(op, node.inputs.map((input) => ctx.as(input, dtype)));
};
const unary = (op) => (node, ctx) => ctx.node(op, [ctx.as(node.inputs[0], node.outputs[0].dtype)]);

// The axes of a reduction, as ONNX's int64 operand (an empty name for all axes).
const axesOf = (node, ctx) => (node.attrs.axes === null ? "" : ctx.int64(node.attrs.axes));
const reduction = (op) => (node, ctx) => {
    const x = ctx.as(node.inputs[0], node.outputs[0].dtype);
    const keepdims = { "keepdims": attribute.int(node.attrs.keepDims ? 1 : 0) };
    const axes = axesOf(node, ctx);
    // ReduceSum took its axes as an operand from opset 13, the others from opset 18.
    if (op === "ReduceSum" || ctx.opset >= 18) {
        return ctx.node(op, axes === "" ? [x] : [x, axes], keepdims);
    }
    return ctx.node(op, [x], { ...keepdims, ...(node.attrs.axes === null ? {} : { "axes": attribute.ints(node.attrs.axes) }) });
};

// A shape for Reshape: -1 where the batch is (ONNX infers it from the rest), the sizes elsewhere.
const reshapeOf = (shape) => shape.map((size) => (isBatch(size) ? -1 : size));

// expm1 and log1p, which ONNX lacks, as their accurate forms (exp(x) - 1 loses the digits of a
// small x, where ours keeps them): with u = exp(x), expm1(x) = (u - 1) x / log(u); with u = 1 + x,
// log1p(x) = log(u) x / (u - 1); x itself where u is 1, and u's limits where u is 0 or infinite.
function expm1(node, ctx) {
    const dtype = node.outputs[0].dtype;
    const x = ctx.as(node.inputs[0], dtype);
    const u = ctx.node("Exp", [x]);
    const less = ctx.node("Sub", [u, ctx.scalar(1, dtype)]);
    const ratio = ctx.node("Div", [ctx.node("Mul", [less, x]), ctx.node("Log", [u])]);
    const small = ctx.node("Where", [ctx.node("Equal", [u, ctx.scalar(1, dtype)]), x, ratio]);
    const limits = ctx.node("Where", [ctx.node("Equal", [u, ctx.scalar(0, dtype)]), less, small]);
    return ctx.node("Where", [ctx.node("IsInf", [u]), u, limits]);
}

function log1p(node, ctx) {
    const dtype = node.outputs[0].dtype;
    const x = ctx.as(node.inputs[0], dtype);
    const u = ctx.node("Add", [x, ctx.scalar(1, dtype)]);
    const ratio = ctx.node("Div", [ctx.node("Mul", [ctx.node("Log", [u]), x]), ctx.node("Sub", [u, ctx.scalar(1, dtype)])]);
    const small = ctx.node("Where", [ctx.node("Equal", [u, ctx.scalar(1, dtype)]), x, ratio]);
    return ctx.node("Where", [ctx.node("IsInf", [u]), u, small]);
}

export const OPS = {
    "expm1": expm1,
    "log1p": log1p,
    "add": arithmetic("Add"),
    "sub": arithmetic("Sub"),
    "mul": arithmetic("Mul"),
    "div": arithmetic("Div"),
    "pow": arithmetic("Pow"),
    "maximum": arithmetic("Max"),
    "minimum": arithmetic("Min"),
    "greater": comparison("Greater"),
    "equal": comparison("Equal"),
    "logicalAnd": (node, ctx) => ctx.node("And", node.inputs.map((input) => ctx.as(input, "bool"))),
    "logicalOr": (node, ctx) => ctx.node("Or", node.inputs.map((input) => ctx.as(input, "bool"))),
    "logicalNot": (node, ctx) => ctx.node("Not", [ctx.as(node.inputs[0], "bool")]),
    "isNaN": (node, ctx) => ctx.node("IsNaN", [ctx.ref(node.inputs[0])]),
    "neg": unary("Neg"),
    "abs": unary("Abs"),
    "relu": unary("Relu"),
    "sqrt": unary("Sqrt"),
    "exp": unary("Exp"),
    "log": unary("Log"),
    "tanh": unary("Tanh"),
    "sigmoid": unary("Sigmoid"),
    "erf": unary("Erf"),
    "sin": unary("Sin"),
    "cos": unary("Cos"),
    "floor": unary("Floor"),
    "ceil": unary("Ceil"),
    "round": unary("Round"),
    "sign": unary("Sign"),
    "cast": (node, ctx) => ctx.as(node.inputs[0], node.attrs.dtype),
    "stopGradient": (node, ctx) => ctx.node("Identity", [ctx.ref(node.inputs[0])]),
    "select": (node, ctx) => ctx.node("Where", [ctx.as(node.inputs[0], "bool"), ctx.as(node.inputs[1], node.outputs[0].dtype), ctx.as(node.inputs[2], node.outputs[0].dtype)]),
    "matmul": arithmetic("MatMul"),
    "reshape": (node, ctx) => ctx.node("Reshape", [ctx.ref(node.inputs[0]), ctx.int64(reshapeOf(node.attrs.shape))]),
    "transpose": (node, ctx) => ctx.node("Transpose", [ctx.ref(node.inputs[0])], { "perm": attribute.ints(node.attrs.axes ?? node.inputs[0].shape.map((_, axis, all) => all.length - 1 - axis)) }),
    // Expand broadcasts: 1 where the batch is keeps the operand's own size there.
    "broadcastTo": (node, ctx) => ctx.node("Expand", [ctx.ref(node.inputs[0]), ctx.int64(node.attrs.shape.map((size) => (isBatch(size) ? 1 : size)))]),
    "concat": (node, ctx) => ctx.node("Concat", node.inputs.map((input) => ctx.as(input, node.outputs[0].dtype)), { "axis": attribute.int(node.attrs.axis) }),
    "slice": (node, ctx) => ctx.node("Slice", [ctx.ref(node.inputs[0]), ctx.int64([node.attrs.start]), ctx.int64([node.attrs.start + node.attrs.size]), ctx.int64([node.attrs.axis])]),
    "reduceSum": reduction("ReduceSum"),
    "reduceMean": reduction("ReduceMean"),
    "reduceMax": reduction("ReduceMax"),
    "reduceMin": reduction("ReduceMin"),
    "softmax": (node, ctx) => ctx.node("Softmax", [ctx.ref(node.inputs[0])], { "axis": attribute.int(node.attrs.axis) }),
    "logSoftmax": (node, ctx) => ctx.node("LogSoftmax", [ctx.ref(node.inputs[0])], { "axis": attribute.int(node.attrs.axis) }),
    ...SPATIAL
};

/** The ops of training alone, which an inference pass never holds. */
export const NOT_EXPORTED = new Set(["assign", "randomUniform", "randomNormal"]);
