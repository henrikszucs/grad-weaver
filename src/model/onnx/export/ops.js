// The ONNX nodes of each op of a saved graph's inference pass (emit.js writes them in order): a
// primitive mostly one node, its operands cast to the dtype it calculates in, since ONNX's ops take
// operands of one dtype where ours promote them; ONNX's int64 where it asks for it (shapes, axes,
// slices). A composite op without an entry is written as its decomposition. spatial.js has the
// convolutions and the pools; NOT_EXPORTED the ops of training alone.

import { promote } from "../../../core/dtype/index.js";
import { isBatch } from "../../../core/graph/batch.js";
import { attribute } from "./graph.js";
import { getDType } from "../../../core/dtype/index.js";
import { PICKS } from "./picks.js";
import { SPATIAL } from "./spatial.js";

// One node of `op` on the operands cast to the result's dtype (arithmetic: the result is their
// promoted dtype, a true division's a float). ONNX's Min, Max and Mul take no booleans, whose
// minimum and product are And, maximum Or.
const BOOLEAN = { "Min": "And", "Max": "Or", "Mul": "And" };
const arithmetic = (op) => (node, ctx) => {
    const dtype = node.outputs[0].dtype;
    return ctx.node(dtype === "bool" && BOOLEAN[op] ? BOOLEAN[op] : op, node.inputs.map((input) => ctx.as(input, dtype)));
};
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

// The floored remainder, which has the divisor's sign: ONNX's Mod is floored for integers (fmod 0),
// but takes floats only truncated (fmod 1), so a float's gets the divisor added where the signs
// differ, as Python's % does. By 0, a float's is NaN in both; an integer's is 0 here, which ONNX
// leaves undefined: the divisor is made 1 there, and the result 0.
function mod(node, ctx) {
    const dtype = node.outputs[0].dtype;
    const [x, y] = node.inputs.map((input) => ctx.as(input, dtype));
    if (getDType(dtype).kind === "float") {
        const r = ctx.node("Mod", [x, y], { "fmod": attribute.int(1) });
        const differs = ctx.node("And", [
            ctx.node("Not", [ctx.node("Equal", [r, ctx.scalar(0, dtype)])]),
            ctx.node("Xor", [ctx.node("Less", [r, ctx.scalar(0, dtype)]), ctx.node("Less", [y, ctx.scalar(0, dtype)])])
        ]);
        return ctx.node("Where", [differs, ctx.node("Add", [r, y]), r]);
    }
    const zero = ctx.node("Equal", [y, ctx.scalar(0, dtype)]);
    const r = ctx.node("Mod", [x, ctx.node("Where", [zero, ctx.scalar(1, dtype), y])], { "fmod": attribute.int(0) });
    return ctx.node("Where", [zero, ctx.scalar(0, dtype), r]);
}

// Codes of x by its scale: x / scale rounded half to even and clipped to the codes' range, as ours.
function quantize(node, ctx) {
    const [x, scale] = node.inputs;
    const dtype = x.dtype;
    const codes = node.outputs[0].dtype;
    const { min, max } = getDType(codes).range ?? { "min": -(2 ** (getDType(codes).bits - 1)), "max": 2 ** (getDType(codes).bits - 1) - 1 };
    const rounded = ctx.node("Round", [ctx.node("Div", [ctx.ref(x), ctx.as(scale, dtype)])]);
    const clipped = ctx.node("Clip", [rounded, ctx.scalar(min, dtype), ctx.scalar(max, dtype)]);
    return ctx.as64(clipped, codes);
}

// Codes times their scale as ONNX's DequantizeLinear, along the codes' last axis (a scale per
// channel) or for the whole tensor (one scale): (codes - 0) * scale, in the scale's float dtype, as
// ours computes it. A scale of another shape, or of a dtype the opset's DequantizeLinear does not
// give (float16 and bfloat16 from opset 19), is the decomposition's.
function dequantize(node, ctx) {
    const [codes, scale] = node.inputs;
    const dtype = node.outputs[0].dtype;
    const perChannel = scale.shape.length === 1 && scale.shape[0] === codes.shape.at(-1);
    if (!(scale.shape.length === 0 || perChannel) || !["int8", "int4", "uint8"].includes(codes.dtype) || (dtype !== "float32" && ctx.opset < 19) || scale.dtype !== dtype) {
        return null;
    }
    return ctx.node("DequantizeLinear", [ctx.raw(codes), ctx.ref(scale)], perChannel ? { "axis": attribute.int(codes.shape.length - 1) } : {});
}

export const OPS = {
    dequantize,
    "expm1": expm1,
    "log1p": log1p,
    mod,
    quantize,
    // A float is finite where it is neither NaN nor infinite; an integer always.
    "isFinite": (node, ctx) => {
        const x = ctx.ref(node.inputs[0]);
        return getDType(node.inputs[0].dtype).kind === "float" ? ctx.node("Not", [ctx.node("Or", [ctx.node("IsNaN", [x]), ctx.node("IsInf", [x])])]) : ctx.node("Equal", [x, x]);
    },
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
    // Expand broadcasts: 1 where the batch is keeps the operand's own size there, where it has the
    // batch; where it has not (a constant broadcast to the batch), the shape is made of the batch.
    "broadcastTo": (node, ctx) => {
        const [x] = node.inputs;
        const offset = node.attrs.shape.length - x.shape.length;
        const carried = node.attrs.shape.every((size, axis) => !isBatch(size) || isBatch(x.shape[axis - offset] ?? 1));
        const shape = carried ? ctx.int64(node.attrs.shape.map((size) => (isBatch(size) ? 1 : size))) : ctx.shapeOf(node.attrs.shape);
        return ctx.node("Expand", [ctx.ref(x), shape]);
    },
    "concat": (node, ctx) => ctx.node("Concat", node.inputs.map((input) => ctx.as(input, node.outputs[0].dtype)), { "axis": attribute.int(node.attrs.axis) }),
    "slice": (node, ctx) => ctx.node("Slice", [ctx.ref(node.inputs[0]), ctx.int64([node.attrs.start]), ctx.int64([node.attrs.start + node.attrs.size]), ctx.int64([node.attrs.axis])]),
    "reduceSum": reduction("ReduceSum"),
    "reduceMean": reduction("ReduceMean"),
    "reduceMax": reduction("ReduceMax"),
    "reduceMin": reduction("ReduceMin"),
    "softmax": (node, ctx) => ctx.node("Softmax", [ctx.ref(node.inputs[0])], { "axis": attribute.int(node.attrs.axis) }),
    "logSoftmax": (node, ctx) => ctx.node("LogSoftmax", [ctx.ref(node.inputs[0])], { "axis": attribute.int(node.attrs.axis) }),
    ...SPATIAL,
    ...PICKS
};

/** The ops of training alone (assignments, random draws, gradients), which an inference pass never holds. */
export const NOT_EXPORTED = new Set(["assign", "randomUniform", "randomNormal", "conv2dKernelGradient", "scatterAdd", "indexAdd"]);
