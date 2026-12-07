// The Python expression of each op that PyTorch has a counterpart for, from the node and the
// generator's context (forward.js): ctx.ref(value) is a value as it is, ctx.as(value, dtype) the
// value in a dtype (a cast or a literal), ctx.tensor(value, dtype) the same but always a tensor,
// ctx.dims(shape) a shape with the batch dimension, and ctx.helper(name) a helper function
// (helpers.js). Operands are taken in the result's dtype before PyTorch calculates, as GradWeaver
// does, so that every result has GradWeaver's dtype rather than the one PyTorch would promote to.
// A composite op without an entry is written as its decomposition; NOT_EXPORTED lists the ops
// that only the training step has (gradients, random numbers, assignments).

import { getDType, integerRange, promote, sameDType } from "../../core/dtype/index.js";
import { normalizeAxes, normalizeAxis } from "../../core/graph/shape.js";
import { spatialAxes } from "../../ops/definitions/conv-shapes.js";
import { transposeAxes } from "../../ops/definitions/shape.js";
import { literal } from "./names.js";
import { torchDType } from "./dtypes.js";

const tuple = (items) => (items.length === 1 ? `(${items[0]},)` : `(${items.join(", ")})`);
const result = (node) => node.outputs[0].dtype;
// An axis of the node's first input, counted from 0.
const axisOf = (node, axis) => normalizeAxis(axis, node.inputs[0].shape.length);

// a <symbol> b in the result's dtype. Two literals would make a Python number: the first
// becomes a tensor.
const operator = (symbol) => (node, ctx) => {
    const [a, b] = node.inputs;
    const left = ctx.isLiteral(a) && ctx.isLiteral(b) ? ctx.tensor(a, result(node)) : ctx.as(a, result(node));
    return `${left} ${symbol} ${ctx.as(b, result(node))}`;
};
const call = (name) => (node, ctx) => `${name}(${node.inputs.map((input) => ctx.tensor(input, result(node))).join(", ")})`;

// a <symbol> b compared as numbers: two dtypes are compared as float64, which holds every value
// of both.
const comparison = (symbol) => (node, ctx) => {
    const [a, b] = node.inputs;
    const common = sameDType(a.dtype, b.dtype) ? a.dtype : "float64";
    const left = ctx.isLiteral(a) && ctx.isLiteral(b) ? ctx.tensor(a, common) : ctx.as(a, common);
    return `${left} ${symbol} ${ctx.as(b, common)}`;
};
// A logical function of bools.
const logical = (name) => (node, ctx) => `${name}(${node.inputs.map((input) => ctx.tensor(input, "bool")).join(", ")})`;
// A rounding function: an integer is whole already, and PyTorch rounds no integers.
const rounding = (name) => (node, ctx) => (getDType(result(node)).kind === "float" ? call(name)(node, ctx) : ctx.tensor(node.inputs[0], result(node)));

// The axes of a reduction, and whether there is anything to reduce: dim=() means "all" to some
// PyTorch functions, so no axes is no op.
function reduction(node) {
    const x = node.inputs[0];
    const axes = normalizeAxes(node.attrs.axes, x.shape.length);
    return { axes, "args": `dim=${tuple(axes)}, keepdim=${node.attrs.keepDims ? "True" : "False"}` };
}

// The arguments of the helpers _conv2d, _conv3d and their transposes after their inputs: the
// strides, `pads` ([before, after] along each axis), the dilations and the groups.
const convolutionArguments = (node, pads) => [node.attrs.strides, pads, node.attrs.dilations].map(tuple).concat(node.attrs.groups).join(", ");

// A convolution of `rank` spatial axes (conv2d, conv3d), padded first.
function convolution(helper, rank) {
    return (node, ctx) => {
        const [x, kernel] = node.inputs;
        const pads = spatialAxes(x.shape.slice(1, rank + 1), kernel.shape, node.attrs).flatMap(({ before, after }) => [before, after]);
        return `${ctx.helper(helper)}(${ctx.tensor(x, result(node))}, ${ctx.tensor(kernel, result(node))}, ${convolutionArguments(node, pads)})`;
    };
}

// The full transposed convolution, then cut to the size of the convolution's input (or padded
// with zeros where the convolution did not reach its last rows).
function transposedConvolution(helper) {
    return (node, ctx) => {
        const [x, kernel] = node.inputs;
        const pads = spatialAxes(node.attrs.size, kernel.shape, node.attrs).flatMap(({ before }, index) => {
            const full = (x.shape[index + 1] - 1) * node.attrs.strides[index] + (kernel.shape[index] - 1) * node.attrs.dilations[index] + 1;
            return [-before, node.attrs.size[index] - (full - before)];
        });
        return `${ctx.helper(helper)}(${ctx.tensor(x, result(node))}, ${ctx.tensor(kernel, result(node))}, ${convolutionArguments(node, pads)})`;
    };
}

export const OPS = {
    "add": operator("+"),
    "sub": operator("-"),
    "mul": operator("*"),
    "div": operator("/"),
    "greater": comparison(">"),
    "equal": comparison("=="),
    "logicalAnd": logical("torch.logical_and"),
    "logicalOr": logical("torch.logical_or"),
    "logicalNot": logical("torch.logical_not"),
    "isNaN": (node, ctx) => `torch.isnan(${ctx.tensor(node.inputs[0], node.inputs[0].dtype)})`,
    "isFinite": (node, ctx) => `torch.isfinite(${ctx.tensor(node.inputs[0], node.inputs[0].dtype)})`,
    "maximum": call("torch.maximum"),
    "minimum": call("torch.minimum"),
    "neg": call("torch.neg"),
    "abs": call("torch.abs"),
    "relu": call("torch.relu"),
    "sqrt": call("torch.sqrt"),
    "exp": call("torch.exp"),
    "log": call("torch.log"),
    "tanh": call("torch.tanh"),
    // PyTorch's pow follows C's where JavaScript's differs: 1 to a NaN or infinite power is 1.
    "pow": call("torch.pow"),
    "sin": call("torch.sin"),
    "cos": call("torch.cos"),
    "floor": rounding("torch.floor"),
    "ceil": rounding("torch.ceil"),
    "round": rounding("torch.round"),
    "sign": (node, ctx) => `${ctx.helper("_sign")}(${ctx.tensor(node.inputs[0], result(node))})`,
    // An integer by 0 fails in PyTorch.
    "mod": (node, ctx) => (getDType(result(node)).kind === "float" ? call("torch.remainder")(node, ctx) : `${ctx.helper("_remainder")}(${node.inputs.map((input) => ctx.tensor(input, result(node))).join(", ")})`),
    "erf": call("torch.erf"),
    "log1p": call("torch.log1p"),
    "expm1": call("torch.expm1"),
    "sigmoid": call("torch.sigmoid"),
    "cast": (node, ctx) => ctx.tensor(node.inputs[0], result(node)),
    "select": (node, ctx) => {
        const [condition, a, b] = node.inputs;
        return `torch.where(${ctx.tensor(condition, "bool")}, ${ctx.tensor(a, result(node))}, ${ctx.tensor(b, result(node))})`;
    },
    "stopGradient": (node, ctx) => `${ctx.tensor(node.inputs[0], result(node))}.detach()`,
    "reduceSum": (node, ctx) => {
        const { axes, args } = reduction(node);
        return axes.length === 0 ? ctx.tensor(node.inputs[0], result(node)) : `${ctx.ref(node.inputs[0])}.sum(${args}, dtype=${torchDType(result(node))})`;
    },
    "reduceMean": (node, ctx) => {
        const { axes, args } = reduction(node);
        const x = ctx.tensor(node.inputs[0], result(node));
        return axes.length === 0 ? x : `${x}.mean(${args})`;
    },
    // The largest of bools is "any".
    "reduceMax": (node, ctx) => {
        const { axes, args } = reduction(node);
        const x = ctx.ref(node.inputs[0]);
        if (axes.length === 0) {
            return x;
        }
        return result(node) === "bool" ? `${x}.any(${args})` : `${x}.amax(${args})`;
    },
    // As GradWeaver's: the first index of the largest, NaN the largest. PyTorch compares no bools.
    "argMax": (node, ctx) => {
        const x = node.inputs[0];
        const values = x.dtype === "bool" ? ctx.tensor(x, "uint8") : ctx.ref(x);
        return `torch.argmax(${values}, dim=${axisOf(node, node.attrs.axis)}, keepdim=${node.attrs.keepDims ? "True" : "False"}).to(torch.int32)`;
    },
    "cumulativeSum": (node, ctx) => {
        const { axis, exclusive, reverse } = node.attrs;
        const flag = (value) => (value ? "True" : "False");
        return `${ctx.helper("_cumulative_sum")}(${ctx.tensor(node.inputs[0], result(node))}, ${axisOf(node, axis)}, ${flag(exclusive)}, ${flag(reverse)}, ${torchDType(result(node))})`;
    },
    "variance": (node, ctx) => {
        const { axes, args } = reduction(node);
        const x = ctx.tensor(node.inputs[0], result(node));
        return axes.length === 0 ? `torch.zeros_like(${x})` : `${x}.var(${args}, correction=0)`;
    },
    "reshape": (node, ctx) => `${ctx.ref(node.inputs[0])}.reshape(${ctx.dims(node.attrs.shape)})`,
    "transpose": (node, ctx) => `${ctx.ref(node.inputs[0])}.permute(${tuple(transposeAxes(node.attrs.axes, node.inputs[0].shape.length))})`,
    "broadcastTo": (node, ctx) => `${ctx.ref(node.inputs[0])}.expand(${ctx.dims(node.attrs.shape)})`,
    "dim": (node, ctx) => `torch.tensor(${ctx.ref(node.inputs[0])}.shape[${normalizeAxis(node.attrs.axis, node.inputs[0].shape.length)}], dtype=torch.int32, device=${ctx.device()})`,
    "matmul": call("torch.matmul"),
    "conv2d": convolution("_conv2d", 2),
    "conv2dTranspose": transposedConvolution("_conv2d_transpose"),
    "conv3d": convolution("_conv3d", 3),
    "conv3dTranspose": transposedConvolution("_conv3d_transpose"),
    "gather": (node, ctx) => `${ctx.helper("_gather")}(${ctx.ref(node.inputs[0])}, ${ctx.ref(node.inputs[1])})`,
    "concat": (node, ctx) => `torch.cat([${node.inputs.map((input) => ctx.tensor(input, result(node))).join(", ")}], dim=${normalizeAxis(node.attrs.axis, node.inputs[0].shape.length)})`,
    "slice": (node, ctx) => `${ctx.ref(node.inputs[0])}.narrow(${normalizeAxis(node.attrs.axis, node.inputs[0].shape.length)}, ${node.attrs.start}, ${node.attrs.size})`,
    "indexSelect": (node, ctx) => `${ctx.helper("_index_select")}(${ctx.tensor(node.inputs[0], result(node))}, ${ctx.tensor(node.inputs[1], node.inputs[1].dtype)}, ${axisOf(node, node.attrs.axis)})`,
    // Composite ops that PyTorch has as they are: written as one call, not as their decompositions.
    "flip": (node, ctx) => `torch.flip(${ctx.tensor(node.inputs[0], result(node))}, ${tuple(node.attrs.axes.map((axis) => axisOf(node, axis)))})`,
    "roll": (node, ctx) => `torch.roll(${ctx.tensor(node.inputs[0], result(node))}, ${node.attrs.shift}, ${axisOf(node, node.attrs.axis)})`,
    "tile": (node, ctx) => `${ctx.tensor(node.inputs[0], result(node))}.repeat(${tuple(node.attrs.reps)})`,
    "repeat": (node, ctx) => `torch.repeat_interleave(${ctx.tensor(node.inputs[0], result(node))}, ${node.attrs.repeats}, dim=${axisOf(node, node.attrs.axis)})`,
    "stack": (node, ctx) => `torch.stack([${node.inputs.map((input) => ctx.tensor(input, result(node))).join(", ")}], dim=${normalizeAxis(node.attrs.axis, node.inputs[0].shape.length + 1)})`,
    // The smallest of bools is "all".
    "reduceMin": (node, ctx) => {
        const { axes, args } = reduction(node);
        const x = ctx.ref(node.inputs[0]);
        if (axes.length === 0) {
            return x;
        }
        return result(node) === "bool" ? `${x}.all(${args})` : `${x}.amin(${args})`;
    },
    "argMin": (node, ctx) => {
        const x = node.inputs[0];
        const values = x.dtype === "bool" ? ctx.tensor(x, "uint8") : ctx.ref(x);
        return `torch.argmin(${values}, dim=${axisOf(node, node.attrs.axis)}, keepdim=${node.attrs.keepDims ? "True" : "False"}).to(torch.int32)`;
    },
    // Of no axes, x itself (exp, then log, of x shifted by itself).
    "logSumExp": (node, ctx) => {
        const { axes, args } = reduction(node);
        const x = ctx.tensor(node.inputs[0], result(node));
        return axes.length === 0 ? x : `torch.logsumexp(${x}, ${args})`;
    },
    "reduceAny": (node, ctx) => {
        const { axes, args } = reduction(node);
        const x = ctx.tensor(node.inputs[0], "bool");
        return axes.length === 0 ? x : `${x}.any(${args})`;
    },
    "reduceAll": (node, ctx) => {
        const { axes, args } = reduction(node);
        const x = ctx.tensor(node.inputs[0], "bool");
        return axes.length === 0 ? x : `${x}.all(${args})`;
    },
    "softmax": (node, ctx) => `torch.softmax(${ctx.tensor(node.inputs[0], result(node))}, dim=${node.attrs.axis})`,
    "logSoftmax": (node, ctx) => `torch.log_softmax(${ctx.tensor(node.inputs[0], result(node))}, dim=${node.attrs.axis})`,
    "normalize": (node, ctx) => {
        const [x, scale, offset] = node.inputs;
        const axes = normalizeAxes(node.attrs.axes, x.shape.length);
        const [a, b, c] = [x, scale, offset].map((value) => ctx.tensor(value, result(node)));
        return `${ctx.helper("_normalize")}(${a}, ${b}, ${c}, ${tuple(axes)}, ${literal(node.attrs.epsilon, "float")})`;
    },
    // In the dtype that GradWeaver divides in: the operands' promoted float, float32 for packed ones.
    "quantize": (node, ctx) => {
        const [x, scale] = node.inputs;
        const promoted = promote(x.dtype, scale.dtype);
        const calculated = getDType(promoted).packed ? "float32" : promoted;
        const { smallest, largest } = integerRange(result(node));
        return `${ctx.helper("_quantize")}(${ctx.tensor(x, calculated)}, ${ctx.tensor(scale, calculated)}, ${smallest}, ${largest}, ${torchDType(result(node))})`;
    },
    // Composite, and simpler as one product than as its decomposition.
    "dequantize": (node, ctx) => `${ctx.tensor(node.inputs[0], result(node))} * ${ctx.as(node.inputs[1], result(node))}`
};

// Ops that only a training step has, which the inference pass of a model does not hold.
export const NOT_EXPORTED = new Set(["assign", "randomUniform", "randomNormal", "conv2dKernelGradient", "conv3dKernelGradient", "scatterAdd", "indexAdd", "normalizeGrad"]);
