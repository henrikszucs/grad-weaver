// The element-wise ONNX ops as ours: arithmetic (ONNX's integer Div truncates, ours gives a float,
// so it is truncated and cast back), comparisons and logic, Where, Cast (int64 as int32) and
// CastLike (to its second input's dtype, whose values it does not read), Clip,
// the activations (those we have as ops by them; LeakyRelu, HardSigmoid, HardSwish, PRelu and Gelu
// by their formulas), Mod by its fmod, Identity, and Dropout: absent from the inference pass and
// active in the training pass at the file's ratio (decision 4 of the model formats plan).

import { getDType } from "../../../../core/dtype/index.js";
import { contextOf as randomContext } from "../../../build/forward.js";
import { dropValues } from "../../../../layers/dropout.js";
import { DTYPES, dtypeName } from "../tensors.js";

const isFloat = (tensor) => getDType(tensor.dtype).kind === "float";

// One of our ops on every input.
const same = (op) => (ctx) => ctx.ops[op](...Array.from({ "length": ctx.count }, (_, index) => ctx.tensor(index)));

// Ours on two operands of ONNX's one dtype, the result back in it (pow promotes where ONNX does not).
const keeping = (op) => (ctx) => {
    const a = ctx.tensor(0);
    const result = ctx.ops[op](a, ctx.tensor(1));
    return result.dtype === a.dtype ? result : ctx.ops.cast(result, a.dtype);
};

// An op of any number of inputs (Max, Min, Sum) as ours on pairs, in order.
const folded = (op) => (ctx) => Array.from({ "length": ctx.count }, (_, index) => ctx.tensor(index)).reduce((a, b) => ctx.ops[op](a, b));

function divide(ctx) {
    const [a, b] = [ctx.tensor(0), ctx.tensor(1)];
    return isFloat(a) ? ctx.ops.div(a, b) : ctx.ops.cast(ctx.ops.trunc(ctx.ops.div(a, b)), a.dtype);
}

// ONNX's Mod: floored for fmod 0 (ours), truncated for fmod 1, the floored one moved by the divisor
// where its sign differs from x's.
function modulo(ctx) {
    const { ops } = ctx;
    const [x, y] = [ctx.tensor(0), ctx.tensor(1)];
    const floored = ops.mod(x, y);
    if (!ctx.attr("fmod", 0)) {
        return floored;
    }
    const differs = ops.logicalAnd(ops.notEqual(floored, 0), ops.notEqual(ops.sign(floored), ops.sign(x)));
    return ops.select(differs, ops.sub(floored, y), floored);
}

function cast(ctx) {
    const code = ctx.attr("to");
    const dtype = DTYPES.get(code);
    if (dtype === undefined) {
        throw ctx.fail(`casts to ${dtypeName(code)}, which GradWeaver has no dtype for`);
    }
    return ctx.ops.cast(ctx.tensor(0), dtype === "int64" ? "int32" : dtype);
}

// CastLike: a Cast to its second input's dtype (a constant's, or a value of the graph's).
function castLike(ctx) {
    const target = ctx.record(1);
    const dtype = target.kind === "constant" ? target.dtype : target.tensor.dtype;
    return ctx.ops.cast(ctx.tensor(0), dtype === "int64" ? "int32" : dtype);
}

// Clip by its bounds: inputs from opset 11, attributes before; either may be left out.
function clip(ctx) {
    const { ops } = ctx;
    let x = ctx.tensor(0);
    const bound = (index, name) => (ctx.opset >= 11 ? (ctx.has(index) ? ctx.tensor(index) : null) : ctx.attr(name, null));
    const [low, high] = [bound(1, "min"), bound(2, "max")];
    if (low !== null && high !== null && typeof low !== "number") {
        return ops.clip(x, low, high);
    }
    x = low === null ? x : ops.maximum(x, low);
    return high === null ? x : ops.minimum(x, high);
}

const leakyRelu = (ctx, slope) => {
    const x = ctx.tensor(0);
    return ctx.ops.select(ctx.ops.greater(x, 0), x, ctx.ops.mul(x, slope));
};
const hardSigmoid = (ops, x, alpha, beta) => ops.maximum(ops.minimum(ops.add(ops.mul(x, alpha), beta), 1), 0);

function gelu(ctx) {
    const { ops } = ctx;
    const x = ctx.tensor(0);
    if (ctx.attr("approximate", "none") === "tanh") {
        const inner = ops.mul(ops.add(x, ops.mul(ops.mul(ops.mul(x, x), x), 0.044715)), Math.sqrt(2 / Math.PI));
        return ops.mul(ops.mul(x, 0.5), ops.add(ops.tanh(inner), 1));
    }
    return ops.mul(ops.mul(x, 0.5), ops.add(ops.erf(ops.div(x, Math.SQRT2)), 1));
}

// Infinite values, of either sign or one (IsInf's detect_negative and detect_positive).
function isInf(ctx) {
    const { ops } = ctx;
    const x = ctx.tensor(0);
    const [negative, positive] = [ctx.attr("detect_negative", 1), ctx.attr("detect_positive", 1)];
    if (negative && positive) {
        return ops.equal(ops.abs(x), Infinity);
    }
    return negative ? ops.equal(x, -Infinity) : positive ? ops.equal(x, Infinity) : ops.notEqual(x, x);
}

function dropout(ctx) {
    const x = ctx.record(0);
    const ratio = ctx.opset >= 12 ? (ctx.has(1) ? ctx.known(1, "ratio")[0] : 0.5) : ctx.attr("ratio", 0.5);
    if (!ctx.training || ratio === 0) {
        return [x];
    }
    // The stream of its draws named by its node, as a layer's are by its name.
    const context = randomContext(ctx.graph, ctx.ops, `onnx:${ctx.node.name || ctx.node.outputs[0]}`, true, null);
    return [dropValues(ctx.ops, context, ctx.tensor(0), ratio, 0)];
}

export const ELEMENTWISE = {
    "Add": same("add"),
    "Sub": same("sub"),
    "Mul": same("mul"),
    "Div": divide,
    "Pow": keeping("pow"),
    "Mod": modulo,
    "Max": folded("maximum"),
    "Min": folded("minimum"),
    "Sum": folded("add"),
    "Mean": (ctx) => ctx.ops.div(folded("add")(ctx), ctx.count),
    "Neg": same("neg"),
    "Abs": same("abs"),
    "Sqrt": same("sqrt"),
    "Reciprocal": same("reciprocal"),
    "Exp": same("exp"),
    "Log": same("log"),
    "Sin": same("sin"),
    "Cos": same("cos"),
    "Tanh": same("tanh"),
    "Erf": same("erf"),
    "Floor": same("floor"),
    "Ceil": same("ceil"),
    "Round": same("round"),
    "Sign": same("sign"),
    "Relu": same("relu"),
    "Sigmoid": same("sigmoid"),
    "Softplus": same("softplus"),
    "Softsign": same("softsign"),
    "Mish": same("mish"),
    "Elu": (ctx) => ctx.ops.elu(ctx.tensor(0), ctx.attr("alpha", 1)),
    "Selu": (ctx) => {
        const [alpha, gamma] = [ctx.attr("alpha", 1.67326319217681884765625), ctx.attr("gamma", 1.05070102214813232421875)];
        const x = ctx.tensor(0);
        return ctx.ops.mul(ctx.ops.select(ctx.ops.greater(x, 0), x, ctx.ops.mul(ctx.ops.sub(ctx.ops.exp(x), 1), alpha)), gamma);
    },
    "LeakyRelu": (ctx) => leakyRelu(ctx, ctx.attr("alpha", 0.01)),
    "PRelu": (ctx) => leakyRelu(ctx, ctx.tensor(1)),
    "HardSigmoid": (ctx) => hardSigmoid(ctx.ops, ctx.tensor(0), ctx.attr("alpha", 0.2), ctx.attr("beta", 0.5)),
    "HardSwish": (ctx) => ctx.ops.mul(ctx.tensor(0), hardSigmoid(ctx.ops, ctx.tensor(0), 1 / 6, 0.5)),
    "Gelu": gelu,
    "Equal": same("equal"),
    "Greater": same("greater"),
    "Less": same("less"),
    "GreaterOrEqual": same("greaterEqual"),
    "LessOrEqual": same("lessEqual"),
    "Not": same("logicalNot"),
    "And": same("logicalAnd"),
    "Or": same("logicalOr"),
    "Xor": same("logicalXor"),
    "IsNaN": same("isNaN"),
    "IsInf": isInf,
    "Where": same("select"),
    "Cast": cast,
    "CastLike": castLike,
    "Clip": clip,
    "Identity": (ctx) => [ctx.record(0)],
    "Dropout": dropout
};
