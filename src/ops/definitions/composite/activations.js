// Composite ops of the activation functions that are not primitives: softplus, softsign, elu,
// selu, hardSigmoid, hardSilu, mish, logSigmoid, gelu, geluExact and silu (gw.activations names
// them). Each calculates in floats: an integer or bool input is cast to float32 first, and a float
// keeps its dtype, a packed one by a cast at the end (next to it, the constants are float32, and so
// are the results). They are differentiated through their decompositions, which the backward pass
// works out again from x: written in the graph as their ops, every value between them was kept for
// it (GPT-2's MLP: five float32 values of [4096, 3072] a layer, written by the forward kernel and
// read back, which took 0.36 ms where its result alone takes 0.09).

import { defineOp } from "../../registry.js";
import { asReal, inDType, inputShape, real, realOf } from "../rules.js";

// SELU's constants (Klambauer et al., 2017), as Keras and PyTorch have them.
const SELU_ALPHA = 1.6732632423543772848170429916717;
const SELU_SCALE = 1.0507009873554804934193349852946;

/**
 * Defines an activation op: `calculate(ops, x, attrs)` on x as a float; `attrs` as defineOp's,
 * with `args` their order.
 */
function activation(name, calculate, attrs = {}) {
    defineOp({
        name,
        "inputs": ["x"],
        attrs,
        "args": Object.keys(attrs),
        "elementwise": true,
        "shape": inputShape,
        "dtype": realOf,
        "decompose": (ops, [x], given) => inDType(ops, calculate(ops, asReal(ops, x), given), real(x.dtype))
    });
}

// log(1 + exp(x)), as max(x, 0) + log1p(exp(-|x|)): exp() cannot overflow.
const softplus = (ops, x) => ops.add(ops.maximum(x, 0), ops.log1p(ops.exp(ops.neg(ops.abs(x)))));
// x where it is above 0, alpha (exp(x) - 1) elsewhere (NaN stays NaN). The exponential is taken
// of x - x where x is above 0, 0 for a finite x: its value is not used there, and its gradient,
// 0 times exp(x), would be NaN where exp(x) overflows (at Infinity it still is: x - x is NaN).
// A difference, not select(positive, 0, x): WebGL's compilers make that select of a comparison
// into min(x, 0) or a mask of x's bits, which take NaN for 0 (ANGLE's Direct3D 11, as with relu's
// select in webgl.md), and "webgl2" promises NaN; x minus either keeps it.
function elu(ops, x, alpha) {
    const positive = ops.greater(x, 0);
    const negative = ops.sub(x, ops.select(positive, x, 0));
    return ops.select(positive, x, ops.mul(ops.expm1(negative), alpha));
}
// relu6(x + 3) / 6: 0 up to -3, 1 from 3, a line between (Keras 3's, PyTorch's hardsigmoid).
const hardSigmoid = (ops, x) => ops.div(ops.minimum(ops.maximum(ops.add(x, 3), 0), 6), 6);

activation("softplus", softplus);
// x / (1 + |x|)
activation("softsign", (ops, x) => ops.div(x, ops.add(ops.abs(x), 1)));
activation("elu", (ops, x, { alpha }) => elu(ops, x, alpha), { "alpha": { "type": "number", "default": 1 } });
// SELU: scale elu(x, alpha), with the constants that keep activations normalized.
activation("selu", (ops, x) => ops.mul(elu(ops, x, SELU_ALPHA), SELU_SCALE));
activation("hardSigmoid", hardSigmoid);
// x hardSigmoid(x), also called hard swish.
activation("hardSilu", (ops, x) => ops.mul(x, hardSigmoid(ops, x)));
// GELU as GPT-2 and BERT's original code calculate it, the tanh approximation
// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) (PyTorch's gelu with approximate="tanh").
activation("gelu", (ops, x) => {
    // The cube is of x within [-32, 32], beyond which the tanh is exactly 1 or -1 in every dtype:
    // x cubed overflows a narrow float (float16 from 256), and its gradient would be 0 times Infinity.
    const bounded = ops.clip(x, -32, 32);
    const inner = ops.mul(ops.add(x, ops.mul(ops.mul(ops.mul(bounded, bounded), bounded), 0.044715)), Math.sqrt(2 / Math.PI));
    return ops.mul(ops.mul(x, 0.5), ops.add(ops.tanh(inner), 1));
});
// The exact GELU, x Phi(x) with the normal distribution's Phi: 0.5 x (1 + erf(x / sqrt(2))).
activation("geluExact", (ops, x) => ops.mul(ops.mul(x, 0.5), ops.add(ops.erf(ops.mul(x, Math.SQRT1_2)), 1)));
// SiLU, also called swish: x sigmoid(x).
activation("silu", (ops, x) => ops.mul(x, ops.sigmoid(x)));
// x tanh(softplus(x)) (Misra, 2019).
activation("mish", (ops, x) => ops.mul(x, ops.tanh(softplus(ops, x))));
// log(sigmoid(x)) = -softplus(-x), which cannot overflow.
activation("logSigmoid", (ops, x) => ops.neg(softplus(ops, ops.neg(x))));
