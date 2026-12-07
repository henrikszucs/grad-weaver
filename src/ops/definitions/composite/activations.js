// Composite ops of the activation functions that are not primitives: softplus, softsign, elu,
// selu, hardSigmoid, hardSilu, mish and logSigmoid (gw.activations names them). Each calculates in
// floats: an integer or bool input is cast to float32 first, and a float keeps its dtype, a packed
// one by a cast at the end (next to it, the constants are float32, and so are the results). They
// are differentiated through their decompositions.

import { defineOp } from "../../registry.js";
import { real } from "../rules.js";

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
        "shape": ([x]) => x,
        "dtype": ([x]) => real(x),
        "decompose": (ops, [x], given) => {
            const dtype = real(x.dtype);
            const result = calculate(ops, x.dtype === dtype ? x : ops.cast(x, dtype), given);
            return result.dtype === dtype ? result : ops.cast(result, dtype);
        }
    });
}

// log(1 + exp(x)), as max(x, 0) + log1p(exp(-|x|)): exp() cannot overflow.
const softplus = (ops, x) => ops.add(ops.maximum(x, 0), ops.log1p(ops.exp(ops.neg(ops.abs(x)))));
// x where it is above 0, alpha (exp(x) - 1) elsewhere (NaN stays NaN).
const elu = (ops, x, alpha) => ops.select(ops.greater(x, 0), x, ops.mul(ops.expm1(x), alpha));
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
// x tanh(softplus(x)) (Misra, 2019).
activation("mish", (ops, x) => ops.mul(x, ops.tanh(softplus(ops, x))));
// log(sigmoid(x)) = -softplus(-x), which cannot overflow.
activation("logSigmoid", (ops, x) => ops.neg(softplus(ops, ops.neg(x))));
