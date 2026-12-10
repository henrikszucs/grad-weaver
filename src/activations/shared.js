// What the activations share with the layers, losses and optimizers: a value in a given dtype
// (inDType), a calculation on floats (onFloats), and leaky ReLU of any slope (the "leakyRelu"
// activation, and the LeakyReLU layer).

import { getDType } from "../core/dtype/index.js";

// `value` in `dtype`: cast only if it is in another dtype.
export const inDType = (ops, value, dtype) => (value.dtype === dtype ? value : ops.cast(value, dtype));

/**
 * An activation made of several ops, which calculates on floats. An integer or bool input becomes
 * float32 first, as it does for sigmoid and tanh. A float input keeps its dtype: where a constant
 * promotes the result (a packed float times a plain number is float32), it is cast back, as
 * Dropout does.
 */
export function onFloats(calculate) {
    return (x, ops) => {
        const input = getDType(x.dtype).kind === "float" ? x : ops.cast(x, "float32");
        return inDType(ops, calculate(input, ops), input.dtype);
    };
}

// x where it is above 0, and `slope` times x elsewhere. A select, so that the gradient is the
// incoming one or `slope` times it.
export const leakyRelu = (slope) => onFloats((x, ops) => ops.select(ops.greater(x, 0), x, ops.mul(x, slope)));
