// Reference kernel of quantize (ops/definitions/quantize.js), the one primitive op of scaled
// quantization.

import { getDType, integerRange, promote } from "../../core/dtype/index.js";
import { roundHalfEven } from "../../core/packed/index.js";
import { defineReferenceKernel } from "./registry.js";
import { binary } from "./util.js";

// x / scale, calculated in the array of the dtype the two promote to (float32 for packed floats,
// as every kernel calculates them), then rounded to the nearest integer (halfway cases to the
// even one, as packed integers round) and saturated to the codes' dtype; NaN gives 0.
defineReferenceKernel("quantize", (inputs, attrs, output) => {
    const [x, scale] = inputs;
    const quotient = castRounding(promote(x.dtype, scale.dtype));
    const { smallest, largest } = integerRange(attrs.dtype);
    const code = (a, b) => {
        const value = quotient(a / b);
        return Number.isNaN(value) ? 0 : Math.min(largest, Math.max(smallest, roundHalfEven(value)));
    };
    return binary(code)(inputs, attrs, output);
});

// What storing a number in a float dtype does to it (quantize's quotient).
function castRounding(dtype) {
    const { array } = getDType(dtype);
    if (array === Float64Array) {
        return (value) => value;
    }
    const slot = new array(1);
    return (value) => {
        slot[0] = value;
        return slot[0];
    };
}
