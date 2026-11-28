// Reference kernel of quantize (ops/definitions/quantize.js), the one primitive op of scaled
// quantization.

import { getDType, promote } from "../../core/dtype/index.js";
import { roundHalfEven } from "../../core/packed/index.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { broadcastMap } from "./util.js";

// x / scale, calculated in the array of the dtype the two promote to (float32 for packed floats,
// as every kernel calculates them), then rounded to the nearest integer (halfway cases to the
// even one, as packed integers round) and saturated to the codes' dtype; NaN gives 0.
defineReferenceKernel("quantize", ([x, scale], { dtype }, output) => {
    const quotient = castRounding(promote(x.dtype, scale.dtype));
    const { bits, signed } = getDType(dtype);
    const smallest = signed ? -(2 ** (bits - 1)) : 0;
    const largest = signed ? 2 ** (bits - 1) - 1 : 2 ** bits - 1;
    const result = allocate(output);
    const mapX = broadcastMap(x.shape, output.shape);
    const mapScale = broadcastMap(scale.shape, output.shape);
    for (let i = 0; i < result.length; i++) {
        const value = quotient(x.data[mapX ? mapX[i] : i] / scale.data[mapScale ? mapScale[i] : i]);
        result[i] = Number.isNaN(value) ? 0 : Math.min(largest, Math.max(smallest, roundHalfEven(value)));
    }
    return result;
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
