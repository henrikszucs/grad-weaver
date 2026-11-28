// What a product kernel stores for each result element (matmul and conv2d, to which dense and
// conv2dBias add a bias and an activation).

import { ZERO } from "../wgsl/index.js";

/**
 * What a product kernel stores for the sum of a result element: the sum rounded to the result's
 * dtype; for dense and conv2dBias (a third input, the bias) then the bias of its unit added and
 * rounded, then the activation, which keeps NaN as relu does.
 */
export function stored(shader, node, sum, unit) {
    const { dtype } = node.output;
    let value = shader.round(sum, dtype);
    if (node.inputs.length === 3) {
        const bias = node.inputs[2];
        const type = shader.computeOf(dtype);
        value = shader.round(`${value} + ${shader.widen(shader.load(`input2[${unit}]`, bias.dtype), bias.dtype, type)}`, dtype);
        if (node.attrs.activation === "relu") {
            value = `select(${value}, ${ZERO[type]}, ${value} < ${ZERO[type]})`;
        }
    }
    return shader.store(value, dtype);
}
