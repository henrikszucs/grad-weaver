// What a product kernel stores for each result element (matmul and conv2d, to which dense,
// conv2dBias and dequantizedDense add a bias and an activation).

// The position of the bias among the inputs of the ops that have one.
const BIAS = { "dense": 2, "conv2dBias": 2, "dequantizedDense": 3 };

/**
 * What a product kernel stores for the sum of a result element: the sum rounded to the result's
 * dtype; for dense, conv2dBias and dequantizedDense (BIAS) then the bias of its unit added and
 * rounded, then the activation, which keeps NaN as relu does.
 */
export function stored(shader, node, sum, unit) {
    const { dtype } = node.output;
    let value = shader.round(sum, dtype);
    const at = BIAS[node.op];
    if (at !== undefined) {
        const bias = node.inputs[at];
        const type = shader.computeOf(dtype);
        value = shader.round(`${value} + ${shader.widen(shader.load(`input${at}[${unit}]`, bias.dtype), bias.dtype, type)}`, dtype);
        if (node.attrs.activation === "relu") {
            value = shader.relu(`(${value})`, type);
        }
    }
    return shader.store(value, dtype);
}
