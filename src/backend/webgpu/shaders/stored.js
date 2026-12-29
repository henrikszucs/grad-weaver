// What a product kernel stores for each result element (matmul and conv2d, to which dense,
// conv2dBias and dequantizedDense add a bias and an activation), and where: in its result, or,
// where the kernel is finished by the element-wise work that alone reads its result
// (core/compiler/epilogues.js), through that work's `finish()` (finish.js), which writes the
// work's outputs in place of the result.

// The position of the bias among the inputs of the ops that have one.
const BIAS = { "dense": 2, "conv2dBias": 2, "dequantizedDense": 3 };

/**
 * The value a product kernel stores for the sum of a result element, in the type the result is
 * calculated in: the sum rounded to the result's dtype; for dense, conv2dBias and
 * dequantizedDense (BIAS) then the bias of its unit added and rounded, then the activation, which
 * keeps NaN as relu does.
 */
export function storedValue(shader, node, sum, unit) {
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
    return value;
}

/** What a product kernel stores for the sum of a result element: storedValue(), as stored. */
export function stored(shader, node, sum, unit) {
    return shader.store(storedValue(shader, node, sum, unit), node.output.dtype);
}

/**
 * The line that stores the sum `sum` of result element `index` (an expression) of a product of
 * `unit` (the index of its bias: its channel, the index along the result's last axis): into the
 * result, or with `finished` (finished()), as the call of the work that finishes it, given the
 * value the result would have held.
 */
export function storeLine(shader, node, index, sum, unit, finished = null) {
    return finished === null ? `output0[${index}] = ${stored(shader, node, sum, unit)};` : `finish(${index}, ${unit}, ${storedValue(shader, node, sum, unit)});`;
}

/**
 * A kernel's finish in `shader`: `finish(shader)` (finish.js) gives { inputs, outputs, helpers },
 * or null without one.
 */
export function finished(shader, finish) {
    return finish === null ? null : finish(shader);
}

/**
 * The bindings of a product kernel of `node`, then the helpers of its finish (finished(), or
 * null): its inputs and its result; finished, its inputs, the work's other inputs and the work's
 * outputs, in place of the result. `packed`: the inputs held packed (Shader.buffers()).
 */
export function productBuffers(shader, node, finishing, packed = new Map()) {
    const inputs = node.inputs.map((input) => input.dtype);
    if (finishing === null) {
        return shader.buffers(inputs, [node.output.dtype], packed);
    }
    return [...shader.buffers([...inputs, ...finishing.inputs], finishing.outputs, packed), "", ...finishing.helpers];
}
