// The matrix product shader, a tiled product (tiled.js). It also computes dense (with stored()
// of stored.js) and quantizedMatmul.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { Shader } from "../wgsl/index.js";
import { stored } from "./stored.js";
import { tiledProduct } from "./tiled.js";

// quantizedMatmul's result from the int32 sum of the codes: converted to the result's dtype
// (exactly as the host rounds), times the scale of its row, then of its column. A scale of one
// element is the same for all.
function rescaled(shader, node, sum, row, column) {
    const { dtype } = node.output;
    const [, aScale, , bScale] = node.inputs;
    const type = shader.computeOf(dtype);
    const at = (scale, index) => (scale.shape.reduce((count, size) => count * size, 1) === 1 ? "0u" : index);
    let value = shader.round(shader.widen(sum, "int32", type), dtype);
    value = shader.round(`${value} * ${shader.load(`input1[${at(aScale, row)}]`, aScale.dtype)}`, dtype);
    value = shader.round(`${value} * ${shader.load(`input3[${at(bScale, column)}]`, bScale.dtype)}`, dtype);
    return shader.store(value, dtype);
}

/**
 * Matrix product of [rows, inner] and [inner, columns], or a batch of them (see productLayout()),
 * as a tiled product: each workgroup computes a tile of the result, each invocation a block of
 * it, from tiles of both matrices in workgroup memory. Floats are summed in float32 (the host
 * sums in doubles); integers wrap exactly as on the host.
 */
export function matmulShader(node, target) {
    const shader = new Shader(target);
    // quantizedMatmul takes [a, aScale, b, bScale]: its codes are summed as int32.
    const quantized = node.op === "quantizedMatmul";
    const [a, b] = quantized ? [node.inputs[0], node.inputs[2]] : node.inputs;
    const bInput = quantized ? "input2" : "input1";
    const { dtype } = node.output;
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    const type = quantized ? "i32" : shader.computeOf(dtype);
    const { lines, workgroups } = tiledProduct({
        "M": rows,
        "N": columns,
        "K": inner,
        type,
        "loadA": [`let value = ${shader.load(`input0[p * ${rows * inner}u + m * ${inner}u + k]`, a.dtype)};`, `return ${shader.widen("value", a.dtype, type)};`],
        "aAlongK": true,
        "loadB": [`let value = ${shader.load(`${bInput}[${batched ? `p * ${inner * columns}u + ` : ""}k * ${columns}u + n]`, b.dtype)};`, `return ${shader.widen("value", b.dtype, type)};`],
        "bAlongN": true,
        "products": count,
        "store": [`output0[p * ${rows * columns}u + m * ${columns}u + n] = ${quantized ? rescaled(shader, node, "sum", "m", "n") : stored(shader, node, "sum", "n")};`],
        "maxWorkgroups": shader.maxWorkgroups,
        "parallelWorkgroups": shader.parallelWorkgroups
    });
    return { "source": shader.source([...shader.buffers(node.inputs.map((input) => input.dtype), [dtype]), "", ...lines]), workgroups, "count": count * rows * columns };
}
