// The matrix product shader, the one hand-tuned kernel of the backend (tiles in workgroup
// memory). It also computes dense (with stored() of stored.js) and quantizedMatmul.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { Shader, ZERO } from "../wgsl/index.js";
import { stored } from "./stored.js";

// Matrix products work in square tiles of this size.
const TILE = 16;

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
 * Matrix product of [rows, inner] and [inner, columns], or a batch of them (see productLayout()).
 * Each workgroup computes a tile of the result; for each step along the inner dimension, it loads
 * a tile of both matrices into workgroup memory, so that each element is read from the buffers
 * once per workgroup instead of once per result element. The third dimension of the grid walks
 * the batch of products. Grids larger than the device allows loop over the tiles and products.
 * Floats are summed in float32 (the host sums in doubles); integers wrap exactly as on the host.
 */
export function matmulShader(node, target) {
    const shader = new Shader(target);
    // quantizedMatmul takes [a, aScale, b, bScale]: its codes are summed as int32.
    const quantized = node.op === "quantizedMatmul";
    const [a, b] = quantized ? [node.inputs[0], node.inputs[2]] : node.inputs;
    const bInput = quantized ? "input2" : "input1";
    const { dtype } = node.output;
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    const rowTiles = Math.ceil(rows / TILE);
    const columnTiles = Math.ceil(columns / TILE);
    const gridX = Math.max(1, Math.min(columnTiles, shader.maxWorkgroups));
    const gridY = Math.max(1, Math.min(rowTiles, shader.maxWorkgroups));
    const gridZ = Math.max(1, Math.min(count, shader.maxWorkgroups));
    const type = quantized ? "i32" : shader.computeOf(dtype);
    const zero = ZERO[type];
    const lines = [
        ...shader.buffers(node.inputs.map((input) => input.dtype), [dtype]),
        "",
        `var<workgroup> tileA: array<array<${type}, ${TILE}>, ${TILE}>;`,
        `var<workgroup> tileB: array<array<${type}, ${TILE}>, ${TILE}>;`,
        "",
        `@compute @workgroup_size(${TILE}, ${TILE})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    for (var product = group.z; product < ${count}u; product += ${gridZ}u) {`,
        `        let aStart = product * ${rows * inner}u;`,
        `        let bStart = ${batched ? `product * ${inner * columns}u` : "0u"};`,
        `        let outStart = product * ${rows * columns}u;`,
        `        for (var rowTile = group.y; rowTile < ${rowTiles}u; rowTile += ${gridY}u) {`,
        `            for (var columnTile = group.x; columnTile < ${columnTiles}u; columnTile += ${gridX}u) {`,
        `                let row = rowTile * ${TILE}u + local.y;`,
        `                let column = columnTile * ${TILE}u + local.x;`,
        `                var sum = ${zero};`,
        `                for (var start = 0u; start < ${inner}u; start += ${TILE}u) {`,
        "                    let ka = start + local.x;",
        `                    var left = ${zero};`,
        `                    if (row < ${rows}u && ka < ${inner}u) {`,
        `                        let x = ${shader.load(`input0[aStart + row * ${inner}u + ka]`, a.dtype)};`,
        `                        left = ${shader.widen("x", a.dtype, type)};`,
        "                    }",
        "                    tileA[local.y][local.x] = left;",
        "                    let kb = start + local.y;",
        `                    var right = ${zero};`,
        `                    if (kb < ${inner}u && column < ${columns}u) {`,
        `                        let y = ${shader.load(`${bInput}[bStart + kb * ${columns}u + column]`, b.dtype)};`,
        `                        right = ${shader.widen("y", b.dtype, type)};`,
        "                    }",
        "                    tileB[local.y][local.x] = right;",
        "                    workgroupBarrier();",
        `                    for (var k = 0u; k < ${TILE}u; k++) {`,
        "                        sum += tileA[local.y][k] * tileB[k][local.x];",
        "                    }",
        "                    workgroupBarrier();",
        "                }",
        `                if (row < ${rows}u && column < ${columns}u) {`,
        `                    output0[outStart + row * ${columns}u + column] = ${quantized ? rescaled(shader, node, "sum", "row", "column") : stored(shader, node, "sum", "column")};`,
        "                }",
        "            }",
        "        }",
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": [gridX, gridY, gridZ], "count": count * rows * columns };
}
