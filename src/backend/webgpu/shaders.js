// Compute shaders of the "webgpu" backend for the ops that are not element-wise: matrix
// products, reductions and the ops that move elements around. Each function builds the WGSL
// source for one node with concrete shapes, and the grid of workgroups to run it with.
// `target` is { f16, maxWorkgroups } of the device.
//
// `matmul` is the one hand-tuned kernel of the plan (tiles in workgroup memory). The others
// are memory-bound and kept simple. Narrow dtypes are read into the type they are calculated
// in, summed there, and rounded once at the end, as on the host.

import { getDType } from "../../core/dtype.js";
import { normalizeAxes, sizeOf } from "../../core/graph/shape.js";
import { transposeAxes } from "../../ops/definitions/shape.js";
import { stridesOf } from "../../ops/reference/util.js";
import { broadcastSteps, gridFor, offsetExpression, Shader } from "./wgsl.js";

const WORKGROUP = 256;
// Matrix products work in square tiles of this size.
const TILE = 16;
const ZERO = { "f32": "0.0", "i32": "0i", "u32": "0u" };

/**
 * Matrix product of [rows, inner] and [inner, columns]. Each workgroup computes a tile of the
 * result; for each step along the inner dimension, it loads a tile of both matrices into
 * workgroup memory, so that each element is read from the buffers once per workgroup instead
 * of once per result element. Grids larger than the device allows loop over the tiles.
 * Floats are summed in float32 (the host sums in doubles); integers wrap exactly as on the host.
 */
export function matmulShader(node, target) {
    const shader = new Shader(target);
    const [a, b] = node.inputs;
    const { dtype } = node.output;
    const [rows, inner] = a.shape;
    const columns = b.shape[1];
    const rowTiles = Math.ceil(rows / TILE);
    const columnTiles = Math.ceil(columns / TILE);
    const gridX = Math.max(1, Math.min(columnTiles, shader.maxWorkgroups));
    const gridY = Math.max(1, Math.min(rowTiles, shader.maxWorkgroups));
    const type = shader.computeOf(dtype);
    const zero = ZERO[type];
    const lines = [
        ...shader.buffers([a.dtype, b.dtype], [dtype]),
        "",
        `var<workgroup> tileA: array<array<${type}, ${TILE}>, ${TILE}>;`,
        `var<workgroup> tileB: array<array<${type}, ${TILE}>, ${TILE}>;`,
        "",
        `@compute @workgroup_size(${TILE}, ${TILE})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    for (var rowTile = group.y; rowTile < ${rowTiles}u; rowTile += ${gridY}u) {`,
        `        for (var columnTile = group.x; columnTile < ${columnTiles}u; columnTile += ${gridX}u) {`,
        `            let row = rowTile * ${TILE}u + local.y;`,
        `            let column = columnTile * ${TILE}u + local.x;`,
        `            var sum = ${zero};`,
        `            for (var start = 0u; start < ${inner}u; start += ${TILE}u) {`,
        "                let ka = start + local.x;",
        `                var left = ${zero};`,
        `                if (row < ${rows}u && ka < ${inner}u) {`,
        `                    let x = ${shader.load(`input0[row * ${inner}u + ka]`, a.dtype)};`,
        `                    left = ${shader.widen("x", a.dtype, type)};`,
        "                }",
        "                tileA[local.y][local.x] = left;",
        "                let kb = start + local.y;",
        `                var right = ${zero};`,
        `                if (kb < ${inner}u && column < ${columns}u) {`,
        `                    let y = ${shader.load(`input1[kb * ${columns}u + column]`, b.dtype)};`,
        `                    right = ${shader.widen("y", b.dtype, type)};`,
        "                }",
        "                tileB[local.y][local.x] = right;",
        "                workgroupBarrier();",
        `                for (var k = 0u; k < ${TILE}u; k++) {`,
        "                    sum += tileA[local.y][k] * tileB[k][local.x];",
        "                }",
        "                workgroupBarrier();",
        "            }",
        `            if (row < ${rows}u && column < ${columns}u) {`,
        `                output0[row * ${columns}u + column] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "            }",
        "        }",
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": [gridX, gridY, 1], "count": rows * columns };
}

/**
 * reduceSum and reduceMean over any axes. The kept axes number the results, the reduced axes
 * number the elements that each result adds up. Short sums take one invocation per result;
 * long ones take a workgroup per result, whose invocations add every 256th element and then
 * combine their partial sums in workgroup memory.
 */
// The smallest value of a dtype, as a WGSL expression of its compute type: where reduceMax
// starts for an axis of size 0, as on the host. WGSL refuses an infinite constant, so
// -Infinity is made from bits and a value the shader computes (o & 0u is 0).
function smallestOf(dtype, type) {
    const { kind, bits, signed } = getDType(dtype);
    if (kind === "float") {
        return "bitcast<f32>(0xff800000u | (o & 0u))";
    }
    if (kind === "int" && signed) {
        return bits === 32 ? "bitcast<i32>(0x80000000u)" : `${-(2 ** (bits - 1))}i`;
    }
    return ZERO[type];
}

export function reduceShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const reduced = new Set(normalizeAxes(node.attrs.axes, x.shape.length));
    const strides = stridesOf(x.shape);
    const keptAxes = x.shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced];
    const keptShape = keptAxes.map((axis) => x.shape[axis]);
    const reducedShape = reducedAxes.map((axis) => x.shape[axis]);
    const results = sizeOf(keptShape);
    const count = sizeOf(reducedShape);
    const base = offsetExpression("o", keptShape, keptAxes.map((axis) => strides[axis]));
    const offset = offsetExpression("r", reducedShape, reducedAxes.map((axis) => strides[axis]));
    const type = shader.computeOf(dtype);
    // reduceMax keeps the largest value so far, starting from the first element of the row
    // (taking it twice changes nothing), so that it needs no smallest value to start from.
    const max = node.op === "reduceMax";
    const combine = max ? (a, b) => shader.max(a, b, type) : (a, b) => `${a} + ${b}`;
    let finish = (sum) => sum;
    if (node.op === "reduceMean") {
        // A mean of nothing is 0 / 0, which is NaN, as on the host. WGSL refuses a NaN constant,
        // so its bits are made from a value the shader computes (o & 0u is 0).
        finish = count === 0 ? () => "bitcast<f32>(0x7fc00000u | (o & 0u))" : (sum) => `${sum} / ${count}.0`;
    }
    const result = (sum) => shader.store(shader.round(finish(sum), dtype), dtype);
    const element = () => shader.widen("x", x.dtype, type);
    const first = () => [`let firstValue = ${shader.load("input0[base]", x.dtype)};`, `sum = ${shader.widen("firstValue", x.dtype, type)};`];
    const lines = shader.buffers([x.dtype], [dtype]);
    if (count <= WORKGROUP) {
        const grid = gridFor(results, WORKGROUP, shader.maxWorkgroups);
        let start = [`var sum = ${ZERO[type]};`];
        if (max) {
            start = count === 0 ? [`var sum = ${smallestOf(dtype, type)};`] : [`var sum = ${ZERO[type]};`, ...first()];
        }
        lines.push(
            "",
            `@compute @workgroup_size(${WORKGROUP})`,
            "fn main(@builtin(global_invocation_id) id: vec3u) {",
            `    let o = id.x + id.y * ${grid.stride}u;`,
            `    if (o >= ${results}u) {`,
            "        return;",
            "    }",
            `    let base = ${base};`,
            ...start.map((line) => `    ${line}`),
            `    for (var r = ${max ? 1 : 0}u; r < ${count}u; r++) {`,
            `        let x = ${shader.load(`input0[base + ${offset}]`, x.dtype)};`,
            `        sum = ${combine("sum", element())};`,
            "    }",
            `    output0[o] = ${result("sum")};`,
            "}"
        );
        return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": results };
    }
    const gridX = Math.max(1, Math.min(results, shader.maxWorkgroups));
    const gridY = Math.max(1, Math.ceil(results / gridX));
    lines.push(
        "",
        `var<workgroup> partial: array<${type}, ${WORKGROUP}>;`,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    let o = group.x + group.y * ${gridX}u;`,
        `    let valid = o < ${results}u;`,
        `    var sum = ${ZERO[type]};`,
        "    if (valid) {",
        `        let base = ${base};`,
        ...(max ? first().map((line) => `        ${line}`) : []),
        `        for (var r = local.x; r < ${count}u; r += ${WORKGROUP}u) {`,
        `            let x = ${shader.load(`input0[base + ${offset}]`, x.dtype)};`,
        `            sum = ${combine("sum", element())};`,
        "        }",
        "    }",
        "    partial[local.x] = sum;",
        "    workgroupBarrier();",
        `    for (var width = ${WORKGROUP / 2}u; width > 0u; width = width / 2u) {`,
        "        if (local.x < width) {",
        `            partial[local.x] = ${combine("partial[local.x]", "partial[local.x + width]")};`,
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (valid && local.x == 0u) {",
        `        output0[o] = ${result("partial[0]")};`,
        "    }",
        "}"
    );
    return { "source": shader.source(lines), "workgroups": [gridX, gridY, 1], "count": results };
}

// out[i] = in[offset(i)]: one invocation per result element. Input and result have the same
// dtype, so elements are copied as they are stored.
function gatherShader(input, output, steps, target) {
    const shader = new Shader(target);
    const count = sizeOf(output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([input.dtype], [output.dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    output0[i] = input0[${offsetExpression("i", output.shape, steps)}];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

export function transposeShader(node, target) {
    const [x] = node.inputs;
    const strides = stridesOf(x.shape);
    // Moving along result dimension d moves along input dimension axes[d].
    const axes = transposeAxes(node.attrs.axes, x.shape.length);
    return gatherShader(x, node.output, axes.map((axis) => strides[axis]), target);
}

export function broadcastShader(node, target) {
    const [x] = node.inputs;
    return gatherShader(x, node.output, broadcastSteps(x.shape, node.output.shape), target);
}
