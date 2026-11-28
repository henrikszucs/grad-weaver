// Compute shaders of the "webgpu" backend for the ops that are not element-wise: matrix
// products, reductions and the ops that move elements around. Each function builds the WGSL
// source for one node with concrete shapes, and the grid of workgroups to run it with.
// `target` is { f16, maxWorkgroups } of the device.
//
// `matmul` is the one hand-tuned kernel of the plan (tiles in workgroup memory). The others
// are memory-bound and kept simple. Narrow dtypes are read into the type they are calculated
// in, summed there, and rounded once at the end, as on the host.

import { getDType } from "../../core/dtype.js";
import { normalizeAxes, normalizeAxis, sizeOf } from "../../core/graph/shape.js";
import { hashString } from "../../core/random.js";
import { convolved } from "../../ops/definitions/conv.js";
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

// --- Convolution --------------------------------------------------------------------------------

// Images are [batch, height, width, channels], kernels [height, width, in, out]. Inputs are read
// into the type the result is calculated in, multiplied and added there, and rounded once at
// the end, as in matmul. Padding adds nothing.

function convolutionGeometry(node, height, width, [kernelHeight, kernelWidth]) {
    const [down, across] = node.attrs.strides;
    return {
        down,
        across,
        "top": convolved(height, kernelHeight, down, node.attrs.padding).before,
        "left": convolved(width, kernelWidth, across, node.attrs.padding).before
    };
}

// One invocation per result element: its kernel row, kernel column, then input channel.
export function conv2dShader(node, target) {
    const shader = new Shader(target);
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = node.output.shape;
    const { down, across, top, left } = convolutionGeometry(node, height, width, kernel.shape);
    const count = batch * outHeight * outWidth * outChannels;
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const lines = [
        ...shader.buffers([x.dtype, kernel.dtype], [dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let index = id.x + id.y * ${grid.stride}u;`,
        `    if (index >= ${count}u) {`,
        "        return;",
        "    }",
        `    let o = index % ${outChannels}u;`,
        `    let ow = (index / ${outChannels}u) % ${outWidth}u;`,
        `    let oh = (index / ${outChannels * outWidth}u) % ${outHeight}u;`,
        `    let b = index / ${outChannels * outWidth * outHeight}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var i = 0u; i < ${kernelHeight}u; i++) {`,
        `        let ih = i32(oh * ${down}u + i) - ${top};`,
        `        if (ih < 0 || ih >= ${height}) {`,
        "            continue;",
        "        }",
        `        for (var j = 0u; j < ${kernelWidth}u; j++) {`,
        `            let iw = i32(ow * ${across}u + j) - ${left};`,
        `            if (iw < 0 || iw >= ${width}) {`,
        "                continue;",
        "            }",
        `            let xBase = ((b * ${height}u + u32(ih)) * ${width}u + u32(iw)) * ${inChannels}u;`,
        `            let kernelBase = (i * ${kernelWidth}u + j) * ${inChannels * outChannels}u + o;`,
        `            for (var c = 0u; c < ${inChannels}u; c++) {`,
        `                let a = ${shader.load("input0[xBase + c]", x.dtype)};`,
        `                let w = ${shader.load(`input1[kernelBase + c * ${outChannels}u]`, kernel.dtype)};`,
        `                sum += ${shader.widen("a", x.dtype, type)} * ${shader.widen("w", kernel.dtype, type)};`,
        "            }",
        "        }",
        "    }",
        `    output0[index] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

// One invocation per result element (the convolution's input side): kernel row, kernel column,
// then output channel.
export function conv2dTransposeShader(node, target) {
    const shader = new Shader(target);
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [batch, height, width] = node.output.shape;
    const { down, across, top, left } = convolutionGeometry(node, height, width, kernel.shape);
    const count = batch * height * width * channels;
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const lines = [
        ...shader.buffers([x.dtype, kernel.dtype], [dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let index = id.x + id.y * ${grid.stride}u;`,
        `    if (index >= ${count}u) {`,
        "        return;",
        "    }",
        `    let c = index % ${channels}u;`,
        `    let w = (index / ${channels}u) % ${width}u;`,
        `    let h = (index / ${channels * width}u) % ${height}u;`,
        `    let b = index / ${channels * width * height}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var i = 0u; i < ${kernelHeight}u; i++) {`,
        `        let shiftedH = i32(h) + ${top} - i32(i);`,
        `        if (shiftedH < 0 || shiftedH % ${down} != 0 || shiftedH / ${down} >= ${inHeight}) {`,
        "            continue;",
        "        }",
        `        let oh = u32(shiftedH / ${down});`,
        `        for (var j = 0u; j < ${kernelWidth}u; j++) {`,
        `            let shiftedW = i32(w) + ${left} - i32(j);`,
        `            if (shiftedW < 0 || shiftedW % ${across} != 0 || shiftedW / ${across} >= ${inWidth}) {`,
        "                continue;",
        "            }",
        `            let ow = u32(shiftedW / ${across});`,
        `            let xBase = ((b * ${inHeight}u + oh) * ${inWidth}u + ow) * ${outChannels}u;`,
        `            let kernelBase = ((i * ${kernelWidth}u + j) * ${channels}u + c) * ${outChannels}u;`,
        `            for (var o = 0u; o < ${outChannels}u; o++) {`,
        `                let a = ${shader.load("input0[xBase + o]", x.dtype)};`,
        `                let k = ${shader.load("input1[kernelBase + o]", kernel.dtype)};`,
        `                sum += ${shader.widen("a", x.dtype, type)} * ${shader.widen("k", kernel.dtype, type)};`,
        "            }",
        "        }",
        "    }",
        `    output0[index] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

// One workgroup per kernel element. Its sum runs over the batch and every result position,
// which is long, so the workgroup's invocations share it and add their parts in a tree.
export function conv2dKernelGradientShader(node, target) {
    const shader = new Shader(target);
    const [x, gradient] = node.inputs;
    const { dtype } = node.output;
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = node.attrs.size;
    const { down, across, top, left } = convolutionGeometry(node, height, width, node.attrs.size);
    const count = kernelHeight * kernelWidth * inChannels * outChannels;
    const positions = batch * outHeight * outWidth;
    const gridX = Math.max(1, Math.min(count, shader.maxWorkgroups));
    const gridY = Math.max(1, Math.ceil(count / gridX));
    const type = shader.computeOf(dtype);
    const lines = [
        ...shader.buffers([x.dtype, gradient.dtype], [dtype]),
        "",
        `var<workgroup> partial: array<${type}, ${WORKGROUP}>;`,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    let element = group.x + group.y * ${gridX}u;`,
        `    let valid = element < ${count}u;`,
        `    var sum = ${ZERO[type]};`,
        "    if (valid) {",
        `        let o = element % ${outChannels}u;`,
        `        let c = (element / ${outChannels}u) % ${inChannels}u;`,
        `        let j = (element / ${outChannels * inChannels}u) % ${kernelWidth}u;`,
        `        let i = element / ${outChannels * inChannels * kernelWidth}u;`,
        `        for (var p = local.x; p < ${positions}u; p += ${WORKGROUP}u) {`,
        `            let ow = p % ${outWidth}u;`,
        `            let oh = (p / ${outWidth}u) % ${outHeight}u;`,
        `            let b = p / ${outWidth * outHeight}u;`,
        `            let ih = i32(oh * ${down}u + i) - ${top};`,
        `            let iw = i32(ow * ${across}u + j) - ${left};`,
        `            if (ih >= 0 && ih < ${height} && iw >= 0 && iw < ${width}) {`,
        `                let a = ${shader.load(`input0[((b * ${height}u + u32(ih)) * ${width}u + u32(iw)) * ${inChannels}u + c]`, x.dtype)};`,
        `                let g = ${shader.load(`input1[p * ${outChannels}u + o]`, gradient.dtype)};`,
        `                sum += ${shader.widen("a", x.dtype, type)} * ${shader.widen("g", gradient.dtype, type)};`,
        "            }",
        "        }",
        "    }",
        "    partial[local.x] = sum;",
        "    workgroupBarrier();",
        `    for (var span = ${WORKGROUP / 2}u; span > 0u; span = span / 2u) {`,
        "        if (local.x < span) {",
        "            partial[local.x] = partial[local.x] + partial[local.x + span];",
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (valid && local.x == 0u) {",
        `        output0[element] = ${shader.store(shader.round("partial[0]", dtype), dtype)};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": [gridX, gridY, 1], count };
}

// --- Gathering and joining --------------------------------------------------------------------

// The row an index names, and whether it names one, for an index held as i32 or u32 (narrower
// integers are held in those). An index that names no row picks zeros and adds nothing (see
// ops/definitions/gather.js).
function rowOf(shader, indexDType, rows) {
    return shader.computeOf(indexDType) === "i32"
        ? { "valid": (index) => `(${index} >= 0i && ${index} < ${rows}i)`, "row": (index) => `u32(max(${index}, 0i))`, "named": (index, row) => `${index} == i32(${row})` }
        : { "valid": (index) => `(${index} < ${rows}u)`, "row": (index) => index, "named": (index, row) => `${index} == ${row}` };
}

// One invocation per result element. Rows are copied as they are stored. A bad index gives
// zeros: the value of the dtype nearest to 0, as on the host (a codebook may lack 0).
export function gatherRowsShader(node, target) {
    const shader = new Shader(target);
    const [x, indices] = node.inputs;
    const { dtype } = node.output;
    const rows = x.shape[0];
    const width = sizeOf(x.shape.slice(1));
    const count = sizeOf(node.output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const index = rowOf(shader, indices.dtype, rows);
    const zero = shader.store(shader.round(ZERO[shader.computeOf(dtype)], dtype), dtype);
    const lines = [
        ...shader.buffers([x.dtype, indices.dtype], [dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    let index = input1[i / ${width}u];`,
        `    if (${index.valid("index")}) {`,
        `        output0[i] = input0[${index.row("index")} * ${width}u + i % ${width}u];`,
        "    } else {",
        `        output0[i] = ${zero};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

// One invocation per result element, which looks at every index in order and adds the values of
// those that name its row. Simple, and exact for integers, but its work grows with rows times
// indices: fine for small tables, slow for large vocabularies (sorting the indices first is the
// way to make it fast).
export function scatterAddShader(node, target) {
    const shader = new Shader(target);
    const [indices, values] = node.inputs;
    const { dtype } = node.output;
    const positions = sizeOf(indices.shape);
    const width = sizeOf(values.shape.slice(indices.shape.length));
    const count = sizeOf(node.output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const index = rowOf(shader, indices.dtype, node.attrs.rows);
    const lines = [
        ...shader.buffers([indices.dtype, values.dtype], [dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    let row = i / ${width}u;`,
        `    let column = i % ${width}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var p = 0u; p < ${positions}u; p++) {`,
        `        if (${index.named("input0[p]", "row")}) {`,
        `            let v = ${shader.load(`input1[p * ${width}u + column]`, values.dtype)};`,
        `            sum += ${shader.widen("v", values.dtype, type)};`,
        "        }",
        "    }",
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

// One invocation per result element; elements are copied as they are stored.
export function sliceShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const { axis, start, size } = node.attrs;
    const along = normalizeAxis(axis, x.shape.length);
    const inner = sizeOf(x.shape.slice(along + 1));
    const whole = x.shape[along] * inner;
    const part = size * inner;
    const count = sizeOf(node.output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    output0[i] = input0[(i / ${part}u) * ${whole}u + ${start * inner}u + i % ${part}u];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

// Copies one input of a concat into its place in the result. A concat runs one of these per
// input, so that it binds two buffers at a time however many inputs it has. `offset` is where
// the input starts along the axis.
export function concatPartShader(input, output, along, offset, target) {
    const shader = new Shader(target);
    const inner = sizeOf(output.shape.slice(along + 1));
    const part = input.shape[along] * inner;
    const total = output.shape[along] * inner;
    const count = sizeOf(input.shape);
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
        `    output0[(i / ${part}u) * ${total}u + ${offset * inner}u + i % ${part}u] = input0[i];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

// --- Random numbers ---------------------------------------------------------------------------

// Philox4x32-10, as philox() in core/random.js computes it. WGSL has no 64-bit integers, so the
// high half of a product is put together from products of 16-bit halves, which are exact.
const PHILOX = [
    "fn mulHigh(a: u32, b: u32) -> u32 {",
    "    let a0 = a & 0xffffu;",
    "    let a1 = a >> 16u;",
    "    let b0 = b & 0xffffu;",
    "    let b1 = b >> 16u;",
    "    let low = a0 * b0;",
    "    let cross0 = a0 * b1;",
    "    let cross1 = a1 * b0;",
    "    let carry = ((low >> 16u) + (cross0 & 0xffffu) + (cross1 & 0xffffu)) >> 16u;",
    "    return a1 * b1 + (cross0 >> 16u) + (cross1 >> 16u) + carry;",
    "}",
    "",
    "fn philox(counter: vec4u, key: vec2u) -> vec4u {",
    "    var c = counter;",
    "    var k = key;",
    "    for (var r = 0u; r < 10u; r++) {",
    "        if (r > 0u) {",
    "            k = k + vec2u(0x9e3779b9u, 0xbb67ae85u);",
    "        }",
    "        let high0 = mulHigh(0xd2511f53u, c.x);",
    "        let low0 = 0xd2511f53u * c.x;",
    "        let high1 = mulHigh(0xcd9e8d57u, c.z);",
    "        let low1 = 0xcd9e8d57u * c.z;",
    "        c = vec4u(high1 ^ c.y ^ k.x, low1, high0 ^ c.w ^ k.y, low0);",
    "    }",
    "    return c;",
    "}"
].join("\n");

// One invocation per element, which computes its block (see ops/definitions/random.js). The
// numbers are bit for bit the host's: the same integers, and a conversion that float32 holds
// exactly.
export function randomUniformShader(node, target) {
    const shader = new Shader(target);
    const count = sizeOf(node.output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const { seed, stream } = node.attrs;
    const lines = [
        ...shader.buffers([node.inputs[0].dtype], [node.output.dtype]),
        "",
        PHILOX,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    let words = philox(vec4u(i / 4u, 0u, input0[0], 0u), vec2u(${seed}u, ${hashString(stream)}u));`,
        // The top 24 bits, times 2^-24.
        "    output0[i] = f32(words[3u - i % 4u] >> 8u) * 5.9604644775390625e-8;",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}
