// The convolution shaders: conv2d (also with conv2dBias's bias and activation), conv2dTranspose
// and conv2dKernelGradient (see ops/definitions/conv.js). Images are [batch, height, width,
// channels], kernels [height, width, in, out]. Inputs are read into the type the result is
// calculated in, multiplied and added there, and rounded once at the end, as in matmul. Padding
// adds nothing.

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { gridFor, Shader, WORKGROUP, ZERO } from "../wgsl/index.js";
import { stored } from "./stored.js";

// The strides of a convolution, and the padding before the first row and column of its image
// [height, width].
export function convolutionGeometry(node, height, width, kernelSize) {
    const [down, across] = node.attrs.strides;
    const [top, left] = convolutionPadding(height, width, kernelSize, node.attrs);
    return { down, across, top, left };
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
        ...shader.buffers(node.inputs.map((input) => input.dtype), [dtype]),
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
        `    output0[index] = ${stored(shader, node, "sum", "o")};`,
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
