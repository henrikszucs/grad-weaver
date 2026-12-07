// The convolutions on WebGL (see ops/definitions/conv.js), direct, one result element per pixel,
// as the first WebGPU shaders were (webgpu/shaders/conv.js): conv2d and conv2dTranspose (the
// kernel gradient is in kernel-gradient.js), of any groups. Images are [batch, height, width,
// channels], kernels [height, width, in / groups, out]. Padding adds nothing. Indices that can be
// negative stay ints (floats in GLSL ES 1.00). Sums are those of the products (products.js), in
// the type the result's dtype is calculated in; conv2dBias, a Conv2D layer as one op, is conv2d
// with its bias and activation.

import { sizeOf } from "../../../core/graph/shape.js";
import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { Glsl, inputsOf } from "../glsl/index.js";
import { productSum } from "./products.js";

// The strides of a convolution, the padding before the first row and column of its image, and
// the dilations: the rows and columns from one tap to the next.
export function geometryOf(node, height, width, kernelSize) {
    const [down, across] = node.attrs.strides;
    const [top, left] = convolutionPadding(height, width, kernelSize, node.attrs);
    const [tapDown, tapAcross] = node.attrs.dilations;
    return { down, across, top, left, tapDown, tapAcross };
}

// Each result element: its kernel rows, kernel columns, then the input channels of its group.
export function conv2dShader(node, target) {
    const glsl = new Glsl(target);
    const [x, kernel] = node.inputs;
    const [, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels, outChannels] = kernel.shape;
    const [, outHeight, outWidth] = node.output.shape;
    const { down, across, top, left, tapDown, tapAcross } = geometryOf(node, height, width, kernel.shape);
    const groupOutputs = outChannels / node.attrs.groups;
    const index = glsl.index;
    const sum = productSum(glsl, node, "o");
    const body = [
        `${index} o = ${glsl.mod("i", outChannels)};`,
        `${index} ow = ${glsl.mod(glsl.div("i", outChannels), outWidth)};`,
        `${index} oh = ${glsl.mod(glsl.div("i", outChannels * outWidth), outHeight)};`,
        `${index} b = ${glsl.div("i", outChannels * outWidth * outHeight)};`,
        glsl.code`${index} first = ${glsl.div("o", groupOutputs)} * ${groupChannels};`,
        sum.start,
        `${glsl.loop("ki", kernelHeight)} {`,
        glsl.code`    ${index} ih = oh * ${down} + ki * ${tapDown} - ${top};`,
        glsl.code`    if (ih < ${0} || ih >= ${height}) {`,
        "        continue;",
        "    }",
        `    ${glsl.loop("kj", kernelWidth)} {`,
        glsl.code`        ${index} iw = ow * ${across} + kj * ${tapAcross} - ${left};`,
        glsl.code`        if (iw < ${0} || iw >= ${width}) {`,
        "            continue;",
        "        }",
        glsl.code`        ${index} xBase = ((b * ${height} + ih) * ${width} + iw) * ${inChannels} + first;`,
        glsl.code`        ${index} kernelBase = (ki * ${kernelWidth} + kj) * ${groupChannels * outChannels} + o;`,
        `        ${glsl.loop("c", groupChannels)} {`,
        `            ${sum.add("input0_at(xBase + c)", glsl.code`input1_at(kernelBase + c * ${outChannels})`)}`,
        "        }",
        "    }",
        "}"
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(node.output.shape), "body": [...body, ...sum.end], "results": [sum.result] });
}

// Each result element (the convolution's input side): kernel rows, kernel columns, then the
// convolution's output channels of its group.
export function conv2dTransposeShader(node, target) {
    const glsl = new Glsl(target);
    const [x, kernel] = node.inputs;
    const [, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, groupChannels] = kernel.shape;
    const [, height, width, channels] = node.output.shape;
    const { down, across, top, left, tapDown, tapAcross } = geometryOf(node, height, width, kernel.shape);
    const groupOutputs = outChannels / node.attrs.groups;
    const index = glsl.index;
    const sum = productSum(glsl, node, null);
    const body = [
        `${index} c = ${glsl.mod("i", channels)};`,
        `${index} w = ${glsl.mod(glsl.div("i", channels), width)};`,
        `${index} h = ${glsl.mod(glsl.div("i", channels * width), height)};`,
        `${index} b = ${glsl.div("i", channels * width * height)};`,
        glsl.code`${index} first = ${glsl.div("c", groupChannels)} * ${groupOutputs};`,
        `${index} own = ${glsl.mod("c", groupChannels)};`,
        sum.start,
        `${glsl.loop("ki", kernelHeight)} {`,
        glsl.code`    ${index} shiftedH = h + ${top} - ki * ${tapDown};`,
        glsl.code`    if (shiftedH < ${0} || ${glsl.mod("shiftedH", down)} != ${0} || ${glsl.div("shiftedH", down)} >= ${inHeight}) {`,
        "        continue;",
        "    }",
        `    ${index} oh = ${glsl.div("shiftedH", down)};`,
        `    ${glsl.loop("kj", kernelWidth)} {`,
        glsl.code`        ${index} shiftedW = w + ${left} - kj * ${tapAcross};`,
        glsl.code`        if (shiftedW < ${0} || ${glsl.mod("shiftedW", across)} != ${0} || ${glsl.div("shiftedW", across)} >= ${inWidth}) {`,
        "            continue;",
        "        }",
        `        ${index} ow = ${glsl.div("shiftedW", across)};`,
        glsl.code`        ${index} xBase = ((b * ${inHeight} + oh) * ${inWidth} + ow) * ${outChannels} + first;`,
        glsl.code`        ${index} kernelBase = ((ki * ${kernelWidth} + kj) * ${groupChannels} + own) * ${outChannels} + first;`,
        `        ${glsl.loop("o", groupOutputs)} {`,
        `            ${sum.add("input0_at(xBase + o)", "input1_at(kernelBase + o)")}`,
        "        }",
        "    }",
        "}"
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(node.output.shape), "body": [...body, ...sum.end], "results": [sum.result] });
}
