// The convolutions on WebGL (see ops/definitions/conv.js), direct, one result element per pixel,
// as the first WebGPU shaders were (webgpu/shaders/conv.js): conv2d, conv2dTranspose and
// conv2dKernelGradient. Images are [batch, height, width, channels], kernels [height, width, in,
// out]. Padding adds nothing. Indices that can be negative stay ints (floats in GLSL ES 1.00).
// Sums are those of the products (products.js), in the type the result's dtype is calculated in;
// conv2dBias, a Conv2D layer as one op, is conv2d with its bias and activation.

import { sizeOf } from "../../../core/graph/shape.js";
import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { Glsl, inputsOf } from "../glsl/index.js";
import { productSum } from "./products.js";

// The strides of a convolution, and the padding before the first row and column of its image.
function geometryOf(node, height, width, kernelSize) {
    const [down, across] = node.attrs.strides;
    const [top, left] = convolutionPadding(height, width, kernelSize, node.attrs);
    return { down, across, top, left };
}

// Each result element: its kernel rows, kernel columns, then input channels.
export function conv2dShader(node, target) {
    const glsl = new Glsl(target);
    const [x, kernel] = node.inputs;
    const [, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = node.output.shape;
    const { down, across, top, left } = geometryOf(node, height, width, kernel.shape);
    const index = glsl.index;
    const sum = productSum(glsl, node, "o");
    const body = [
        `${index} o = ${glsl.mod("i", outChannels)};`,
        `${index} ow = ${glsl.mod(glsl.div("i", outChannels), outWidth)};`,
        `${index} oh = ${glsl.mod(glsl.div("i", outChannels * outWidth), outHeight)};`,
        `${index} b = ${glsl.div("i", outChannels * outWidth * outHeight)};`,
        sum.start,
        `${glsl.loop("ki", kernelHeight)} {`,
        glsl.code`    ${index} ih = oh * ${down} + ki - ${top};`,
        glsl.code`    if (ih < ${0} || ih >= ${height}) {`,
        "        continue;",
        "    }",
        `    ${glsl.loop("kj", kernelWidth)} {`,
        glsl.code`        ${index} iw = ow * ${across} + kj - ${left};`,
        glsl.code`        if (iw < ${0} || iw >= ${width}) {`,
        "            continue;",
        "        }",
        glsl.code`        ${index} xBase = ((b * ${height} + ih) * ${width} + iw) * ${inChannels};`,
        glsl.code`        ${index} kernelBase = (ki * ${kernelWidth} + kj) * ${inChannels * outChannels} + o;`,
        `        ${glsl.loop("c", inChannels)} {`,
        `            ${sum.add("input0_at(xBase + c)", glsl.code`input1_at(kernelBase + c * ${outChannels})`)}`,
        "        }",
        "    }",
        "}"
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(node.output.shape), "body": [...body, ...sum.end], "results": [sum.result] });
}

// Each result element (the convolution's input side): kernel rows, kernel columns, then the
// convolution's output channels.
export function conv2dTransposeShader(node, target) {
    const glsl = new Glsl(target);
    const [x, kernel] = node.inputs;
    const [, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = node.output.shape;
    const { down, across, top, left } = geometryOf(node, height, width, kernel.shape);
    const index = glsl.index;
    const sum = productSum(glsl, node, null);
    const body = [
        `${index} c = ${glsl.mod("i", channels)};`,
        `${index} w = ${glsl.mod(glsl.div("i", channels), width)};`,
        `${index} h = ${glsl.mod(glsl.div("i", channels * width), height)};`,
        `${index} b = ${glsl.div("i", channels * width * height)};`,
        sum.start,
        `${glsl.loop("ki", kernelHeight)} {`,
        glsl.code`    ${index} shiftedH = h + ${top} - ki;`,
        glsl.code`    if (shiftedH < ${0} || ${glsl.mod("shiftedH", down)} != ${0} || ${glsl.div("shiftedH", down)} >= ${inHeight}) {`,
        "        continue;",
        "    }",
        `    ${index} oh = ${glsl.div("shiftedH", down)};`,
        `    ${glsl.loop("kj", kernelWidth)} {`,
        glsl.code`        ${index} shiftedW = w + ${left} - kj;`,
        glsl.code`        if (shiftedW < ${0} || ${glsl.mod("shiftedW", across)} != ${0} || ${glsl.div("shiftedW", across)} >= ${inWidth}) {`,
        "            continue;",
        "        }",
        `        ${index} ow = ${glsl.div("shiftedW", across)};`,
        glsl.code`        ${index} xBase = ((b * ${inHeight} + oh) * ${inWidth} + ow) * ${outChannels};`,
        glsl.code`        ${index} kernelBase = ((ki * ${kernelWidth} + kj) * ${channels} + c) * ${outChannels};`,
        `        ${glsl.loop("o", outChannels)} {`,
        `            ${sum.add("input0_at(xBase + o)", "input1_at(kernelBase + o)")}`,
        "        }",
        "    }",
        "}"
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(node.output.shape), "body": [...body, ...sum.end], "results": [sum.result] });
}

// Each kernel element: a sum over the batch and every result position.
export function conv2dKernelGradientShader(node, target) {
    const glsl = new Glsl(target);
    const [x, gradient] = node.inputs;
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [, kernelWidth] = node.attrs.size;
    const { down, across, top, left } = geometryOf(node, height, width, node.attrs.size);
    const index = glsl.index;
    const sum = productSum(glsl, node, null);
    const body = [
        `${index} o = ${glsl.mod("i", outChannels)};`,
        `${index} c = ${glsl.mod(glsl.div("i", outChannels), inChannels)};`,
        `${index} kj = ${glsl.mod(glsl.div("i", outChannels * inChannels), kernelWidth)};`,
        `${index} ki = ${glsl.div("i", outChannels * inChannels * kernelWidth)};`,
        sum.start,
        `${glsl.loop("p", batch * outHeight * outWidth)} {`,
        `    ${index} ow = ${glsl.mod("p", outWidth)};`,
        `    ${index} oh = ${glsl.mod(glsl.div("p", outWidth), outHeight)};`,
        `    ${index} b = ${glsl.div("p", outWidth * outHeight)};`,
        glsl.code`    ${index} ih = oh * ${down} + ki - ${top};`,
        glsl.code`    ${index} iw = ow * ${across} + kj - ${left};`,
        glsl.code`    if (ih >= ${0} && ih < ${height} && iw >= ${0} && iw < ${width}) {`,
        `        ${sum.add(glsl.code`input0_at(((b * ${height} + ih) * ${width} + iw) * ${inChannels} + c)`, glsl.code`input1_at(p * ${outChannels} + o)`)}`,
        "    }",
        "}"
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(node.output.shape), "body": [...body, ...sum.end], "results": [sum.result] });
}
