// The convolutions on WebGL with four values per texel (open question 1 of the WebGL plan): conv2d
// (and conv2dBias) and conv2dTranspose, in two draws. The first packs the image and the kernel
// into the kernel's own texture (scratchLayout { packed: true }), four of the channels the sum
// runs over in each texel: the image's texels first, then the kernel's, each in the order the
// second draw reads them. The second draws a pixel per result element, as the direct kernels
// (conv.js) do, and sums the dot() of texel pairs: a fetch per four values, not one per value.
// float32, on texels of words or floats (bytes hold one value a texel); kernel selection takes
// them where the sum runs over enough channels (packedPays()).

import { sizeOf } from "../../../core/graph/shape.js";
import { Glsl, inputsOf } from "../glsl/index.js";
import { convolutionGeometry } from "../../gpu/geometry.js";
import { packPass } from "./packing.js";
import { productSum } from "./products.js";

// The channels a sum must run over for packing to pay: two texels or more.
const CHANNELS = 8;

// True where packing pays: a sum over enough channels (those of the first input, the image of
// conv2d, the result's gradient of conv2dTranspose), on a device whose texels can be packed.
export function packedPays(node, device) {
    return device.target?.texels !== "bytes" && node.inputs[0].shape[3] >= CHANNELS;
}

// The second draw: `body` (the result element's indices and loops, around `sum(xBase, kBase)`,
// which adds the dot()s of a row of the image's texels and one of the kernel's), then the sum,
// with conv2dBias's bias (input 2 of the node) and activation.
function sumPass(glsl, node, { texels, lines }) {
    const bias = node.inputs.length === 3;
    const sum = productSum(glsl, node, "o", "input1");
    const body = [sum.start, ...lines, ...sum.end];
    const inputs = [{ "count": texels, "packed": true }, ...(bias ? [inputsOf(node)[2]] : [])];
    return {
        "source": glsl.source({ inputs, "count": sizeOf(node.output.shape), body, "results": [sum.result] }),
        "inputs": ["scratch0", ...(bias ? [2] : [])],
        "output": "result"
    };
}

// The dot() of a texel row of `groups` of the image at `xBase` and one of the kernel at `kBase`.
const dots = (glsl, groups, xBase, kBase, indent) => [
    `${indent}${glsl.loop("g", groups)} {`,
    `${indent}    sum += dot(input0_at4(${xBase} + g), input0_at4(${kBase} + g));`,
    `${indent}}`
];

// The first draw of conv2d and conv2dBias (packPass()), which the blocked kernels share: the
// image's rows of channels, then the kernel's by output channel, { pass, texels }.
export function conv2dPack(node, target) {
    const [x, kernel] = node.inputs;
    const [batch, height, width, channels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    // Row (ki * kernelWidth + kj) * outChannels + o of the kernel's, column c.
    const kernelAt = (glsl, row, column) => glsl.code`(${glsl.div(row, outChannels)} * ${channels} + ${column}) * ${outChannels} + ${glsl.mod(row, outChannels)}`;
    return packPass(node, target, [[0, batch * height * width, channels], [1, kernelHeight * kernelWidth * outChannels, channels, kernelAt]]);
}

// The first draw of conv2dTranspose (packPass()), which the blocked kernel shares: the image's
// rows of channels (the convolution's output channels), then the kernel's rows, already in that
// order, { pass, texels }.
export function conv2dTransposePack(node, target) {
    const [x, kernel] = node.inputs;
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    return packPass(node, target, [[0, batch * inHeight * inWidth, outChannels], [1, kernelHeight * kernelWidth * channels, outChannels]]);
}

// conv2d and conv2dBias: sums over the image's channels, the kernel's packed by output channel.
export function conv2dPackedPasses(node, target) {
    const [x, kernel] = node.inputs;
    const [batch, height, width, channels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = node.output.shape;
    const groups = Math.ceil(channels / 4);
    const image = batch * height * width * groups;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, kernel.shape);
    const pack = conv2dPack(node, target);
    const glsl = new Glsl(target);
    const index = glsl.index;
    const lines = [
        `${index} o = ${glsl.mod("i", outChannels)};`,
        `${index} ow = ${glsl.mod(glsl.div("i", outChannels), outWidth)};`,
        `${index} oh = ${glsl.mod(glsl.div("i", outChannels * outWidth), outHeight)};`,
        `${index} b = ${glsl.div("i", outChannels * outWidth * outHeight)};`,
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
        glsl.code`        ${index} xBase = ((b * ${height} + ih) * ${width} + iw) * ${groups};`,
        glsl.code`        ${index} kBase = ${image} + ((ki * ${kernelWidth} + kj) * ${outChannels} + o) * ${groups};`,
        ...dots(glsl, groups, "xBase", "kBase", "        "),
        "    }",
        "}"
    ];
    const { texels } = pack;
    return { "passes": [pack.pass, sumPass(glsl, node, { texels, lines })], "scratch": [{ "count": texels, "packed": true }] };
}

// conv2dTranspose: sums over the result's channels (the convolution's output channels), the
// kernel's rows already in that order.
export function conv2dTransposePackedPasses(node, target) {
    const [x, kernel] = node.inputs;
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = node.output.shape;
    const groups = Math.ceil(outChannels / 4);
    const image = batch * inHeight * inWidth * groups;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, kernel.shape);
    const pack = conv2dTransposePack(node, target);
    const glsl = new Glsl(target);
    const index = glsl.index;
    const lines = [
        `${index} c = ${glsl.mod("i", channels)};`,
        `${index} w = ${glsl.mod(glsl.div("i", channels), width)};`,
        `${index} h = ${glsl.mod(glsl.div("i", channels * width), height)};`,
        `${index} b = ${glsl.div("i", channels * width * height)};`,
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
        glsl.code`        ${index} xBase = ((b * ${inHeight} + oh) * ${inWidth} + ow) * ${groups};`,
        glsl.code`        ${index} kBase = ${image} + ((ki * ${kernelWidth} + kj) * ${channels} + c) * ${groups};`,
        ...dots(glsl, groups, "xBase", "kBase", "        "),
        "    }",
        "}"
    ];
    const { texels } = pack;
    return { "passes": [pack.pass, sumPass(glsl, node, { texels, lines })], "scratch": [{ "count": texels, "packed": true }] };
}
