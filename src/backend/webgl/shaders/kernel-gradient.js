// The gradient of a convolution with respect to its kernel on WebGL (conv2dKernelGradient, see
// ops/definitions/conv.js): each kernel element is a sum over the batch and every result
// position. Directly, a pixel per kernel element; split, in two draws, for few kernel elements
// over many positions (the first layer's, above all), which a pixel each would leave most of a GPU
// idle: a pixel per chunk of positions of an element draws its partial sum into the kernel's own
// texture, then a pixel per element adds up its chunks. Neighbouring pixels take neighbouring
// elements of one chunk, which read neighbouring memory. Kernel selection takes the split kernel
// where splitPays() (float32 only, whose sums may take any order on a GPU). Both take any
// groups: kernel element (i, j, c, o) reads the image's channel c of o's group.

import { sizeOf } from "../../../core/graph/shape.js";
import { Glsl, inputsOf } from "../glsl/index.js";
import { convolutionGeometry } from "../../gpu/geometry.js";
import { pass, scratchInput } from "./groups.js";
// Positions a pixel of the split kernel adds up, and the kernel elements below which it pays.
import { CHUNK, FEW } from "./packing.js";
import { productSum } from "./products.js";

// The parts of the sum of a node: `element(e)`, the lines that find kernel element e's indices,
// and `position(p, add)`, those that add the product at position p (add(x, gradient) gives the
// line of two reads).
function parts(glsl, node) {
    const [x, gradient] = node.inputs;
    const [, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [, kernelWidth, groupChannels] = node.output.shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, node.attrs.size);
    const groupOutputs = outChannels / node.attrs.groups;
    const index = glsl.index;
    return {
        "element": (e) => [
            `${index} o = ${glsl.mod(e, outChannels)};`,
            glsl.code`${index} c = ${glsl.div("o", groupOutputs)} * ${groupChannels} + ${glsl.mod(glsl.div(e, outChannels), groupChannels)};`,
            `${index} kj = ${glsl.mod(glsl.div(e, outChannels * groupChannels), kernelWidth)};`,
            `${index} ki = ${glsl.div(e, outChannels * groupChannels * kernelWidth)};`
        ],
        "position": (p, add) => [
            `${index} ow = ${glsl.mod(p, outWidth)};`,
            `${index} oh = ${glsl.mod(glsl.div(p, outWidth), outHeight)};`,
            `${index} b = ${glsl.div(p, outWidth * outHeight)};`,
            glsl.code`${index} ih = oh * ${down} + ki * ${tapDown} - ${top};`,
            glsl.code`${index} iw = ow * ${across} + kj * ${tapAcross} - ${left};`,
            glsl.code`if (ih >= ${0} && ih < ${height} && iw >= ${0} && iw < ${width}) {`,
            `    ${add(glsl.code`input0_at(((b * ${height} + ih) * ${width} + iw) * ${inChannels} + c)`, glsl.code`input1_at(${p} * ${outChannels} + o)`)}`,
            "}"
        ],
        "positions": x.shape[0] * outHeight * outWidth
    };
}

// A pixel per kernel element, which adds up every position.
export function conv2dKernelGradientShader(node, target) {
    const glsl = new Glsl(target);
    const sum = productSum(glsl, node, null);
    const { element, position, positions } = parts(glsl, node);
    const body = [
        ...element("i"),
        sum.start,
        `${glsl.loop("p", positions)} {`,
        ...position("p", sum.add).map((line) => `    ${line}`),
        "}",
        ...sum.end
    ];
    return glsl.source({ "inputs": inputsOf(node), "count": sizeOf(node.output.shape), body, "results": [sum.result] });
}

// True where the split kernel pays: few kernel elements, and positions for several chunks.
export function splitPays(node) {
    const [, outHeight, outWidth] = node.inputs[1].shape;
    return sizeOf(node.output.shape) < FEW && node.inputs[0].shape[0] * outHeight * outWidth >= 4 * CHUNK;
}

// The split kernel's two draws (passesKernel()): partial sums of chunks, then their sums.
export function conv2dKernelGradientSplitPasses(node, target) {
    const elements = sizeOf(node.output.shape);
    const partial = new Glsl(target);
    const { element, position, positions } = parts(partial, node);
    const chunks = Math.ceil(positions / CHUNK);
    const index = partial.index;
    const inputs = inputsOf(node);
    const first = pass(partial, {
        "inputs": [[0, inputs[0]], [1, inputs[1]]],
        "count": elements * chunks,
        "body": [
            `${index} e = ${partial.mod("i", elements)};`,
            ...element("e"),
            partial.code`${index} start = ${partial.div("i", elements)} * ${CHUNK};`,
            "float sum = 0.0;",
            `${partial.loop("j", CHUNK)} {`,
            `    ${index} p = start + j;`,
            `    if (p < ${partial.literal(positions)}) {`,
            ...position("p", (x, gradient) => `sum += ${x} * ${gradient};`).map((line) => `        ${line}`),
            "    }",
            "}"
        ],
        "value": "sum",
        "output": "scratch0"
    });
    const total = new Glsl(target);
    const second = pass(total, {
        "inputs": [scratchInput(elements * chunks)],
        "count": elements,
        "body": [
            "float sum = 0.0;",
            `${total.loop("k", chunks)} {`,
            total.code`    sum += input0_at(k * ${elements} + i);`,
            "}"
        ],
        "value": "sum",
        "output": "result"
    });
    return { "passes": [first, second], "scratch": [{ "count": elements * chunks }] };
}
