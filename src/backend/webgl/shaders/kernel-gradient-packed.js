// The gradient of a convolution with respect to its kernel with four values per texel, as the
// convolutions have them (packed.js), in three draws. The first packs the result's gradient into a
// texture of the kernel's own, four of its output channels in each texel. The second draws a pixel
// per chunk of the gradient's rows, kernel element (ki, kj, c) and four output channels: the vec4
// of their partial sums, into a second texture, from a fetch of the image and one of the gradient
// per four products (the direct and split kernels of kernel-gradient.js fetch two per product).
// Neighbouring pixels take neighbouring input channels, which read neighbouring words of the
// image and the same texel of the gradient (with the output channels first, each pixel read a
// word of its own cache line: twice as slow). The third adds up each kernel element's chunks.
// Chunks are as long as leaves the second draw about PIXELS pixels: enough to keep a GPU busy, few
// chunks for the third draw to add up, and little memory. float32, on texels of words or floats
// (bytes hold one value a texel); kernel selection takes it where the result has enough output
// channels (packedGradientPays()).

import { Glsl, inputsOf } from "../glsl/index.js";
import { convolutionGeometry } from "../../gpu/geometry.js";
import { lanes } from "./packed.js";

// Pixels the second draw aims at: at mnist-cnn's shapes, 524,288 took as long in all, with four
// times the memory.
const PIXELS = 131072;
// The output channels for packing to pay: two texels or more.
const CHANNELS = 8;

// True where packing pays: enough output channels, on a device whose texels can be packed.
export function packedGradientPays(node, device) {
    return device.target?.texels !== "bytes" && node.inputs[1].shape[3] >= CHANNELS;
}

// The three draws (passesKernel()), and the kernel's two textures; `pixels` what the second draw
// aims at (a test makes it small, for chunks of several rows).
export function conv2dKernelGradientPackedPasses(node, target, pixels = PIXELS) {
    const [x, gradient] = node.inputs;
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = node.attrs.size;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, node.attrs.size);
    const groups = Math.ceil(outChannels / 4);
    // Kernel elements per output channel (taps of the kernel times input channels), the
    // gradient's rows, and the chunks of rows.
    const taps = kernelHeight * kernelWidth;
    const elements = taps * inChannels;
    const rows = batch * outHeight;
    const chunkRows = Math.max(1, Math.min(rows, Math.floor(rows * elements * groups / pixels)));
    const chunks = Math.ceil(rows / chunkRows);
    const packed = rows * outWidth * groups;
    const partials = chunks * elements * groups;
    const inputs = inputsOf(node);

    const packing = new Glsl(target);
    const pack = {
        "source": packing.source({
            "inputs": [inputs[1]],
            "count": packed,
            "body": [
                `${packing.index} g = ${packing.mod("i", groups)};`,
                `${packing.index} p = ${packing.div("i", groups)};`,
                `vec4 result = ${lanes(packing, outChannels, "g", (column) => packing.code`input0_at(p * ${outChannels} + ${column})`)};`
            ],
            "results": [{ "value": "result", "packed": true }]
        }),
        "inputs": [1],
        "output": "scratch0"
    };

    const glsl = new Glsl(target);
    const index = glsl.index;
    const sums = {
        "source": glsl.source({
            "inputs": [inputs[0], { "count": packed, "packed": true }],
            "count": partials,
            "body": [
                `${index} c = ${glsl.mod("i", inChannels)};`,
                `${index} og = ${glsl.mod(glsl.div("i", inChannels), groups)};`,
                `${index} tap = ${glsl.mod(glsl.div("i", inChannels * groups), taps)};`,
                `${index} chunk = ${glsl.div("i", inChannels * groups * taps)};`,
                `${index} kj = ${glsl.mod("tap", kernelWidth)};`,
                `${index} ki = ${glsl.div("tap", kernelWidth)};`,
                "vec4 sum = vec4(0.0);",
                `${glsl.loop("r", chunkRows)} {`,
                glsl.code`    ${index} row = chunk * ${chunkRows} + r;`,
                `    ${index} oh = ${glsl.mod("row", outHeight)};`,
                glsl.code`    ${index} ih = oh * ${down} + ki * ${tapDown} - ${top};`,
                glsl.code`    if (row < ${rows} && ih >= ${0} && ih < ${height}) {`,
                glsl.code`        ${index} xRow = (${glsl.div("row", outHeight)} * ${height} + ih) * ${width};`,
                glsl.code`        ${index} gRow = row * ${outWidth};`,
                `        ${glsl.loop("ow", outWidth)} {`,
                glsl.code`            ${index} iw = ow * ${across} + kj * ${tapAcross} - ${left};`,
                glsl.code`            if (iw >= ${0} && iw < ${width}) {`,
                glsl.code`                sum += input0_at((xRow + iw) * ${inChannels} + c) * input1_at4((gRow + ow) * ${groups} + og);`,
                "            }",
                "        }",
                "    }",
                "}"
            ],
            "results": [{ "value": "sum", "packed": true }]
        }),
        "inputs": [0, "scratch0"],
        "output": "scratch1"
    };

    const adding = new Glsl(target);
    const at = adding.index;
    const total = {
        "source": adding.source({
            "inputs": [{ "count": partials, "packed": true }],
            "count": elements * outChannels,
            "body": [
                `${at} o = ${adding.mod("i", outChannels)};`,
                `${at} c = ${adding.mod(adding.div("i", outChannels), inChannels)};`,
                `${at} tap = ${adding.div("i", outChannels * inChannels)};`,
                `${at} og = ${adding.div("o", 4)};`,
                adding.code`${at} q = o - og * ${4};`,
                adding.code`${at} first = (tap * ${groups} + og) * ${inChannels} + c;`,
                "vec4 sum = vec4(0.0);",
                `${adding.loop("k", chunks)} {`,
                adding.code`    sum += input0_at4(k * ${taps * groups * inChannels} + first);`,
                "}",
                adding.code`float value = q == ${0} ? sum.x : q == ${1} ? sum.y : q == ${2} ? sum.z : sum.w;`
            ],
            "results": [{ "value": "value", "dtype": "float32" }]
        }),
        "inputs": ["scratch1"],
        "output": "result"
    };
    return { "passes": [pack, sums, total], "scratch": [{ "count": packed, "packed": true }, { "count": partials, "packed": true }] };
}
