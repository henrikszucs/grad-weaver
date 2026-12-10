// The gradient of a convolution with respect to its kernel in blocks of 4 x 4 elements a pixel, for
// images of 4 channels or more: as kernel-gradient-packed.js, which a pixel gives four elements
// (one input channel, four output channels), but with the image packed too, four of its channels
// a texel, so that a fetch of the image and one of the gradient give 16 products, not 4. Three
// draws: the first packs the result's gradient (four output channels a texel), then the image
// (four input channels a texel), into the kernel's own texture; the second draws a pixel per chunk
// of the gradient's rows, kernel tap (ki, kj), four input channels and four output channels, whose
// 16 partial sums go to four textures through draw buffers, a vec4 of output channels for each
// input channel (neighbouring pixels take neighbouring input channels: neighbouring texels of the
// image, the same of the gradient); the third adds up each element's chunks. float32, on texels
// of words or floats, where blocks pay (blockedGradientPays()) and a draw writes four textures.

import { Glsl, inputsOf } from "../glsl/index.js";
import { convolutionGeometry } from "../../gpu/geometry.js";
import { lanes } from "./packed.js";

// Pixels the second draw aims at. At mnist-cnn's second layer, 32,768 (chunks of 63 rows) and
// 131,072 (15) took about 6.2 ms, and 65,536 (31) twice as long, again and again; 32,768 takes
// the least memory.
const PIXELS = 32768;

// True where blocks pay: an image of four channels or more, a result of four output channels or
// more, on a device whose texels can be packed. (The kernel runs only where a draw writes four
// textures: its `supports`.)
export function blockedGradientPays(node, device) {
    return device.target?.texels !== "bytes" && node.inputs[0].shape[3] >= 4 && node.inputs[1].shape[3] >= 4;
}

// The three draws (passesKernel()), and the kernel's five textures; `pixels` what the second draw
// aims at (a test makes it small, for chunks of several rows).
export function conv2dKernelGradientBlockedPasses(node, target, pixels = PIXELS) {
    const [x, gradient] = node.inputs;
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = node.attrs.size;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, node.attrs.size);
    const inGroups = Math.ceil(inChannels / 4);
    const outGroups = Math.ceil(outChannels / 4);
    const taps = kernelHeight * kernelWidth;
    const rows = batch * outHeight;
    const blocks = taps * inGroups * outGroups;
    const chunkRows = Math.max(1, Math.min(rows, Math.floor(rows * blocks / pixels)));
    const chunks = Math.ceil(rows / chunkRows);
    const packedGradient = rows * outWidth * outGroups;
    const packed = packedGradient + batch * height * width * inGroups;
    const partials = chunks * blocks;
    const inputs = inputsOf(node);

    const packing = new Glsl(target);
    const at = packing.index;
    const pack = {
        "source": packing.source({
            "inputs": [inputs[0], inputs[1]],
            "count": packed,
            "body": [
                "vec4 result;",
                `if (i < ${packing.literal(packedGradient)}) {`,
                `    ${at} g = ${packing.mod("i", outGroups)};`,
                `    ${at} p = ${packing.div("i", outGroups)};`,
                `    result = ${lanes(packing, outChannels, "g", (column) => packing.code`input1_at(p * ${outChannels} + ${column})`)};`,
                "} else {",
                `    ${at} u = i - ${packing.literal(packedGradient)};`,
                `    ${at} g = ${packing.mod("u", inGroups)};`,
                `    ${at} p = ${packing.div("u", inGroups)};`,
                `    result = ${lanes(packing, inChannels, "g", (column) => packing.code`input0_at(p * ${inChannels} + ${column})`)};`,
                "}"
            ],
            "results": [{ "value": "result", "packed": true }]
        }),
        "inputs": [0, 1],
        "output": "scratch0"
    };

    const glsl = new Glsl(target);
    const index = glsl.index;
    const sums = {
        "source": glsl.source({
            "inputs": [{ "count": packed, "packed": true }],
            "count": partials,
            "body": [
                `${index} cg = ${glsl.mod("i", inGroups)};`,
                `${index} og = ${glsl.mod(glsl.div("i", inGroups), outGroups)};`,
                `${index} tap = ${glsl.mod(glsl.div("i", inGroups * outGroups), taps)};`,
                `${index} chunk = ${glsl.div("i", blocks)};`,
                `${index} kj = ${glsl.mod("tap", kernelWidth)};`,
                `${index} ki = ${glsl.div("tap", kernelWidth)};`,
                "vec4 sum0 = vec4(0.0);",
                "vec4 sum1 = vec4(0.0);",
                "vec4 sum2 = vec4(0.0);",
                "vec4 sum3 = vec4(0.0);",
                `${glsl.loop("r", chunkRows)} {`,
                glsl.code`    ${index} row = chunk * ${chunkRows} + r;`,
                `    ${index} oh = ${glsl.mod("row", outHeight)};`,
                glsl.code`    ${index} ih = oh * ${down} + ki * ${tapDown} - ${top};`,
                glsl.code`    if (row < ${rows} && ih >= ${0} && ih < ${height}) {`,
                glsl.code`        ${index} xRow = ${packedGradient} + (${glsl.div("row", outHeight)} * ${height} + ih) * ${width * inGroups} + cg;`,
                glsl.code`        ${index} gRow = row * ${outWidth * outGroups} + og;`,
                `        ${glsl.loop("ow", outWidth)} {`,
                glsl.code`            ${index} iw = ow * ${across} + kj * ${tapAcross} - ${left};`,
                glsl.code`            if (iw >= ${0} && iw < ${width}) {`,
                glsl.code`                vec4 x = input0_at4(xRow + iw * ${inGroups});`,
                glsl.code`                vec4 g = input0_at4(gRow + ow * ${outGroups});`,
                "                sum0 += x.x * g;",
                "                sum1 += x.y * g;",
                "                sum2 += x.z * g;",
                "                sum3 += x.w * g;",
                "            }",
                "        }",
                "    }",
                "}"
            ],
            "results": [0, 1, 2, 3].map((q) => ({ "value": `sum${q}`, "packed": true }))
        }),
        "inputs": ["scratch0"],
        "output": ["scratch1", "scratch2", "scratch3", "scratch4"]
    };

    // Element (tap, c, o) adds up its chunks of texture c % 4, lane o % 4.
    const adding = new Glsl(target);
    const ix = adding.index;
    const lane = (name, v) => adding.code`${name} == ${0} ? ${v}.x : ${name} == ${1} ? ${v}.y : ${name} == ${2} ? ${v}.z : ${v}.w`;
    const total = {
        "source": adding.source({
            "inputs": [0, 1, 2, 3].map(() => ({ "count": partials, "packed": true })),
            "count": taps * inChannels * outChannels,
            "body": [
                `${ix} o = ${adding.mod("i", outChannels)};`,
                `${ix} c = ${adding.mod(adding.div("i", outChannels), inChannels)};`,
                `${ix} tap = ${adding.div("i", outChannels * inChannels)};`,
                `${ix} og = ${adding.div("o", 4)};`,
                `${ix} cg = ${adding.div("c", 4)};`,
                adding.code`${ix} r = o - og * ${4};`,
                adding.code`${ix} q = c - cg * ${4};`,
                adding.code`${ix} first = (tap * ${outGroups} + og) * ${inGroups} + cg;`,
                "vec4 sum = vec4(0.0);",
                `${adding.loop("k", chunks)} {`,
                adding.code`    ${ix} t = k * ${blocks} + first;`,
                adding.code`    sum += q == ${0} ? input0_at4(t) : q == ${1} ? input1_at4(t) : q == ${2} ? input2_at4(t) : input3_at4(t);`,
                "}",
                `float value = ${lane("r", "sum")};`
            ],
            "results": [{ "value": "value", "dtype": "float32" }]
        }),
        "inputs": ["scratch1", "scratch2", "scratch3", "scratch4"],
        "output": "result"
    };
    const partial = { "count": partials, "packed": true };
    return { "passes": [pack, sums, total], "scratch": [{ "count": packed, "packed": true }, partial, partial, partial, partial] };
}
