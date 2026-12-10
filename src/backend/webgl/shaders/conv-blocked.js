// The convolutions on WebGL in blocks of 4 positions x 4 output channels a pixel: conv2d (and
// conv2dBias) and conv2dTranspose, in three draws. The first is the packed kernels' (packed.js):
// the image and the kernel packed into the kernel's own texture, four of the channels the sum runs
// over in each texel. The second draws a pixel per 4 positions along a row and 4 output channels:
// for each kernel tap and texel of channels, the 4 kernel texels of its output channels make a
// mat4 and the 4 image texels of its positions a vec4 each, and each vec4 * mat4 adds 4 sums of
// products, 64 products from 8 fetches (the packed kernels' second draw: 4 from 2). Neighbouring
// pixels take neighbouring blocks of positions (with the channels first, the draw took 10 to 25%
// longer). Its 16 sums go to four textures through draw buffers, a vec4 of output channels for
// each position. The third draws the result from them, with conv2dBias's bias and activation.
// float32, on texels of words or floats, where blocks pay (blockedConvPays()) and a draw writes
// four textures.

import { Glsl } from "../glsl/index.js";
import { convolutionGeometry } from "../../gpu/geometry.js";
import { conv2dPackedPasses, conv2dTransposePackedPasses, packedPays } from "./packed.js";
import { productSum } from "./products.js";

// The names of block position j's variables (outside glsl.code, which makes numbers literals).
const iw = (j) => `iw${j}`;
const shifted = (j) => `shifted${j}`;

// True where blocks pay: where packing does, with 4 output channels or more. (The kernels run
// only where a draw writes four textures: their `supports`.)
export function blockedConvPays(node, device) {
    return packedPays(node, device) && node.output.shape[3] >= 4;
}

// The 4 sums that a pixel adds of each block position j, over the `groups` texels from `xBase(j)`
// (in the image's part) and `kBase(q)` (in the kernel's, for output channel q of the block), where
// `valid(j)` holds.
function blockSums(glsl, groups, { valid, xBase, kBase }) {
    const index = glsl.index;
    return [
        ...[0, 1, 2, 3].map((j) => `bool valid${j} = ${valid(j)};`),
        ...[0, 1, 2, 3].map((j) => `${index} x${j} = ${xBase(j)};`),
        ...[0, 1, 2, 3].map((q) => `${index} k${q} = ${kBase(q)};`),
        `${glsl.loop("g", groups)} {`,
        "    mat4 kernel = mat4(input0_at4(k0 + g), input0_at4(k1 + g), input0_at4(k2 + g), input0_at4(k3 + g));",
        ...[0, 1, 2, 3].flatMap((j) => [`    if (valid${j}) {`, `        sum${j} += input0_at4(x${j} + g) * kernel;`, "    }"]),
        "}"
    ];
}

/**
 * The second and third draws of a node whose result is [batch, height, width, channels], drawn
 * in blocks of [4 positions along `width`, 4 of its `channels`] from the packed texture of
 * `texels`: `lines(glsl, indices)` gives the lines around blockSums() for a block whose indices
 * are b, row, block (along the row) and cg (of channels).
 */
function blockPasses(node, target, { texels, pack, lines }) {
    const [batch, height, width, channels] = node.output.shape;
    const blocks = Math.ceil(width / 4);
    const groups = Math.ceil(channels / 4);
    const pixels = batch * height * blocks * groups;
    const glsl = new Glsl(target);
    const index = glsl.index;
    const sums = {
        "source": glsl.source({
            "inputs": [{ "count": texels, "packed": true }],
            "count": pixels,
            "body": [
                `${index} block = ${glsl.mod("i", blocks)};`,
                `${index} cg = ${glsl.mod(glsl.div("i", blocks), groups)};`,
                `${index} row = ${glsl.mod(glsl.div("i", groups * blocks), height)};`,
                `${index} b = ${glsl.div("i", groups * blocks * height)};`,
                ...[0, 1, 2, 3].map((j) => `vec4 sum${j} = vec4(0.0);`),
                ...lines(glsl)
            ],
            "results": [0, 1, 2, 3].map((j) => ({ "value": `sum${j}`, "packed": true }))
        }),
        "inputs": ["scratch0"],
        "output": ["scratch1", "scratch2", "scratch3", "scratch4"]
    };
    // Element (b, row, x, c) is lane c % 4 of position x % 4's texture, at its block's pixel.
    const unpack = new Glsl(target);
    const at = unpack.index;
    const bias = node.inputs.length === 3;
    const sum = productSum(unpack, node, "c", "input4");
    const lane = (name, v) => unpack.code`${name} == ${0} ? ${v}.x : ${name} == ${1} ? ${v}.y : ${name} == ${2} ? ${v}.z : ${v}.w`;
    const result = {
        "source": unpack.source({
            "inputs": [...[0, 1, 2, 3].map(() => ({ "count": pixels, "packed": true })), ...(bias ? [{ "count": channels, "dtype": node.inputs[2].dtype }] : [])],
            "count": batch * height * width * channels,
            "body": [
                `${at} c = ${unpack.mod("i", channels)};`,
                `${at} x = ${unpack.mod(unpack.div("i", channels), width)};`,
                `${at} rest = ${unpack.div("i", channels * width)};`,
                `${at} block = ${unpack.div("x", 4)};`,
                `${at} cg = ${unpack.div("c", 4)};`,
                unpack.code`${at} j = x - block * ${4};`,
                unpack.code`${at} q = c - cg * ${4};`,
                unpack.code`${at} t = (rest * ${groups} + cg) * ${blocks} + block;`,
                unpack.code`vec4 v = j == ${0} ? input0_at4(t) : j == ${1} ? input1_at4(t) : j == ${2} ? input2_at4(t) : input3_at4(t);`,
                `float sum = ${lane("q", "v")};`,
                ...sum.end
            ],
            "results": [sum.result]
        }),
        "inputs": ["scratch1", "scratch2", "scratch3", "scratch4", ...(bias ? [2] : [])],
        "output": "result"
    };
    const partial = { "count": pixels, "packed": true };
    return { "passes": [{ ...pack, "output": "scratch0" }, sums, result], "scratch": [{ "count": texels, "packed": true }, partial, partial, partial, partial] };
}

// conv2d and conv2dBias: positions along the result's rows, its output channels.
export function conv2dBlockedPasses(node, target) {
    const [x, kernel] = node.inputs;
    const [batch, height, width, channels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const groups = Math.ceil(channels / 4);
    const image = batch * height * width * groups;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, kernel.shape);
    const { passes, scratch } = conv2dPackedPasses(node, target);
    return blockPasses(node, target, {
        "texels": scratch,
        "pack": passes[0],
        "lines": (glsl) => {
            const index = glsl.index;
            return [
                `${glsl.loop("ki", kernelHeight)} {`,
                glsl.code`    ${index} ih = row * ${down} + ki * ${tapDown} - ${top};`,
                glsl.code`    if (ih < ${0} || ih >= ${height}) {`,
                "        continue;",
                "    }",
                `    ${glsl.loop("kj", kernelWidth)} {`,
                ...[0, 1, 2, 3].map((j) => glsl.code`        ${index} ${iw(j)} = (block * ${4} + ${j}) * ${across} + kj * ${tapAcross} - ${left};`),
                ...blockSums(glsl, groups, {
                    "valid": (j) => glsl.code`${iw(j)} >= ${0} && ${iw(j)} < ${width}`,
                    "xBase": (j) => glsl.code`((b * ${height} + ih) * ${width} + ${iw(j)}) * ${groups}`,
                    // The last block of channels repeats the last one, where there are not 4.
                    "kBase": (q) => glsl.code`${image} + ((ki * ${kernelWidth} + kj) * ${outChannels} + min(cg * ${4} + ${q}, ${outChannels - 1})) * ${groups}`
                }).map((line) => `        ${line}`),
                "    }",
                "}"
            ];
        }
    });
}

// conv2dTranspose: positions along the image's rows, its channels.
export function conv2dTransposeBlockedPasses(node, target) {
    const [x, kernel] = node.inputs;
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = node.output.shape;
    const groups = Math.ceil(outChannels / 4);
    const image = batch * inHeight * inWidth * groups;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, kernel.shape);
    const { passes, scratch } = conv2dTransposePackedPasses(node, target);
    return blockPasses(node, target, {
        "texels": scratch,
        "pack": passes[0],
        "lines": (glsl) => {
            const index = glsl.index;
            return [
                `${glsl.loop("ki", kernelHeight)} {`,
                glsl.code`    ${index} shiftedH = row + ${top} - ki * ${tapDown};`,
                glsl.code`    if (shiftedH < ${0} || ${glsl.mod("shiftedH", down)} != ${0} || ${glsl.div("shiftedH", down)} >= ${inHeight}) {`,
                "        continue;",
                "    }",
                `    ${index} oh = ${glsl.div("shiftedH", down)};`,
                `    ${glsl.loop("kj", kernelWidth)} {`,
                ...[0, 1, 2, 3].map((j) => glsl.code`        ${index} ${shifted(j)} = block * ${4} + ${j} + ${left} - kj * ${tapAcross};`),
                ...blockSums(glsl, groups, {
                    "valid": (j) => glsl.code`${shifted(j)} >= ${0} && ${glsl.mod(shifted(j), across)} == ${0} && ${glsl.div(shifted(j), across)} < ${inWidth}`,
                    "xBase": (j) => glsl.code`((b * ${inHeight} + oh) * ${inWidth} + ${glsl.div(shifted(j), across)}) * ${groups}`,
                    "kBase": (q) => glsl.code`${image} + ((ki * ${kernelWidth} + kj) * ${channels} + min(cg * ${4} + ${q}, ${channels - 1})) * ${groups}`
                }).map((line) => `        ${line}`),
                "    }",
                "}"
            ];
        }
    });
}
