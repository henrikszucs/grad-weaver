// conv2d and conv2dTranspose of bfloat16 or float16 images on the GPU's matrix units: the template
// of matrix-template.js with an image unfolded into rows of patches as it loads (implicit GEMM, as
// ../../webgpu/shaders/conv-tiled.js reads them). Images are [batch, height, width, channels],
// kernels [height, width, in, out], so a chunk of 8 channels of one tap lies in 8 neighbouring
// values: both counts of channels must be multiples of 8 (not ResNet's first layer's 3), and of one
// group.
// - conv2d: [positions (b, oh, ow), (i, j, c) of a patch] x the kernel as [(i, j, c), out]
// - conv2dTranspose, conv2d's gradient with respect to its image: [positions (b, h, w) of the
//   result, (i, j, o)] x the kernel [i, j, c, o] read as [(i, j, o), c], each tap's out channels
//   side by side
// The kernel's gradient, whose sums run over the batch and every position, stays the tiled split
// product's (conv-tiled.js) until the template splits its sums.

import { convolutionGeometry } from "../../gpu/geometry.js";
import { layoutOf } from "../dtypes.js";
import { operandOf } from "./matrix-product.js";
import { BM, BN, matricesPass, MAX_WORKGROUPS, SUBGROUP, tileOf } from "./matrix-template.js";

// The sizes of the product of a node: [M, K] x [K, N], and its image's and kernel's.
function sizesOf(node) {
    const [x, kernel] = node.inputs;
    const [kernelHeight, kernelWidth, inChannels, outChannels] = kernel.shape;
    const [batch, height, width] = node.output.shape;
    const positions = batch * height * width;
    const transposed = node.op === "conv2dTranspose";
    return {
        x, kernelWidth, inChannels, outChannels, transposed,
        "M": positions,
        "N": transposed ? inChannels : outChannels,
        "K": kernelHeight * kernelWidth * (transposed ? outChannels : inChannels)
    };
}

/** Whether the kernel takes a conv2d or conv2dTranspose node on `device` (see the file's comment). */
export function convMatricesTake(node, device) {
    const { M, N, K, inChannels, outChannels } = sizesOf(node);
    return node.attrs.groups === 1 && node.inputs.every((input) => input.dtype === node.output.dtype)
        && device.target.subgroupSize === SUBGROUP && layoutOf(node.output.dtype, device.target)?.bytes === 2
        && inChannels % 8 === 0 && outChannels % 8 === 0 && M > 0 && N > 0 && K > 0
        && Math.ceil(M / BM) <= MAX_WORKGROUPS && Math.ceil(N / BN) <= MAX_WORKGROUPS;
}

// A, the image unfolded (a patch's values, a tap's 8 channels a load): a function that loads a
// chunk of row m, (b, oh, ow), at kk along the sum, zeros past the matrix and in the padding.
function imageOperand(node, sizes) {
    const { x, kernelWidth, transposed, M, K } = sizes;
    const [, height, width] = node.output.shape;
    const [, inHeight, inWidth, channels] = x.shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, transposed ? height : inHeight, transposed ? width : inWidth, node.inputs[1].shape);
    const at = (row, column) => `(((b * ${inHeight}u + ${row}) * ${inWidth}u + ${column}) * ${channels}u + c) / 8u`;
    // conv2d: the image at (oh * down + i * tapDown - top, ...); conv2dTranspose: the gradient at
    // (oh, ow) where oh * down + i * tapDown - top is the result's h.
    const reach = transposed
        ? [
            `let shiftedH = i32(h) + ${top} - i32(i * ${tapDown}u);`,
            `let shiftedW = i32(w) + ${left} - i32(j * ${tapAcross}u);`,
            `if (shiftedH < 0 || shiftedW < 0 || shiftedH % ${down} != 0 || shiftedW % ${across} != 0) { return vec4<u32>(0u); }`,
            `let oh = u32(shiftedH / ${down});`,
            `let ow = u32(shiftedW / ${across});`,
            `if (oh >= ${inHeight}u || ow >= ${inWidth}u) { return vec4<u32>(0u); }`,
            `return input0[${at("oh", "ow")}];`
        ]
        : [
            `let ih = i32(h * ${down}u + i * ${tapDown}u) - ${top};`,
            `let iw = i32(w * ${across}u + j * ${tapAcross}u) - ${left};`,
            `if (ih < 0 || ih >= ${inHeight} || iw < 0 || iw >= ${inWidth}) { return vec4<u32>(0u); }`,
            `return input0[${at("u32(ih)", "u32(iw)")}];`
        ];
    return {
        ...tileOf("a", false),
        "binding": "vec4<u32>",
        "helpers": [
            "fn patch(b: u32, h: u32, w: u32, m: u32, kk: u32) -> vec4<u32> {",
            `    if (m >= ${M}u || kk >= ${K}u) { return vec4<u32>(0u); }`,
            `    let c = kk % ${channels}u;`,
            `    let j = (kk / ${channels}u) % ${kernelWidth}u;`,
            `    let i = kk / ${channels * kernelWidth}u;`,
            ...reach.map((line) => `    ${line}`),
            "}"
        ],
        "places": (l) => [
            `    let aM${l} = row0 + aLine${l};`,
            `    let aW${l} = aM${l} % ${width}u;`,
            `    let aH${l} = (aM${l} / ${width}u) % ${height}u;`,
            `    let aB${l} = aM${l} / ${width * height}u;`
        ],
        "fetch": (l, k) => ({ "inside": "true", "value": `patch(aB${l}, aH${l}, aW${l}, aM${l}, ${k} + aVector${l} * 8u)` })
    };
}

// B of conv2dTranspose: the kernel [i, j, c, o] as [(i, j, o), c], its lines the in channels c,
// each tap's out channels o side by side.
function kernelTransposedOperand(sizes) {
    const { inChannels, outChannels, N, K } = sizes;
    const chunk = (l, k) => `(${k} + bVector${l} * 8u)`;
    return {
        ...tileOf("b", false),
        "binding": "vec4<u32>",
        "helpers": [],
        "places": (l) => [`    let bC${l} = col0 + bLine${l};`],
        "fetch": (l, k) => ({
            "inside": `bC${l} < ${N}u && ${chunk(l, k)} < ${K}u`,
            "value": `input1[((${chunk(l, k)} / ${outChannels}u) * ${inChannels}u + bC${l}) * ${outChannels / 8}u + (${chunk(l, k)} % ${outChannels}u) / 8u]`
        })
    };
}

/** The shader of a conv2d or conv2dTranspose node of 16-bit floats (see the file's comment). */
export function convMatricesShader(node, target) {
    const sizes = sizesOf(node);
    const { M, N, K, transposed } = sizes;
    const kernel = transposed ? kernelTransposedOperand(sizes) : operandOf("b", { M, K, N, "aT": false, "bT": false, "batched": false });
    // The image is mostly the larger: workgroups go along the kernel first, sharing a tile of the
    // image, so that it is read once, the kernel's tiles kept by L2 (as matmul's, matrix-product.js).
    return matricesPass(target, { "dtype": node.output.dtype, M, N, K, "count": 1, "operands": [imageOperand(node, sizes), kernel], "byRows": M < N, "pipelined": target.capability !== undefined });
}
