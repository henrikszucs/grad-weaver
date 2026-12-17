// conv2d, conv2dTranspose and conv2dKernelGradient of bfloat16 or float16 images on the GPU's
// matrix units: the template of matrix-template.js with an image unfolded into rows of patches as
// it loads (implicit GEMM, as ../../webgpu/shaders/conv-tiled.js reads them). Images are [batch, height, width, channels],
// kernels [height, width, in, out], so a chunk of 8 channels of one tap lies in 8 neighbouring
// values: both counts of channels must be multiples of 8, but the image's of conv2d and its kernel's
// gradient, read a value at a time where they are not (conv-words.js: ResNet's first layer's 3);
// and of one group.
// - conv2d: [positions (b, oh, ow), (i, j, c) of a patch] x the kernel as [(i, j, c), out]
// - conv2dTranspose, conv2d's gradient with respect to its image: [positions (b, h, w) of the
//   result, (i, j, o)] x the kernel [i, j, c, o] read as [(i, j, o), c], each tap's out channels
//   side by side; of a stride above 1, by phases (conv-phases-matrices.js)
// - conv2dKernelGradient: [(i, j, c), positions (b, oh, ow)], the image read a position a line,
//   x the gradient as [positions, out]: few results with a sum over the batch and every position,
//   which the template splits into chunks (matrix-passes.js)

import { convolutionGeometry } from "../../gpu/geometry.js";
import { convPhasesMatricesPass, convPhasesMatricesTake } from "./conv-phases-matrices.js";
import { imageWordsOperand, positionsWordsOperand } from "./conv-words.js";
import { layoutOf } from "../dtypes.js";
import { operandOf } from "./matrix-product.js";
import { matricesPasses } from "./matrix-passes.js";
import { BM, BN, MAX_WORKGROUPS, SUBGROUP, tileOf } from "./matrix-template.js";

// The sizes of the product of a node: [M, K] x [K, N], and its image's and kernel's.
function sizesOf(node) {
    const [x, second] = node.inputs;
    if (node.op === "conv2dKernelGradient") {
        const [batch, outHeight, outWidth, outChannels] = second.shape;
        const [kernelHeight, kernelWidth] = node.attrs.size;
        const inChannels = x.shape[3];
        return { x, kernelWidth, inChannels, outChannels, "M": kernelHeight * kernelWidth * inChannels, "N": outChannels, "K": batch * outHeight * outWidth };
    }
    const [kernelHeight, kernelWidth, inChannels, outChannels] = second.shape;
    const [batch, height, width] = node.output.shape;
    const transposed = node.op === "conv2dTranspose";
    return {
        x, kernelWidth, inChannels, outChannels, transposed,
        "M": batch * height * width,
        "N": transposed ? inChannels : outChannels,
        "K": kernelHeight * kernelWidth * (transposed ? outChannels : inChannels)
    };
}

/** Whether the kernel takes a node of a convolution on `device` (see the file's comment). */
export function convMatricesTake(node, device) {
    const { M, N, K, inChannels, outChannels } = sizesOf(node);
    return node.attrs.groups === 1 && node.inputs.every((input) => input.dtype === node.output.dtype)
        && device.target.subgroupSize === SUBGROUP && layoutOf(node.output.dtype, device.target)?.bytes === 2
        && (inChannels % 8 === 0 || (node.op !== "conv2dTranspose" && device.target.int16)) && outChannels % 8 === 0 && M > 0 && N > 0 && K > 0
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
        ...tileOf("a", false, sizes.N),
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
        ...tileOf("b", false, N),
        "binding": "vec4<u32>",
        "helpers": [],
        "places": (l) => [`    let bC${l} = col0 + bLine${l};`],
        "fetch": (l, k) => ({
            "inside": `bC${l} < ${N}u && ${chunk(l, k)} < ${K}u`,
            "value": `input1[((${chunk(l, k)} / ${outChannels}u) * ${inChannels}u + bC${l}) * ${outChannels / 8}u + (${chunk(l, k)} % ${outChannels}u) / 8u]`
        })
    };
}

// A of the kernel's gradient: the image read a position a line (along the sum), a tap's 8 channels
// a load (along M): a function that loads the chunk of (i, j, c) at position p, zeros past the
// matrix and in the padding.
function positionsOperand(node, { x, kernelWidth, inChannels, M, N, K }) {
    const [, height, width] = x.shape;
    const [, outHeight, outWidth] = node.inputs[1].shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, node.attrs.size);
    return {
        ...tileOf("a", true, N),
        "binding": "vec4<u32>",
        "helpers": [
            "fn tap(i: u32, j: u32, c: u32, m: u32, p: u32) -> vec4<u32> {",
            `    if (m >= ${M}u || p >= ${K}u) { return vec4<u32>(0u); }`,
            `    let ow = p % ${outWidth}u;`,
            `    let oh = (p / ${outWidth}u) % ${outHeight}u;`,
            `    let b = p / ${outWidth * outHeight}u;`,
            `    let ih = i32(oh * ${down}u + i * ${tapDown}u) - ${top};`,
            `    let iw = i32(ow * ${across}u + j * ${tapAcross}u) - ${left};`,
            `    if (ih < 0 || ih >= ${height} || iw < 0 || iw >= ${width}) { return vec4<u32>(0u); }`,
            `    return input0[(((b * ${height}u + u32(ih)) * ${width}u + u32(iw)) * ${inChannels}u + c) / 8u];`,
            "}"
        ],
        "places": (l) => [
            `    let aM${l} = row0 + aVector${l} * 8u;`,
            `    let aC${l} = aM${l} % ${inChannels}u;`,
            `    let aJ${l} = (aM${l} / ${inChannels}u) % ${kernelWidth}u;`,
            `    let aI${l} = aM${l} / ${inChannels * kernelWidth}u;`
        ],
        "fetch": (l, k) => ({ "inside": "true", "value": `tap(aI${l}, aJ${l}, aC${l}, aM${l}, ${k} + aLine${l})` })
    };
}

/** The passes of a node of a convolution of 16-bit floats (see the file's comment). */
export function convMatricesPasses(node, target) {
    const sizes = sizesOf(node);
    const { M, N, K, transposed } = sizes;
    if (node.op === "conv2dKernelGradient") {
        const gradient = operandOf("b", { M, K, N, "aT": false, "bT": false, "batched": false });
        const positions = sizes.inChannels % 8 === 0 ? positionsOperand(node, sizes) : positionsWordsOperand(node, sizes, tileOf("a", true, N));
        return matricesPasses(target, { "dtype": node.output.dtype, M, N, K, "count": 1, "operands": [positions, gradient], "byRows": M < N, "pipelined": target.capability !== undefined });
    }
    if (convPhasesMatricesTake(node)) {
        return { "passes": [convPhasesMatricesPass(node, target, target.capability !== undefined)], "scratch": 0 };
    }
    const kernel = transposed ? kernelTransposedOperand(sizes) : operandOf("b", { M, K, N, "aT": false, "bT": false, "batched": false });
    // The image is mostly the larger: workgroups go along the kernel first, sharing a tile of the
    // image, so that it is read once, the kernel's tiles kept by L2 (as matmul's, matrix-product.js).
    return matricesPasses(target, { "dtype": node.output.dtype, M, N, K, "count": 1, "operands": [transposed || sizes.inChannels % 8 === 0 ? imageOperand(node, sizes) : imageWordsOperand(node, sizes, tileOf("a", false, N)), kernel], "byRows": M < N, "pipelined": target.capability !== undefined });
}
