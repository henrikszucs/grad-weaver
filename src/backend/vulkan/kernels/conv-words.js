// The image of conv2d and of conv2dKernelGradient on the matrix units (conv-matrices.js) where its
// channels are not a multiple of 8 (ResNet-50's first layer's 3): the 8 values of a chunk are then
// of several taps, each read alone, 16 bits, and packed into the vec4 that goes into workgroup
// memory. Each value is read from inside the image (its index chosen, 0 where it lies outside) and
// chosen after, so that the 8 loads go out together, as matrix-product.js's words of rows that are
// not aligned. Its 7 x 7 convolution of 3 channels ran on the tiled kernel of float32 (0.63 ms a
// step on "cuda", its kernel's gradient 0.62; PyTorch's 0.34 and 0.29).

import { convolutionGeometry } from "../../gpu/geometry.js";

// The lines of a function `name(..., at: u32) -> vec4<u32>` that packs the values that `value(e)`
// (WGSL of the value at chunk position `at + e`) gives.
const packed = (head, value) => [head, `    return vec4<u32>(${[0, 2, 4, 6].map((e) => `${value(e)} | (${value(e + 1)} << 16u)`).join(", ")});`, "}"];

/** A of conv2d, the image unfolded, read a value at a time (see the file's comment). */
export function imageWordsOperand(node, { x, kernelWidth, M, K }, tile) {
    const [, height, width] = node.output.shape;
    const [, inHeight, inWidth, channels] = x.shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, inHeight, inWidth, node.inputs[1].shape);
    return {
        ...tile,
        "binding": "u16",
        "helpers": [
            // Value k of row m, (b, h, w), of the patches: tap (i, j), channel c.
            "fn patchValue(b: u32, h: u32, w: u32, m: u32, k: u32) -> u32 {",
            `    let c = k % ${channels}u;`,
            `    let j = (k / ${channels}u) % ${kernelWidth}u;`,
            `    let i = k / ${channels * kernelWidth}u;`,
            `    let ih = i32(h * ${down}u + i * ${tapDown}u) - ${top};`,
            `    let iw = i32(w * ${across}u + j * ${tapAcross}u) - ${left};`,
            `    let ok = m < ${M}u && k < ${K}u && ih >= 0 && ih < ${inHeight} && iw >= 0 && iw < ${inWidth};`,
            `    let at = select(0u, ((b * ${inHeight}u + u32(ih)) * ${inWidth}u + u32(iw)) * ${channels}u + c, ok);`,
            "    return select(0u, u32(input0[at]), ok);",
            "}",
            ...packed("fn patch(b: u32, h: u32, w: u32, m: u32, kk: u32) -> vec4<u32> {", (e) => `patchValue(b, h, w, m, kk + ${e}u)`)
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

/** A of conv2dKernelGradient, the image a position a line, read a value at a time (see the file's comment). */
export function positionsWordsOperand(node, { x, kernelWidth, inChannels, M, K }, tile) {
    const [, height, width] = x.shape;
    const [, outHeight, outWidth] = node.inputs[1].shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, node.attrs.size);
    return {
        ...tile,
        "binding": "u16",
        "helpers": [
            // Value m, (i, j, c), at position p, (b, oh, ow).
            "fn tapValue(m: u32, p: u32) -> u32 {",
            `    let c = m % ${inChannels}u;`,
            `    let j = (m / ${inChannels}u) % ${kernelWidth}u;`,
            `    let i = m / ${inChannels * kernelWidth}u;`,
            `    let ow = p % ${outWidth}u;`,
            `    let oh = (p / ${outWidth}u) % ${outHeight}u;`,
            `    let b = p / ${outWidth * outHeight}u;`,
            `    let ih = i32(oh * ${down}u + i * ${tapDown}u) - ${top};`,
            `    let iw = i32(ow * ${across}u + j * ${tapAcross}u) - ${left};`,
            `    let ok = m < ${M}u && p < ${K}u && ih >= 0 && ih < ${height} && iw >= 0 && iw < ${width};`,
            `    let at = select(0u, ((b * ${height}u + u32(ih)) * ${width}u + u32(iw)) * ${inChannels}u + c, ok);`,
            "    return select(0u, u32(input0[at]), ok);",
            "}",
            ...packed("fn tap(m: u32, p: u32) -> vec4<u32> {", (e) => `tapValue(m + ${e}u, p)`)
        ],
        "places": (l) => [`    let aM${l} = row0 + aVector${l} * 8u;`],
        "fetch": (l, k) => ({ "inside": "true", "value": `tap(aM${l}, ${k} + aLine${l})` })
    };
}
