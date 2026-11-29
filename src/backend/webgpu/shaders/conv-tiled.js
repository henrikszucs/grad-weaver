// The convolutions as tiled products (tiled.js), which read each value from its buffer once per
// workgroup rather than once per result element: an image unfolded into rows of patches times
// the kernel (implicit GEMM). Images are [batch, height, width, channels], kernels [height,
// width, in, out]. The sums are as long as conv.js's and in the same type, in another order.
// - conv2d (and conv2dBias): [positions, kernel elements of a patch] x [kernel elements, out]
// - conv2dTranspose:         [positions of the image, (kernel row, column, out)] x [.., in]
// - conv2dKernelGradient:    [(kernel row, column, in), positions] x [positions, out], whose
//                            sum over the batch and every position is long: a split product
//                            (split-product.js), its chunks added up in a second pass

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { Shader, ZERO } from "../wgsl/index.js";
import { splitProduct, splitting } from "./split-product.js";
import { stored } from "./stored.js";
import { tiledProduct } from "./tiled.js";

// The kernel gradient's chunks each add up at least SHORTEST_CHUNK terms, whose loads unfold the
// image, and make up to WORKGROUP_FACTOR times the device's parallelWorkgroups: its sums over the
// batch and every position are long, and more chunks of them measure faster
// (tests/bench/kernels.mjs).
const SHORTEST_CHUNK = 512;
const WORKGROUP_FACTOR = 4;

// Strides and the padding before the first row and column of an image [height, width].
function geometry(node, height, width, kernelSize) {
    const [down, across] = node.attrs.strides;
    const [top, left] = convolutionPadding(height, width, kernelSize, node.attrs);
    return { down, across, top, left };
}

// The lines that read x[b, ih, iw, c] of an image, or 0 where (ih, iw) is padding.
function imageValue(shader, x, type, [height, width, channels]) {
    return [
        `if (ih < 0 || ih >= ${height} || iw < 0 || iw >= ${width}) {`,
        `    return ${ZERO[type]};`,
        "}",
        `let value = ${shader.load(`input0[((b * ${height}u + u32(ih)) * ${width}u + u32(iw)) * ${channels}u + c]`, x.dtype)};`,
        `return ${shader.widen("value", x.dtype, type)};`
    ];
}

// conv2d, and conv2dBias with its bias and activation (stored.js). One pass.
export function conv2dTiledShader(node, target) {
    const shader = new Shader(target);
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [batch, height, width, inChannels] = x.shape;
    const [kernelHeight, kernelWidth, , outChannels] = kernel.shape;
    const [, outHeight, outWidth] = node.output.shape;
    const { down, across, top, left } = geometry(node, height, width, kernel.shape);
    const type = shader.computeOf(dtype);
    const M = batch * outHeight * outWidth;
    const { lines, workgroups } = tiledProduct({
        M,
        "N": outChannels,
        "K": kernelHeight * kernelWidth * inChannels,
        type,
        // m: (b, oh, ow); k: (i, j, c).
        "loadA": [
            `let ow = m % ${outWidth}u;`,
            `let oh = (m / ${outWidth}u) % ${outHeight}u;`,
            `let b = m / ${outWidth * outHeight}u;`,
            `let c = k % ${inChannels}u;`,
            `let j = (k / ${inChannels}u) % ${kernelWidth}u;`,
            `let i = k / ${inChannels * kernelWidth}u;`,
            `let ih = i32(oh * ${down}u + i) - ${top};`,
            `let iw = i32(ow * ${across}u + j) - ${left};`,
            ...imageValue(shader, x, type, [height, width, inChannels])
        ],
        "aAlongK": true,
        "loadB": [`let value = ${shader.load(`input1[k * ${outChannels}u + n]`, kernel.dtype)};`, `return ${shader.widen("value", kernel.dtype, type)};`],
        "bAlongN": true,
        "store": [`output0[m * ${outChannels}u + n] = ${stored(shader, node, "sum", "n")};`],
        "maxWorkgroups": shader.maxWorkgroups,
        "parallelWorkgroups": shader.parallelWorkgroups
    });
    return { "source": shader.source([...shader.buffers(node.inputs.map((input) => input.dtype), [dtype]), "", ...lines]), workgroups, "count": M * outChannels };
}

// conv2dTranspose: the gradient of conv2d with respect to its image. One pass.
export function conv2dTransposeTiledShader(node, target) {
    const shader = new Shader(target);
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [batch, height, width] = node.output.shape;
    const { down, across, top, left } = geometry(node, height, width, kernel.shape);
    const type = shader.computeOf(dtype);
    const M = batch * height * width;
    const { lines, workgroups } = tiledProduct({
        M,
        "N": channels,
        "K": kernelHeight * kernelWidth * outChannels,
        type,
        // m: (b, h, w) of the result; k: (i, j, o). The result element at (h, w) got from the
        // convolution's result at (oh, ow) where oh * down + i - top = h.
        "loadA": [
            `let w = m % ${width}u;`,
            `let h = (m / ${width}u) % ${height}u;`,
            `let b = m / ${width * height}u;`,
            `let o = k % ${outChannels}u;`,
            `let j = (k / ${outChannels}u) % ${kernelWidth}u;`,
            `let i = k / ${outChannels * kernelWidth}u;`,
            `let shiftedH = i32(h) + ${top} - i32(i);`,
            `let shiftedW = i32(w) + ${left} - i32(j);`,
            `if (shiftedH < 0 || shiftedW < 0 || shiftedH % ${down} != 0 || shiftedW % ${across} != 0) {`,
            `    return ${ZERO[type]};`,
            "}",
            `let oh = u32(shiftedH / ${down});`,
            `let ow = u32(shiftedW / ${across});`,
            `if (oh >= ${inHeight}u || ow >= ${inWidth}u) {`,
            `    return ${ZERO[type]};`,
            "}",
            `let value = ${shader.load(`input0[((b * ${inHeight}u + oh) * ${inWidth}u + ow) * ${outChannels}u + o]`, x.dtype)};`,
            `return ${shader.widen("value", x.dtype, type)};`
        ],
        "aAlongK": true,
        // k: (i, j, o); n: c, of the kernel [i, j, c, o].
        "loadB": [
            `let value = ${shader.load(`input1[((k / ${outChannels}u) * ${channels}u + n) * ${outChannels}u + k % ${outChannels}u]`, kernel.dtype)};`,
            `return ${shader.widen("value", kernel.dtype, type)};`
        ],
        "bAlongN": false,
        "store": [`output0[m * ${channels}u + n] = ${shader.store(shader.round("sum", dtype), dtype)};`],
        "maxWorkgroups": shader.maxWorkgroups,
        "parallelWorkgroups": shader.parallelWorkgroups
    });
    return { "source": shader.source([...shader.buffers([x.dtype, kernel.dtype], [dtype]), "", ...lines]), workgroups, "count": M * channels };
}

// conv2dKernelGradient: the gradient of conv2d with respect to its kernel, a split product.
export function conv2dKernelGradientTiledShader(node, target) {
    const shader = new Shader(target);
    const [x, gradient] = node.inputs;
    const { dtype } = node.output;
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = node.attrs.size;
    const { down, across, top, left } = geometry(node, height, width, node.attrs.size);
    const type = shader.computeOf(dtype);
    const M = kernelHeight * kernelWidth * inChannels;
    const N = outChannels;
    const K = batch * outHeight * outWidth;
    const product = {
        M,
        N,
        K,
        type,
        // m: (i, j, c); k: (b, oh, ow).
        "loadA": [
            `let c = m % ${inChannels}u;`,
            `let j = (m / ${inChannels}u) % ${kernelWidth}u;`,
            `let i = m / ${inChannels * kernelWidth}u;`,
            `let ow = k % ${outWidth}u;`,
            `let oh = (k / ${outWidth}u) % ${outHeight}u;`,
            `let b = k / ${outWidth * outHeight}u;`,
            `let ih = i32(oh * ${down}u + i) - ${top};`,
            `let iw = i32(ow * ${across}u + j) - ${left};`,
            ...imageValue(shader, x, type, [height, width, inChannels])
        ],
        "aAlongK": false,
        "loadB": [`let value = ${shader.load(`input1[k * ${N}u + n]`, gradient.dtype)};`, `return ${shader.widen("value", gradient.dtype, type)};`],
        "bAlongN": true,
        ...splitting(M, N, K, 1, { "workgroups": WORKGROUP_FACTOR * shader.parallelWorkgroups, "shortest": SHORTEST_CHUNK })
    };
    return splitProduct(shader, [x.dtype, gradient.dtype], dtype, product, [`output0[m * ${N}u + n] = ${shader.store(shader.round("sum", dtype), dtype)};`]);
}
