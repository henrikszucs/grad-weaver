// The convolutions as tiled products (tiled.js), which read each value from its buffer once per
// workgroup rather than once per result element: an image unfolded into rows of patches times
// the kernel (implicit GEMM). Images are [batch, height, width, channels], kernels [height,
// width, in, out]. The sums are as long as conv.js's and in the same type, in another order.
// - conv2d (and conv2dBias): [positions, kernel elements of a patch] x [kernel elements, out]
// - conv2dTranspose:         [positions of the image, (kernel row, column, out)] x [.., in]
//   Both in one pass, or split (split-product.js) where a wide layer's sums are long. Of one
//   group: a grouped convolution's product has zeros outside its groups, and runs directly.
// - conv2dKernelGradient:    [(kernel row, column, in), positions] x [positions, out], whose
//                            sum over the batch and every position is long: a split product
//                            (split-product.js), its chunks added up in a second pass
// A kernel of 1 x 1 of stride 1 without padding (pointwise()) reads its image as the matrix it is;
// the others unfold it with one division a level (divided()), what a row needs once a tile (rowA
// of tiled.js), and read the padding as 0 without a branch (insideValue()).

import { sizeOf } from "../../../core/graph/shape.js";
import { convolutionGeometry } from "../../gpu/geometry.js";
import { shaderFor, ZERO } from "../wgsl/index.js";
import { productShaders } from "./products.js";
import { splitProduct, splitting } from "./split-product.js";
import { storeLine } from "./stored.js";

// The kernel gradient's chunks each add up at least SHORTEST_CHUNK terms, whose loads unfold the
// image, and make up to WORKGROUP_FACTOR times the device's splitWorkgroups (else its
// parallelWorkgroups): its sums over the batch and every position are long, and more chunks of
// them measure faster (tests/bench/kernels/kernels.mjs). Their partial sums take up to
// PARTIAL_SUMS values (32 MB), four times what other split products keep (split-product.js):
// within 8 MB the U-Net's kernel gradients took 5 to 6% more time on "vulkan" and "cuda" and
// DDPM's 13 to 18%, and a step's held 126 MiB of partial sums where it holds 190 (DDPM's 338, 390)
// (docs/plans/done/2026-12-26-desktop-gaps-left.md, step 5).
const SHORTEST_CHUNK = 512;
const WORKGROUP_FACTOR = 4;
const PARTIAL_SUMS = 2 ** 23;

// The lines that return element `index` of `buffer` (of `dtype`, as `type`) where `inside`, and 0
// elsewhere, without a branch: element 0 is read there and left out, so that the invocations at an
// image's edge take no path of their own. A row or column of the image is inside where it is less
// than the size as a u32, which a negative one (i32) is not.
function insideValue(shader, buffer, dtype, type, index, inside) {
    return [
        `let inside = ${inside};`,
        `let value = ${shader.load(`${buffer}[select(0u, ${index}, inside)]`, dtype)};`,
        `return select(${ZERO[type]}, ${shader.widen("value", dtype, type)}, inside);`
    ];
}

// Whether a convolution of `kernelSize` takes each position of an image of [height, width] to the
// same position of its result of [outHeight, outWidth]: a kernel of 1 x 1, of stride 1, without
// padding. Its image is then the matrix [positions, channels] as it is, read without the
// divisions that unfold one, which ptxas made each a division by a reciprocal worked out again
// every step (ResNet-50's kernel gradients of 1 x 1 took 1.4 times "vulkan"'s time on "cuda").
function pointwise(node, [height, width], [outHeight, outWidth], kernelSize) {
    const { down, across, top, left } = convolutionGeometry(node, height, width, kernelSize);
    return kernelSize[0] === 1 && kernelSize[1] === 1 && down === 1 && across === 1 && top === 0 && left === 0 && outHeight === height && outWidth === width;
}

// The lines that set `quotient` and `remainder` of `value` by `size`, with one division: by a size
// that is no power of two, NVIDIA's compilers divide anew for each remainder and quotient, and
// such divisions took a fifth of ResNet-50's 3 x 3 convolutions' time on "vulkan".
function divided(value, size, quotient, remainder) {
    const rest = (size & (size - 1)) === 0 ? `${value} % ${size}u` : `${value} - ${quotient} * ${size}u`;
    return [`let ${quotient} = ${value} / ${size}u;`, `let ${remainder} = ${rest};`];
}

// The lines that read element `index` of `buffer`, of `dtype`, as `type`.
function valueAt(shader, buffer, dtype, type, index) {
    return [`let value = ${shader.load(`${buffer}[${index}]`, dtype)};`, `return ${shader.widen("value", dtype, type)};`];
}

// The sizes of a product of conv2d (or conv2dBias) or of conv2dTranspose: [M, K] x [K, N].
function sizesOf(node) {
    const [x, kernel] = node.inputs;
    const [kernelHeight, kernelWidth, inChannels, outChannels] = kernel.shape;
    const positions = sizeOf(node.output.shape.slice(0, 3));
    return node.op === "conv2dTranspose"
        ? { "M": positions, "N": inChannels, "K": kernelHeight * kernelWidth * outChannels }
        : { "M": positions, "N": outChannels, "K": kernelHeight * kernelWidth * x.shape[3] };
}

// conv2d, and conv2dBias with its bias and activation (stored.js), as a product: { product,
// store }, the options of tiledProduct() and the lines that store `sum`, or finish it
// (`finishing`, stored.js's finished()).
function conv2dProductOf(shader, node, finishing = null) {
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [, height, width, inChannels] = x.shape;
    const [, kernelWidth] = kernel.shape;
    const [, outHeight, outWidth] = node.output.shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, kernel.shape);
    const type = shader.computeOf(dtype);
    const { M, N, K } = sizesOf(node);
    return {
        "product": {
            M,
            N,
            K,
            type,
            // m: (b, oh, ow), its row the first tap of its patch: its element of the image (rowA's
            // x, which may be in the padding), row and column (y and z, negative in the padding);
            // k: (i, j, c).
            ...(pointwise(node, [height, width], [outHeight, outWidth], kernel.shape) ? { "loadA": valueAt(shader, "input0", x.dtype, type, `m * ${inChannels}u + k`) } : {
                "rowA": [
                    ...divided("m", outWidth, "mw", "ow"),
                    ...divided("mw", outHeight, "b", "oh"),
                    `let y = i32(oh * ${down}u) - ${top};`,
                    `let x = i32(ow * ${across}u) - ${left};`,
                    `return vec4<i32>(((i32(b) * ${height} + y) * ${width} + x) * ${inChannels}, y, x, 0);`
                ],
                "loadA": [
                    ...divided("k", inChannels, "kc", "c"),
                    ...divided("kc", kernelWidth, "i", "j"),
                    `let dy = i32(i * ${tapDown}u);`,
                    `let dx = i32(j * ${tapAcross}u);`,
                    ...insideValue(shader, "input0", x.dtype, type, `u32(row.x + (dy * ${width} + dx) * ${inChannels} + i32(c))`, `(u32(row.y + dy) < ${height}u) & (u32(row.z + dx) < ${width}u)`)
                ]
            }),
            "aAlongK": true,
            "loadB": [`let value = ${shader.load(`input1[k * ${N}u + n]`, kernel.dtype)};`, `return ${shader.widen("value", kernel.dtype, type)};`],
            "bAlongN": true
        },
        "store": [storeLine(shader, node, `m * ${N}u + n`, "sum", "n", finishing)]
    };
}

// conv2dTranspose, the gradient of conv2d with respect to its image, as a product (see above).
function conv2dTransposeProductOf(shader, node, finishing = null) {
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [, inHeight, inWidth, outChannels] = x.shape;
    const [, kernelWidth, channels] = kernel.shape;
    const [, height, width] = node.output.shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, kernel.shape);
    const type = shader.computeOf(dtype);
    const { M, N, K } = sizesOf(node);
    const point = pointwise(node, [height, width], [inHeight, inWidth], kernel.shape);
    const unit = down === 1 && across === 1;
    return {
        "product": {
            M,
            N,
            K,
            type,
            // m: (b, h, w) of the result; k: (i, j, o). The result element at (h, w) got from the
            // convolution's result at (oh, ow) where oh * down + i * tapDown - top = h: shifted
            // (rowA's y and z: h + top, w + left), as a u32 past every size where negative, and
            // divided where the stride is more than 1. Of stride 1, rowA's x is the element of the
            // convolution's result at (h + top, w + left), which the taps step back from.
            ...(point ? { "loadA": valueAt(shader, "input0", x.dtype, type, `m * ${outChannels}u + k`) } : {
                "rowA": [
                    ...divided("m", width, "mw", "w"),
                    ...divided("mw", height, "b", "h"),
                    `let y = i32(h) + ${top};`,
                    `let x = i32(w) + ${left};`,
                    unit ? `return vec4<i32>(((i32(b) * ${inHeight} + y) * ${inWidth} + x) * ${outChannels}, y, x, 0);` : `return vec4<i32>(i32(b) * ${inHeight}, y, x, 0);`
                ],
                "loadA": [
                    ...divided("k", outChannels, "ko", "o"),
                    ...divided("ko", kernelWidth, "i", "j"),
                    `let dy = i32(i * ${tapDown}u);`,
                    `let dx = i32(j * ${tapAcross}u);`,
                    ...(unit ? insideValue(shader, "input0", x.dtype, type, `u32(row.x - (dy * ${inWidth} + dx) * ${outChannels} + i32(o))`, `(u32(row.y - dy) < ${inHeight}u) & (u32(row.z - dx) < ${inWidth}u)`) : [
                        "let shiftedH = u32(row.y - dy);",
                        "let shiftedW = u32(row.z - dx);",
                        `let oh = shiftedH / ${down}u;`,
                        `let ow = shiftedW / ${across}u;`,
                        ...insideValue(shader, "input0", x.dtype, type, `((u32(row.x) + oh) * ${inWidth}u + ow) * ${outChannels}u + o`, `(oh < ${inHeight}u) & (ow < ${inWidth}u) & (shiftedH % ${down}u == 0u) & (shiftedW % ${across}u == 0u)`)
                    ])
                ]
            }),
            "aAlongK": true,
            // k: (i, j, o); n: c, of the kernel [i, j, c, o].
            "loadB": valueAt(shader, "input1", kernel.dtype, type, point ? `n * ${outChannels}u + k` : `((k / ${outChannels}u) * ${channels}u + n) * ${outChannels}u + k % ${outChannels}u`),
            "bAlongN": false
        },
        "store": [storeLine(shader, node, `m * ${N}u + n`, "sum", "n", finishing)]
    };
}

const productOf = (shader, node, finishing) => (node.op === "conv2dTranspose" ? conv2dTransposeProductOf : conv2dProductOf)(shader, node, finishing);

// conv2d (conv2dBias) or conv2dTranspose as a tiled product, in one pass or split, where a wide
// layer's sums (kernel rows x columns x channels) are long (products.js); in one pass, finished by
// the element-wise work after it where it is given that work (convTiledShader(node, target,
// finish): finish.js).
const shaders = productShaders(productOf, sizesOf);
export const convTiledShader = shaders.tiled;
export const convSplitPasses = shaders.split;
export const convSplitPays = shaders.splitPays;

// conv2dKernelGradient: the gradient of conv2d with respect to its kernel, a split product, in
// blocks of 8 rows where the device's split products take them (its largestSplitBlock, else its
// largestBlock: "vulkan" and "cuda") and they make its parallel workgroups (splitting()'s `eights`).
export function conv2dKernelGradientTiledPasses(node, target) {
    const shader = shaderFor(target);
    const [x, gradient] = node.inputs;
    const { dtype } = node.output;
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = node.attrs.size;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, node.attrs.size);
    const type = shader.computeOf(dtype);
    const M = kernelHeight * kernelWidth * inChannels;
    const N = outChannels;
    const K = batch * outHeight * outWidth;
    const product = {
        M,
        N,
        K,
        type,
        // m: (i, j, c), its row the channel (rowA's x) and the tap's offsets from a position of the
        // result in the image (y and z); k: (b, oh, ow).
        ...(pointwise(node, [height, width], [outHeight, outWidth], node.attrs.size) ? { "loadA": valueAt(shader, "input0", x.dtype, type, `k * ${inChannels}u + m`) } : {
            "rowA": [
                ...divided("m", inChannels, "mc", "c"),
                ...divided("mc", kernelWidth, "i", "j"),
                `return vec4<i32>(i32(c), i32(i * ${tapDown}u) - ${top}, i32(j * ${tapAcross}u) - ${left}, 0);`
            ],
            "loadA": [
                ...divided("k", outWidth, "kw", "ow"),
                ...divided("kw", outHeight, "b", "oh"),
                `let ih = i32(oh * ${down}u) + row.y;`,
                `let iw = i32(ow * ${across}u) + row.z;`,
                ...insideValue(shader, "input0", x.dtype, type, `((b * ${height}u + u32(ih)) * ${width}u + u32(iw)) * ${inChannels}u + u32(row.x)`, `(u32(ih) < ${height}u) & (u32(iw) < ${width}u)`)
            ]
        }),
        "aAlongK": false,
        "loadB": [`let value = ${shader.load(`input1[k * ${N}u + n]`, gradient.dtype)};`, `return ${shader.widen("value", gradient.dtype, type)};`],
        "bAlongN": true,
        ...splitting(M, N, K, 1, { "workgroups": WORKGROUP_FACTOR * (target.splitWorkgroups ?? shader.parallelWorkgroups), "shortest": SHORTEST_CHUNK, "largest": target.largestSplitBlock ?? target.largestBlock ?? 4, "eights": shader.parallelWorkgroups, "room": PARTIAL_SUMS })
    };
    return splitProduct(shader, [x.dtype, gradient.dtype], dtype, product, [`output0[m * ${N}u + n] = ${shader.store(shader.round("sum", dtype), dtype)};`]);
}
