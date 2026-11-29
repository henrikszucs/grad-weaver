// The convolutions as tiled products (tiled.js), which read each value from its buffer once per
// workgroup rather than once per result element: an image unfolded into rows of patches times
// the kernel (implicit GEMM). Images are [batch, height, width, channels], kernels [height,
// width, in, out]. The sums are as long as conv.js's and in the same type, in another order.
// - conv2d (and conv2dBias): [positions, kernel elements of a patch] x [kernel elements, out]
// - conv2dTranspose:         [positions of the image, (kernel row, column, out)] x [.., in]
// - conv2dKernelGradient:    [(kernel row, column, in), positions] x [positions, out], whose
//                            sum over the batch and every position is long: it is cut into
//                            chunks that run side by side, and a second pass adds them up

import { convolutionPadding } from "../../../ops/definitions/conv.js";
import { gridFor, Shader, WORKGROUP, ZERO } from "../wgsl/index.js";
import { stored } from "./stored.js";
import { blockingOf, TILE, tileCount, tiledProduct } from "./tiled.js";

// The kernel gradient's sum over positions is cut into chunks of at least this many, and into
// no more chunks than make this many workgroups in all: enough to fill a GPU, and a bound on the
// scratch memory of the chunks' sums (one tile of results per workgroup, 1 KB in float32), however
// large the images and the batch.
const SHORTEST_CHUNK = 512;
const WORKGROUPS = 4096;

// The chunks of a sum of K terms for a product of `tiles` tiles: { chunks, chunk }, the chunk a
// multiple of TILE. The product takes the largest blocks, and gets its workgroups from chunks.
function chunking(K, tiles) {
    const wanted = Math.max(1, Math.min(Math.ceil(K / SHORTEST_CHUNK), Math.ceil(WORKGROUPS / tiles)));
    const chunk = Math.max(TILE, Math.ceil(K / wanted / TILE) * TILE);
    return { "chunks": Math.max(1, Math.ceil(K / chunk)), chunk };
}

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

// conv2dKernelGradient: the gradient of conv2d with respect to its kernel, in two passes: the
// chunks of the sum into scratch memory, then the chunks of each element added up.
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
    const blocks = blockingOf(M, N, 1, 1);
    const { chunks, chunk } = chunking(K, tileCount(M, N, blocks));
    const declarations = [
        `@group(0) @binding(0) var<storage, read> input0: array<${shader.layout(x.dtype).storage}>;`,
        `@group(0) @binding(1) var<storage, read> input1: array<${shader.layout(gradient.dtype).storage}>;`,
        `@group(0) @binding(2) var<storage, read_write> scratch: array<${type}>;`,
        `@group(0) @binding(3) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`
    ];
    const uses = ["_ = arrayLength(&input0);", "_ = arrayLength(&input1);", "_ = arrayLength(&scratch);", "_ = arrayLength(&output0);"];
    const product = tiledProduct({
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
        chunks,
        chunk,
        blocks,
        "store": [`scratch[(part * ${M}u + m) * ${N}u + n] = sum;`],
        "maxWorkgroups": shader.maxWorkgroups
    });
    // The arrays are used in both passes, so that both have the same bindings.
    const partial = [...declarations, "", ...product.lines];
    const main = partial.findIndex((line) => line.startsWith("fn main("));
    partial.splice(main + 1, 0, ...uses.map((line) => `    ${line}`));
    const count = M * N;
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const combined = [
        ...declarations,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        ...uses.map((line) => `    ${line}`),
        `    let index = id.x + id.y * ${grid.stride}u;`,
        `    if (index >= ${count}u) {`,
        "        return;",
        "    }",
        `    var sum = ${ZERO[type]};`,
        `    for (var part = 0u; part < ${chunks}u; part++) {`,
        `        sum += scratch[part * ${count}u + index];`,
        "    }",
        `    output0[index] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return {
        "passes": [
            { "source": shader.source(partial), "workgroups": product.workgroups, "count": count * chunks },
            { "source": shader.source(combined), "workgroups": grid.workgroups, count }
        ],
        "scratch": 4 * Math.max(count * chunks, 1)
    };
}

