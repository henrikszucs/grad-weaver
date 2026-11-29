// The matrix product shaders: a tiled product (tiled.js), and one whose sums are split into chunks
// (split-product.js) for few products with long sums. Both also compute dense (with stored() of
// stored.js) and quantizedMatmul.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { Shader } from "../wgsl/index.js";
import { splitProduct, splitting } from "./split-product.js";
import { stored } from "./stored.js";
import { tiledProduct } from "./tiled.js";

// The split product's chunks each add up at least this many terms. Splitting pays for sums of
// at least LONG_SUM terms in products of at least SPLIT_WORK multiplications: below those, the
// second pass costs about what the chunks gain (tests/bench/kernels.mjs).
const SHORTEST_CHUNK = 64;
const LONG_SUM = 512;
const SPLIT_WORK = 2 ** 21;

// quantizedMatmul's result from the int32 sum of the codes: converted to the result's dtype
// (exactly as the host rounds), times the scale of its row, then of its column. A scale of one
// element is the same for all.
function rescaled(shader, node, sum, row, column) {
    const { dtype } = node.output;
    const [, aScale, , bScale] = node.inputs;
    const type = shader.computeOf(dtype);
    const at = (scale, index) => (scale.shape.reduce((count, size) => count * size, 1) === 1 ? "0u" : index);
    let value = shader.round(shader.widen(sum, "int32", type), dtype);
    value = shader.round(`${value} * ${shader.load(`input1[${at(aScale, row)}]`, aScale.dtype)}`, dtype);
    value = shader.round(`${value} * ${shader.load(`input3[${at(bScale, column)}]`, bScale.dtype)}`, dtype);
    return shader.store(value, dtype);
}

// The matrices of a matmul, dense or quantizedMatmul node (quantizedMatmul takes [a, aScale, b,
// bScale]), and its sizes: `products` products of [M, K] and [K, N] (see productLayout()).
function sizesOf(node) {
    const quantized = node.op === "quantizedMatmul";
    const [a, b] = quantized ? [node.inputs[0], node.inputs[2]] : node.inputs;
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    return { quantized, a, b, batched, "M": rows, "N": columns, "K": inner, "products": count };
}

/**
 * The product of a matmul, dense or quantizedMatmul node: { product, store }, the options of
 * tiledProduct() and the lines that store `sum`, element (m, n) of product p. Floats are summed
 * in float32 (the host sums in doubles); integers wrap exactly as on the host; quantizedMatmul
 * sums its codes in int32.
 */
function productOf(shader, node) {
    const { quantized, a, b, batched, M: rows, N: columns, K: inner, products } = sizesOf(node);
    const bInput = quantized ? "input2" : "input1";
    const type = quantized ? "i32" : shader.computeOf(node.output.dtype);
    return {
        "product": {
            "M": rows,
            "N": columns,
            "K": inner,
            type,
            "loadA": [`let value = ${shader.load(`input0[p * ${rows * inner}u + m * ${inner}u + k]`, a.dtype)};`, `return ${shader.widen("value", a.dtype, type)};`],
            "aAlongK": true,
            "loadB": [`let value = ${shader.load(`${bInput}[${batched ? `p * ${inner * columns}u + ` : ""}k * ${columns}u + n]`, b.dtype)};`, `return ${shader.widen("value", b.dtype, type)};`],
            "bAlongN": true,
            products
        },
        "store": [`output0[p * ${rows * columns}u + m * ${columns}u + n] = ${quantized ? rescaled(shader, node, "sum", "m", "n") : stored(shader, node, "sum", "n")};`]
    };
}

// The split of a product node's sums for a device (see splitting()): as many workgroups as a
// product in one pass aims at.
function splitOf(node, target) {
    const { M, N, K, products } = sizesOf(node);
    return splitting(M, N, K, products, { "workgroups": target.parallelWorkgroups, "shortest": SHORTEST_CHUNK });
}

// True if splitting the sums of a product node pays: long sums, in more than one chunk.
export function productSplitPays(node, target) {
    const { M, N, K, products } = sizesOf(node);
    return K >= LONG_SUM && M * N * K * products >= SPLIT_WORK && splitOf(node, target).chunks > 1;
}

// matmul, dense and quantizedMatmul as a tiled product: each workgroup computes a tile of the
// result, each invocation a block of it, from tiles of both matrices in workgroup memory.
export function matmulShader(node, target) {
    const shader = new Shader(target);
    const { product, store } = productOf(shader, node);
    const { lines, workgroups } = tiledProduct({ ...product, store, "maxWorkgroups": shader.maxWorkgroups, "parallelWorkgroups": shader.parallelWorkgroups });
    const source = shader.source([...shader.buffers(node.inputs.map((input) => input.dtype), [node.output.dtype]), "", ...lines]);
    return { source, workgroups, "count": product.products * product.M * product.N };
}

// matmul, dense and quantizedMatmul as a split product: { passes, scratch }.
export function matmulSplitShader(node, target) {
    const shader = new Shader(target);
    const { product, store } = productOf(shader, node);
    return splitProduct(shader, node.inputs.map((input) => input.dtype), node.output.dtype, { ...product, ...splitOf(node, target) }, store);
}
