// The shaders of a family of tiled products, the matrix products' (matmul.js) and the forward and
// transposed convolutions' (conv-tiled.js): in one pass (tiled.js), or split, their sums cut into
// chunks that run side by side (split-product.js), with the rule for when splitting pays; and for
// products of few rows, a pass of its own (rows-product.js). In one pass, a product can be finished
// by the element-wise work that alone reads its result (finish.js).

import { shaderFor } from "../wgsl/index.js";
import { MOST_ROWS, rowsProduct } from "./rows-product.js";
import { splitProduct, splitting } from "./split-product.js";
import { finished, productBuffers } from "./stored.js";
import { tiledProduct } from "./tiled.js";

// A split product's chunks each add up at least SHORTEST_CHUNK terms. Splitting pays for sums of
// at least LONG_SUM terms in products of at least SPLIT_WORK multiplications: below those, the
// second pass costs about what the chunks gain (tests/bench/kernels/kernels.mjs).
const SHORTEST_CHUNK = 64;
const LONG_SUM = 512;
const SPLIT_WORK = 2 ** 21;
// Sums longer than this are split into chunks of at most as many terms (splitting()'s `longest`).
const LONGEST_SUM = 8192;

// The split of the sums of `products` products of M x N x K for a device, as many workgroups as a
// product in one pass aims at (its splitWorkgroups, where it has them: the "vulkan" backend's
// tiles aim at fewer): splitting()'s { blocks, chunks, chunk }.
const splitFor = (M, N, K, products, target, largest = 4) => splitting(M, N, K, products, { "workgroups": target.splitWorkgroups ?? target.parallelWorkgroups, "shortest": SHORTEST_CHUNK, "longest": LONGEST_SUM, largest });

/**
 * The split of a product's sums where splitting pays (long sums, in more than one chunk), or
 * null: for kernels of several products of their own sizes (conv-phases.js).
 */
export function paidSplit(M, N, K, products, target) {
    const split = splitFor(M, N, K, products, target);
    return K >= LONG_SUM && M * N * K * products >= SPLIT_WORK && split.chunks > 1 ? split : null;
}

/**
 * The shaders of a family of products, of a node whose `packed` (position -> bits), where it has
 * one, names inputs held packed into 32-bit words (device/packed.js), which loadA and loadB
 * unpack. `productOf(shader, node, finishing)` returns { product, store }: the options of
 * tiledProduct() (M, N, K, type, loadA, loadB, aAlongK, bAlongN, products) and the lines that
 * store `sum`, element (m, n) of product p, through `finishing` where it is given (stored.js's
 * storeLine()); `sizesOf(node)` returns { M, N, K, products } (products: default 1) without
 * building any; `largeSplits`, whether its split passes may take blocks of 8 rows where the
 * device's do (splitting(): its `largestSplitBlock`, else its `largestBlock`). Returns
 * - tiled(node, target, finish): the product in one pass: { source, workgroups, count,
 *                            occupancy }. Each workgroup computes a tile of the result, each
 *                            invocation a block; with `finish` (finish.js), finished by the work
 *                            it gives, which binds after the product's inputs
 * - split(node, target):     the product split: { passes, scratch }
 * - splitPays(node, target): true if splitting pays, for kernel selection: long sums, in more
 *                            than one chunk
 * - rows(node, target):      the product of few rows in one pass (rows-product.js)
 * - fewRows(node):           true if rows() takes the node: at most MOST_ROWS rows a product
 */
export function productShaders(productOf, sizesOf, { largeSplits = false } = {}) {
    const splitOf = (node, target) => {
        const { M, N, K, products = 1 } = sizesOf(node);
        return splitFor(M, N, K, products, target, largeSplits ? target.largestSplitBlock ?? target.largestBlock : 4);
    };
    return {
        "tiled": (node, target, finish = null) => {
            const shader = shaderFor(target);
            const finishing = finished(shader, finish);
            const { product, store } = productOf(shader, node, finishing);
            const { lines, workgroups, occupancy } = tiledProduct({ ...product, store, "maxWorkgroups": shader.maxWorkgroups, "parallelWorkgroups": shader.parallelWorkgroups, "smallBlockWorkgroups": target.smallBlockWorkgroups, "largestBlock": target.largestBlock });
            const source = shader.source([...productBuffers(shader, node, finishing, node.packed), "", ...lines]);
            return { source, workgroups, "count": (product.products ?? 1) * product.M * product.N, occupancy };
        },
        "split": (node, target) => {
            const shader = shaderFor(target);
            const { product, store } = productOf(shader, node);
            return splitProduct(shader, node.inputs.map((input) => input.dtype), node.output.dtype, { ...product, ...splitOf(node, target) }, store, node.packed);
        },
        "rows": (node, target) => {
            const shader = shaderFor(target);
            const { product, store } = productOf(shader, node);
            const { lines, workgroups } = rowsProduct({ ...product, store, "maxWorkgroups": shader.maxWorkgroups, "parallelWorkgroups": shader.parallelWorkgroups });
            const source = shader.source([...shader.buffers(node.inputs.map((input) => input.dtype), [node.output.dtype], node.packed), "", ...lines]);
            return { source, workgroups, "count": (product.products ?? 1) * product.M * product.N };
        },
        "fewRows": (node) => sizesOf(node).M <= MOST_ROWS,
        "splitPays": (node, target) => {
            const { M, N, K, products = 1 } = sizesOf(node);
            return paidSplit(M, N, K, products, target) !== null;
        }
    };
}
