// A tiled product (tiled.js) whose sums are split into chunks that run side by side, for products
// whose few tiles and long sums would leave most of a GPU idle: one pass writes the sum of each
// chunk into the kernel's scratch memory, and a second adds up the chunks of each result element
// and stores it. The convolutions' kernel gradient (conv-tiled.js) and the split matmul, with
// dense and quantizedMatmul (matmul.js), are made of it.

import { gridFor, WORKGROUP, ZERO } from "../wgsl/index.js";
import { blockSizes, TILE, tileCount, tiledProduct } from "./tiled.js";

// The partial sums a split product keeps in scratch memory at most: 8 MB of 32-bit values, which
// bounds the memory a training step holds for its products, however large the layers.
const MOST_PARTIAL_SUMS = 2 ** 21;

/**
 * How to split the sums of `products` products of M x N, each of K terms: { blocks, chunks,
 * chunk }, the chunk a multiple of TILE. The blocks are the largest the sizes allow, and the
 * chunks as many as make `workgroups` workgroups with them, as long as each chunk has at least
 * `shortest` terms and the partial sums stay within MOST_PARTIAL_SUMS. Large blocks and more
 * chunks measure faster than smaller blocks with longer sums (tests/bench/kernels.mjs).
 */
export function splitting(M, N, K, products, { workgroups, shortest }) {
    const [blocks] = blockSizes(M, N);
    const tiles = tileCount(M, N, blocks) * products;
    const most = Math.min(Math.floor(K / shortest), Math.floor(MOST_PARTIAL_SUMS / (products * M * N)));
    const wanted = Math.max(1, Math.min(most, Math.ceil(workgroups / tiles)));
    // Chunks of equal length, as far as a multiple of TILE allows; one, of nothing, for an empty
    // sum (WGSL rejects a division by a constant 0, also in a pass that never runs).
    const chunk = Math.max(TILE, Math.ceil(K / wanted / TILE) * TILE);
    return { blocks, "chunks": Math.max(1, Math.ceil(K / chunk)), chunk };
}

/**
 * The passes of a split product, for passesKernel(): { passes, scratch }. Both passes bind the
 * kernel's inputs, its scratch memory (the partial sums, in `product.type`), then its result. A
 * product of one chunk stores its results itself, in one pass, and its scratch memory is a token.
 * - shader:  the Shader of both passes
 * - inputs:  the dtypes of the kernel's inputs
 * - dtype:   the dtype of its result
 * - product: the options of tiledProduct() but the store: M, N, K, type, loadA, loadB, aAlongK,
 *            bAlongN, products, and blocks, chunks and chunk (see splitting())
 * - store:   the lines that store `sum`, the whole sum of element (m, n) of product p
 */
export function splitProduct(shader, inputs, dtype, product, store) {
    const { M, N, type, products = 1, chunks } = product;
    const count = products * M * N;
    const declarations = [
        ...inputs.map((input, index) => `@group(0) @binding(${index}) var<storage, read> input${index}: array<${shader.layout(input).storage}>;`),
        `@group(0) @binding(${inputs.length}) var<storage, read_write> scratch: array<${type}>;`,
        `@group(0) @binding(${inputs.length + 1}) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`
    ];
    // Every buffer is named in both passes, so that both have the same bindings.
    const uses = [...inputs.map((_, index) => `input${index}`), "scratch", "output0"].map((name) => `    _ = arrayLength(&${name});`);
    const pass = (stores) => {
        const { lines, workgroups } = tiledProduct({ ...product, "store": stores, "maxWorkgroups": shader.maxWorkgroups });
        const source = [...declarations, "", ...lines];
        source.splice(source.findIndex((line) => line.startsWith("fn main(")) + 1, 0, ...uses);
        return { source, workgroups };
    };
    if (chunks === 1) {
        const { source, workgroups } = pass(store);
        return { "passes": [{ "source": shader.source(source), workgroups, count }], "scratch": 4 };
    }
    const partial = pass([`scratch[part * ${count}u + (p * ${M}u + m) * ${N}u + n] = sum;`]);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    // Divisors of 1 where the result is empty, when this pass never runs.
    const [rows, columns] = [Math.max(M, 1), Math.max(N, 1)];
    const combined = [
        ...declarations,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        ...uses,
        `    let index = id.x + id.y * ${grid.stride}u;`,
        `    if (index >= ${count}u) {`,
        "        return;",
        "    }",
        `    let p = index / ${rows * columns}u;`,
        `    let m = (index / ${columns}u) % ${rows}u;`,
        `    let n = index % ${columns}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var part = 0u; part < ${chunks}u; part++) {`,
        `        sum += scratch[part * ${count}u + index];`,
        "    }",
        ...store.map((line) => `    ${line}`),
        "}"
    ];
    return {
        "passes": [
            { "source": shader.source(partial.source), "workgroups": partial.workgroups, "count": count * chunks },
            { "source": shader.source(combined), "workgroups": grid.workgroups, count }
        ],
        "scratch": 4 * Math.max(count * chunks, 1)
    };
}
