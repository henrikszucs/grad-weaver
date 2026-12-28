// A tiled product (tiled.js) whose sums are split into chunks that run side by side, for products
// whose few tiles and long sums would leave most of a GPU idle: one pass writes the sum of each
// chunk into the kernel's scratch memory, and a second adds up the chunks of each result element
// and stores it. The convolutions' kernel gradient (conv-tiled.js) and the split matmul, with
// dense and quantizedMatmul (matmul.js), are made of it.

import { BYTES, perElement, usesOf, ZERO } from "../wgsl/index.js";
import { blockSizes, TILE, tileCount } from "./blocks.js";
import { tiledProduct } from "./tiled.js";

// The partial sums a split product keeps in scratch memory at most: 8 MB of 32-bit values, which
// bounds the memory a training step holds for its products, however large the layers.
const MOST_PARTIAL_SUMS = 2 ** 21;

/**
 * How to split the sums of `products` products of M x N, each of K terms: { blocks, chunks,
 * chunk }, the chunk a multiple of TILE. The blocks are the largest the sizes allow up to
 * `largest` a side, but 8 x 8 only where the caller gives `eights` (in one stage they made
 * ResNet-50's split convolutions 45% slower on "vulkan"): 4 x 4, or 8 x 4 where the caller allows 8
 * (the matrix products: GPT-2's split weights' gradients 16% faster on "vulkan" and "cuda", where
 * ResNet-50's split convolutions were 3 to 4% slower), and the chunks as many as make `workgroups` workgroups with
 * them, as long as each chunk has at least `shortest` terms and the partial sums stay within
 * `room` values (MOST_PARTIAL_SUMS). Large blocks and more chunks measure faster than smaller blocks with longer
 * sums (tests/bench/kernels/kernels.mjs). With `longest`, a sum longer than that is cut into chunks of at
 * most that many terms however many workgroups its tiles make, its partial sums then allowed up
 * to an eighth of the first operand (products x M x K): workgroups that walk long sums drift
 * apart and share less of what the GPU's cache holds (GPT-2's scores' gradient into its last
 * layer's input, a sum of 50,257 terms, ran at 10 TFLOPS in one pass and 15.4 in chunks of 7,180
 * on "vulkan"; tests/bench/large/large-products.mjs).
 *
 * `eights`, the workgroups that keep the device busy (its parallelWorkgroups), allows blocks of
 * 8 x 8, which sum in two stages (tiled-stages.js), and takes blocks of 8 rows only where their
 * tiles in as many chunks as the sums allow make at least as many workgroups, twice as many for
 * blocks of 8 x 4, which sum in one stage (ResNet-18's kernel gradients of 8 x 4 in 72 workgroups
 * took 25 to 27% longer on "cuda" than 4 x 4 in 144); blocks of 8 x 8 then take chunks for twice as
 * many, or one where their tiles alone make as many, as the device's largest blocks do where those
 * are 4 x 4 ("webgpu"'s split products: there the U-Net's and DDPM's kernel gradients of 288 and
 * 576 tiles over sums of 1,024 and 4,096 terms took 4 to 15% longer in two to four chunks, one of
 * 16,384 terms 2% less; blocks smaller than the largest take chunks for `workgroups`). A workgroup
 * of 8 x 8 sums four times what one of 4 x 4 does, and pays with fewer chunks: the convolutions'
 * kernel gradients of the U-Net took 14 to 16% less time than in 4 x 4 on "vulkan" and "cuda",
 * DDPM's 27 to 28%; in chunks for four times as many workgroups 2 to 3% more than for twice as
 * many, the partial sums of more chunks written and added up again
 * (docs/plans/done/2026-12-26-desktop-gaps-left.md, step 5).
 */
export function splitting(M, N, K, products, { workgroups, shortest, longest = Infinity, largest = 4, eights = 0, room = MOST_PARTIAL_SUMS }) {
    const long = Math.ceil(K / longest);
    const space = long > 1 ? Math.max(room, Math.floor(products * M * K / 8)) : room;
    const most = Math.min(Math.floor(K / shortest), Math.floor(space / (products * M * N)));
    const tilesOf = (blocks) => tileCount(M, N, blocks) * products;
    const square = (blocks) => eights > 0 && blocks.rows === 8 && blocks.columns === 8;
    const allowed = (blocks) => (eights === 0 ? blocks.rows * blocks.columns <= 32 : blocks.rows < 8 || tilesOf(blocks) * Math.max(1, most) >= (square(blocks) ? eights : 2 * eights));
    const blocks = blockSizes(M, N, largest).find(allowed);
    const tiles = tilesOf(blocks);
    const busy = eights > 0 && blocks.rows === largest && blocks.columns === largest && tiles >= eights;
    const aim = busy ? 1 : square(blocks) ? Math.ceil(2 * eights / tiles) : Math.ceil(workgroups / tiles);
    const wanted = Math.max(1, Math.min(most, Math.max(long, aim)));
    // Chunks of equal length, as far as a multiple of TILE allows; one, of nothing, for an empty
    // sum (WGSL rejects a division by a constant 0, also in a pass that never runs).
    const chunk = Math.max(TILE, Math.ceil(K / wanted / TILE) * TILE);
    return { blocks, "chunks": Math.max(1, Math.ceil(K / chunk)), chunk };
}

/**
 * The buffers of a split product's passes, { declarations, uses }: the kernel's inputs, its
 * scratch memory (of `type`) and its result, and the lines (usesOf()) that name every one in
 * main(), so that each pass has the same bindings; for other passes of a kernel of such passes.
 */
export function splitBuffers(shader, inputs, dtype, type, packed = new Map()) {
    const declarations = [
        ...inputs.map((input, index) => `@group(0) @binding(${index}) var<storage, read> input${index}: array<${packed.has(index) ? "u32" : shader.layout(input).storage}>;`),
        `@group(0) @binding(${inputs.length}) var<storage, read_write> scratch: array<${type}>;`,
        `@group(0) @binding(${inputs.length + 1}) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`
    ];
    return { declarations, "uses": usesOf([...inputs.map((_, index) => `input${index}`), "scratch", "output0"]) };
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
 * - packed:  the inputs (position -> bits) held packed into 32-bit words (device/packed.js)
 */
export function splitProduct(shader, inputs, dtype, product, store, packed = new Map()) {
    const { M, N, type, products = 1, chunks } = product;
    const count = products * M * N;
    const { declarations, uses } = splitBuffers(shader, inputs, dtype, type, packed);
    // A pass of the product, with the workgroups a multiprocessor of "cuda" should fit where its
    // blocks ask (tiledProduct()'s occupancy: blocks of 8 x 8).
    const pass = (stores) => {
        const { lines, workgroups, occupancy } = tiledProduct({ ...product, "store": stores, "maxWorkgroups": shader.maxWorkgroups });
        const source = [...declarations, "", ...lines];
        source.splice(source.findIndex((line) => line.startsWith("fn main(")) + 1, 0, ...uses);
        return { source, workgroups, occupancy };
    };
    if (chunks === 1) {
        const { source, workgroups, occupancy } = pass(store);
        return { "passes": [{ "source": shader.source(source), workgroups, count, occupancy }], "scratch": 4 };
    }
    const partial = pass([`scratch[part * ${count}u + (p * ${M}u + m) * ${N}u + n] = sum;`]);
    const main = perElement(count, shader.maxWorkgroups, "index", uses);
    // Divisors of 1 where the result is empty, when this pass never runs.
    const [rows, columns] = [Math.max(M, 1), Math.max(N, 1)];
    const combined = [
        ...declarations,
        "",
        ...main.lines,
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
            { "source": shader.source(partial.source), "workgroups": partial.workgroups, "count": count * chunks, "occupancy": partial.occupancy },
            { "source": shader.source(combined), "workgroups": main.workgroups, count }
        ],
        // The partial sums in `type`: 8 bytes each in f64, whose half was written past the end.
        "scratch": BYTES[type] * Math.max(count * chunks, 1)
    };
}
