// matmul and dense on WebGL in blocks of 4 rows x 4 columns a pixel, as the convolutions have them
// (conv-blocked.js). The first draw is the packed kernels' (products-packed.js): a's rows and b's
// columns packed along the sum, four values a texel. The second draws a pixel per block (and per
// chunk of the sum, where the blocks are too few to keep a GPU busy): for each texel of the sum,
// the 4 texels of its columns make a mat4 and the 4 of its rows a vec4 each, and each vec4 * mat4
// adds 4 sums of products, 64 products from 8 fetches (the packed kernels: 4 from 2). Neighbouring
// pixels take neighbouring blocks of columns (with rows first, shakespeare's and mnist-cnn's
// products took 5% longer in all, some shorter, some longer). Its 16 sums go to four textures
// through draw buffers, a vec4 of columns for each row. The third adds up each
// result's chunks and draws the result, with dense's bias and activation. float32, on texels of
// words or floats, where blocks pay (blockedProductPays()) and a draw writes four textures.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { Glsl } from "../glsl/index.js";
import { matmulPackedPasses, matmulPackedPays } from "./products-packed.js";
import { productSum } from "./products.js";

// Pixels the second draw aims at, and the fewest texel pairs a chunk sums.
const PIXELS = 32768;
const LEAST = 16;

// True where blocks pay: where packing does, with 4 rows and 4 columns or more.
export function blockedProductPays(node, device) {
    const { rows, columns } = productLayout(node.inputs[0].shape, node.inputs[1].shape);
    return matmulPackedPays(node, device) && rows >= 4 && columns >= 4;
}

// The three draws (passesKernel()) and the kernel's five textures; `pixels` and `least` as
// matmulPackedPasses() takes them (a test makes them small, to split small products).
export function matmulBlockedPasses(node, target, { pixels = PIXELS, least = LEAST } = {}) {
    const [a, b] = node.inputs;
    const { "count": products, "rows": M, "inner": K, "columns": N, batched } = productLayout(a.shape, b.shape);
    const bias = node.inputs.length === 3;
    const groups = Math.ceil(K / 4);
    const rowBlocks = Math.ceil(M / 4);
    const columnBlocks = Math.ceil(N / 4);
    const blocks = products * rowBlocks * columnBlocks;
    const chunkGroups = Math.ceil(groups / Math.max(1, Math.min(Math.ceil(groups / least), Math.floor(pixels / blocks))));
    const chunks = Math.max(1, Math.ceil(groups / Math.max(1, chunkGroups)));
    const aTexels = products * groups * M;
    const { passes, scratch } = matmulPackedPasses(node, target);
    const texels = scratch[0].count;

    const glsl = new Glsl(target);
    const index = glsl.index;
    const sums = {
        "source": glsl.source({
            "inputs": [{ "count": texels, "packed": true }],
            "count": chunks * blocks,
            "body": [
                `${index} nb = ${glsl.mod("i", columnBlocks)};`,
                `${index} mb = ${glsl.mod(glsl.div("i", columnBlocks), rowBlocks)};`,
                `${index} p = ${glsl.mod(glsl.div("i", rowBlocks * columnBlocks), products)};`,
                glsl.code`${index} first = ${glsl.div("i", blocks)} * ${chunkGroups};`,
                // Rows and columns past the last repeat it, in a block that ends in part.
                ...[0, 1, 2, 3].map((j) => glsl.code`${index} ${`a${j}`} = p * ${groups * M} + min(mb * ${4} + ${j}, ${M - 1});`),
                ...[0, 1, 2, 3].map((q) => glsl.code`${index} ${`b${q}`} = ${aTexels} + ${batched ? glsl.code`p * ${groups * N} + ` : ""}min(nb * ${4} + ${q}, ${N - 1});`),
                ...[0, 1, 2, 3].map((j) => `vec4 sum${j} = vec4(0.0);`),
                `${glsl.loop("j", chunkGroups)} {`,
                `    ${index} g = first + j;`,
                `    if (g < ${glsl.literal(groups)}) {`,
                glsl.code`        mat4 columns = mat4(input0_at4(b0 + g * ${N}), input0_at4(b1 + g * ${N}), input0_at4(b2 + g * ${N}), input0_at4(b3 + g * ${N}));`,
                ...[0, 1, 2, 3].map((j) => glsl.code`        ${`sum${j}`} += input0_at4(${`a${j}`} + g * ${M}) * columns;`),
                "    }",
                "}"
            ],
            "results": [0, 1, 2, 3].map((j) => ({ "value": `sum${j}`, "packed": true }))
        }),
        "inputs": ["scratch0"],
        "output": ["scratch1", "scratch2", "scratch3", "scratch4"]
    };

    // Element (p, m, n) adds up lane n % 4 of row m % 4's texture over its block's chunks.
    const adding = new Glsl(target);
    const at = adding.index;
    const total = productSum(adding, node, "n", "input4");
    const add = {
        "source": adding.source({
            "inputs": [...[0, 1, 2, 3].map(() => ({ "count": chunks * blocks, "packed": true })), ...(bias ? [{ "count": N, "dtype": node.inputs[2].dtype }] : [])],
            "count": products * M * N,
            "body": [
                `${at} n = ${adding.mod("i", N)};`,
                `${at} m = ${adding.mod(adding.div("i", N), M)};`,
                `${at} p = ${adding.div("i", M * N)};`,
                `${at} mb = ${adding.div("m", 4)};`,
                `${at} nb = ${adding.div("n", 4)};`,
                adding.code`${at} j = m - mb * ${4};`,
                adding.code`${at} q = n - nb * ${4};`,
                adding.code`${at} block = (p * ${rowBlocks} + mb) * ${columnBlocks} + nb;`,
                "vec4 sums = vec4(0.0);",
                `${adding.loop("k", chunks)} {`,
                adding.code`    ${at} t = k * ${blocks} + block;`,
                adding.code`    sums += j == ${0} ? input0_at4(t) : j == ${1} ? input1_at4(t) : j == ${2} ? input2_at4(t) : input3_at4(t);`,
                "}",
                adding.code`float sum = q == ${0} ? sums.x : q == ${1} ? sums.y : q == ${2} ? sums.z : sums.w;`,
                ...total.end
            ],
            "results": [total.result]
        }),
        "inputs": ["scratch1", "scratch2", "scratch3", "scratch4", ...(bias ? [2] : [])],
        "output": "result"
    };
    const partial = { "count": chunks * blocks, "packed": true };
    return { "passes": [passes[0], sums, add], "scratch": [{ "count": texels, "packed": true }, partial, partial, partial, partial] };
}
