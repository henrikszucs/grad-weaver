// The blocks of results that each invocation of a tiled product computes (tiled.js): which an
// M x N product can take, and which it takes on a device.

import { stagesOf } from "./tiled-stages.js";

// A workgroup is TILE x TILE invocations, and steps along the sum TILE at a time.
export const TILE = 16;

// How many results of a dimension one invocation computes at most (register blocking): 4 for
// long dimensions, fewer for short ones.
function blocking(size) {
    if (size >= 64) {
        return 4;
    }
    return size >= 32 ? 2 : 1;
}

// The tiles of an M x N product with blocks of rows x columns, in workgroups of TILE x TILE or of
// the blocks' shape, [across, down] (tiled.js).
export function tileCount(M, N, { rows, columns, shape = [TILE, TILE] }) {
    return Math.ceil(M / (shape[1] * rows)) * Math.ceil(N / (shape[0] * columns));
}

// A product of FEW_COLUMNS or fewer columns (but more than half as many), of at least FEW_ROWS rows,
// takes blocks of 4 x 4 in workgroups of 8 x 32 invocations: tiles of 128 x 32, whose blocks hold
// vec4s, where TILE x TILE invocations make blocks of 4 x 2 that hold none (the U-Net's 3 x 3
// convolutions of 32 filters on images of 128 x 128 ran at 5 to 6 TFLOPS on "cuda", its others at
// 13 to 18; docs/plans/done/2026-12-26-desktop-gaps-left.md, Part 2).
const FEW_COLUMNS = 32;
const FEW_ROWS = 128;
const FEW_SHAPE = [8, 32];

// A block of 8 rows or columns is taken only where its tiles of 128 hold at most this much more of
// padding than tiles of 64 (blocks of 4 x 4) would: DeiT-tiny's outputs of 192 columns, two
// tiles of 128 each, took 0.170 ms a product in blocks of 8 x 8, 0.117 in 8 x 4, and its
// weights' gradients of 192 rows 12% less time in 4 x 4 than in 8 x 4 ("vulkan", 2026-12-27).
const WASTE = 0.05;

// The blocks an M x N product can take, { rows, columns }, largest first: each halves the larger
// side of the one before, down to single results. Where the device allows blocks of 8 a side
// (`largest`: the "vulkan" backend's, whose workgroup memory holds tiles of 128), 8 x 8 comes
// first where both sides are long, then 8 x 4 where M is, then 4 x 4: a block of vec4s
// (tiledProduct()), each side a multiple of 4; but not a block of 8 whose tiles pad more (WASTE).
export function blockSizes(M, N, largest = 4) {
    const sizes = [{ "rows": blocking(M), "columns": blocking(N) }];
    for (let last = sizes[0]; last.rows > 1 || last.columns > 1; last = sizes.at(-1)) {
        sizes.push(last.rows >= last.columns && last.rows > 1 ? { ...last, "rows": last.rows / 2 } : { ...last, "columns": last.columns / 2 });
    }
    // The results of the tiles of blocks of rows x columns, padding included.
    const padded = (rows, columns) => Math.ceil(M / (TILE * rows)) * TILE * rows * Math.ceil(N / (TILE * columns)) * TILE * columns;
    const fits = (rows, columns) => padded(rows, columns) <= padded(4, 4) * (1 + WASTE);
    const large = largest >= 8 && M >= 128 && N >= 64
        ? [...(N >= 128 && fits(8, 8) ? [{ "rows": 8, "columns": 8 }] : []), ...(fits(8, 4) ? [{ "rows": 8, "columns": 4 }] : [])]
        : [];
    const few = N > FEW_COLUMNS / 2 && N <= FEW_COLUMNS && M >= FEW_ROWS ? [{ "rows": 4, "columns": 4, "shape": FEW_SHAPE }] : [];
    return [...large, ...few, ...sizes];
}

// From this many terms a product's sums are long enough that blocks of 8 rows pay with as few
// tiles as blocks of 4 x 4 (see blockingOf()); those that sum in two stages (stagesOf(): 8 x 8)
// from STAGED_LONG_SUM.
const LONG_SUM = 2048;
const STAGED_LONG_SUM = 128;

/**
 * The block of results each invocation of an M x N product computes, { rows, columns }: the
 * largest that makes `workgroups` workgroups (the device's parallelWorkgroups) of a product of
 * `layers` layers (a batch of products), or single results. Larger blocks use every loaded value
 * more often; more workgroups keep more of a GPU busy, which wins for a small product. `K`: the
 * terms of each sum. `smallWorkgroups`: the workgroups that blocks of 4 x 4 make, where a device
 * has fewer (its smallBlockWorkgroups): default `workgroups`.
 */
export function blockingOf(M, N, layers, workgroups, largest = 4, K = 0, smallWorkgroups = workgroups) {
    const sizes = blockSizes(M, N, largest);
    // A block of 8 rows holds a workgroup to its multiprocessor longer, and starts and stores more
    // for each tile: in one stage, over sums shorter than LONG_SUM, it pays only with four times
    // the workgroups (a product of 4096 x 768 x 3072 4% faster in 8 x 8, of 4096 x 768 x 768 15%
    // slower; ResNet-50's convolutions, sums of 64 to 4,608 terms, 2 to 5% slower with as many as
    // 4 x 4 needs). Over longer ones it pays with as many: GPT-2's weights' gradients, sums of
    // 4,096 terms into 768 x 3,072, took 18% less time on "vulkan" and "cuda" (2026-12-21,
    // docs/plans/done/2026-12-21-float32-products-and-attention.md, step 2). In two stages, which
    // pass a step's loads beside the sums before them, a block of 8 x 8 pays with as many from sums
    // of STAGED_LONG_SUM terms: the U-Net's and DDPM's products of 16,384 x 128 took 5 to 21% less
    // time in 8 x 8 than in 8 x 4, of 4,096 x 256 21 to 28% less than in 4 x 4,
    // ConvNeXt-Tiny's of 3,136 x 768 x 1,536 30% less, ResNet-50's 3% more; over shorter sums, a
    // few steps of 8, the stages' start and end cost more than they save (ResNet-50's classifier's
    // weights' gradient, 2,048 x 1,000 x 16, 17% slower on "vulkan"; EfficientNet-B0's
    // 1,280 x 1,000 x 64 12%) (2026-12-27, docs/plans/done/2026-12-26-desktop-gaps-left.md, Part 1).
    // A block smaller than 4 x 4 holds no vec4s: on "webgpu" a product of 2,048 x 256 x 256 took
    // three times as long in blocks of 2 x 4 for 256 workgroups as in 4 x 4 for 128, so its blocks
    // of 4 x 4 make as few as 64 (docs/plans/done/2026-12-22-webgpu-speed.md, step 4).
    const vectors = (blocks) => blocks.rows === 4 && blocks.columns === 4;
    const long = (blocks) => K >= (stagesOf(blocks.rows, blocks.columns) === 2 ? STAGED_LONG_SUM : LONG_SUM);
    const enough = (blocks) => tileCount(M, N, blocks) * layers >= (blocks.rows === 8 ? workgroups * (long(blocks) ? 1 : 4) : vectors(blocks) ? smallWorkgroups : workgroups);
    return sizes.find(enough) ?? sizes.at(-1);
}
