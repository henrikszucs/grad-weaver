// The order in which a tiled product's workgroups (tiled.js) take its tiles: in bands of BAND rows
// of tiles where the product has more than BANDED_TILES tiles of columns, each band's tiles taken a
// row after another down a column, then the next column, so that the workgroups that run at the
// same time read a few tiles of A and of B, which stay in the GPU's cache, rather than one tile of A
// and as many of B as there are workgroups, which stream from memory (as CUTLASS's swizzles and
// Triton's grouped order have it; docs/plans/done/2026-12-26-desktop-gaps-left.md, Part 1).

// Past this many tiles of columns, B's tiles stream from memory in the grid's own order: GPT-2's
// vocabulary's product ([4096, 768] by its weights of [50,257, 768], 393 tiles of 128 columns) took
// 17.5 ms on "vulkan" and 16.5 on "cuda" in it, in bands of 8 rows 17.1 and 15.6, and in bands and
// two stages (tiled-stages.js) 15.8 and 15.5, where two stages without bands took 20.3 and 22.6;
// its weights' gradient (393 tiles of columns, 6 of rows) 14.7 and 14.5, in bands 14.4 and 14.1.
// Bands hurt where the columns' tiles are few and A's tiles long: the product of the vocabulary's
// gradient by its weights ([4096, 50,257] by [50,257, 768], 12 tiles of columns) took 29.9 ms where
// it takes 21.9 on "vulkan", and 22.7 where it takes 18.0 on "cuda".
const BANDED_TILES = 64;

// The rows of tiles of a band: in bands of 4 and of 16 rows the vocabulary's products took within 1%
// of their time in bands of 8, in bands of 32 up to 2% longer.
const BAND = 8;

/**
 * Whether a product of mTiles x nTiles tiles takes them in bands: where its tiles of columns are
 * more than BANDED_TILES, its rows of tiles more than one, and its grid ([across, down, ...]) holds
 * each tile once.
 */
export function banded(mTiles, nTiles, grid) {
    return nTiles > BANDED_TILES && mTiles > 1 && grid[0] === nTiles && grid[1] === mTiles;
}

/**
 * The lines that work out a workgroup's tile in bands, `bandM` and `bandN`, from its place in the
 * grid (`group`): its index in the order the grid's workgroups start in (along x first), the band
 * that index falls in (the last band may hold fewer rows), and its place in the band, down each
 * column of the band's tiles in turn.
 */
export function bandLines(mTiles, nTiles) {
    return [
        `let id = group.y * ${nTiles}u + group.x;`,
        `let first = id / ${BAND * nTiles}u * ${BAND}u;`,
        `let height = min(${mTiles}u - first, ${BAND}u);`,
        `let within = id % ${BAND * nTiles}u;`,
        "let bandM = first + within % height;",
        "let bandN = within / height;"
    ];
}
