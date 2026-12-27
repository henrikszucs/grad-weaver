// The steps of a tiled product (tiled.js) in two stages of workgroup memory, for blocks of 8 x 8:
// each invocation loads its share of the next step's tiles into registers while the workgroup sums
// this step's from the other stage, and stores them after, so that a step takes one barrier where
// one stage takes two, and the loads' time passes beside the sums (as the matrix units' template,
// vulkan/kernels/matrix-template.js, and CUTLASS's kernels of single multiply-adds have it;
// docs/plans/2026-12-26-desktop-gaps-left.md, Part 1).

// A step of two stages takes this many terms of the sums.
export const STAGED_STEP = 8;

// Past this many tiles of columns, a B read along its sums (the terms of a column next to each other
// in memory) streams from memory, each of its tiles read by a workgroup of its own: a step of 8
// reads 32 bytes of each of a tile's rows, and in two stages GPT-2's vocabulary's product, of 393
// such tiles, took 20.3 ms on "vulkan" where one stage took 17.5, and 22.6 on "cuda" where it took
// 16.5 (stored as [768, 50,257] and read along its rows, 14.6 and 15.8 where one stage took 17.3
// and 22.8; docs/plans/2026-12-26-desktop-gaps-left.md, Part 1).
const STREAMED_TILES = 64;

/**
 * The stages of a tiled product of blocks of rows x columns: 2 for blocks of 8 x 8, but where B is
 * read along its sums (not `bAlongN`) over more than STREAMED_TILES tiles of columns (`nTiles`);
 * else 1. Blocks of 8 x 4 took 2 to 5% longer in two stages (GPT-2's products of 768 x 768), and
 * twice as long over sums of 50,257 terms read along them.
 */
export function stagesOf(rows, columns, bAlongN, nTiles) {
    return rows === 8 && columns === 8 && (bAlongN || nTiles <= STREAMED_TILES) ? 2 : 1;
}

/**
 * The lines of a tile's steps in two stages, inside tiledProduct()'s loop over tiles (where `p`,
 * `mTile`, `nTile`, `kBegin`, `kEnd` and the rows of A are defined): the first step's tiles stored
 * into stage 0 (rows 0 to STAGED_STEP - 1 of tileA and tileB); then at each step the next step's
 * loads into registers (nextA0, ..., nextB0, ...), this step's sums from its stage (rows `stage`
 * on), those registers stored into the other stage, and one barrier, after which every invocation
 * has read this stage, which the step after next stores into, and has stored the next. The last
 * step loads its own tiles again, which no step reads, rather than nothing past the sum's end: a
 * loop without branches, so that ptxas keeps the loads ahead of the sums (predicated ones it moved
 * down to their stores, past the 512 multiply-adds of a block of 8 x 8).
 * - multiply:         the lines of one row's sums, which read row `stage + kk` of the tiles
 * - type, zero, vec:  the product's type, its zero, and whether the tiles hold vec4s
 * - roundsA, roundsB: the values of A and of B an invocation loads a step
 * - tileOfA, tileOfB: the place in a step's tile of an invocation's r-th value, [m, k] and [k, n]
 * - tileM, tileN:     a tile's rows and columns
 * - loadOfA:          the expression of A's element (m, k), given its place along m in the tile
 * - mCheck, nCheck, kCheck: what a load checks of its m, n and k (nothing where tiles end where
 *                     the dimensions do)
 */
export function stagedSteps({ multiply, type, zero, vec, roundsA, roundsB, tileOfA, tileOfB, tileM, tileN, loadOfA, mCheck, nCheck, kCheck }) {
    const indices = (count) => Array.from({ "length": count }, (_, index) => index);
    const indent = (lines, depth = 1) => lines.map((line) => `${"    ".repeat(depth)}${line}`);
    const into = (name, checks, value) => (checks.length === 0 ? [`    ${name} = ${value};`] : [`    ${name} = ${zero};`, `    if (${checks.join(" && ")}) {`, `        ${name} = ${value};`, "    }"]);
    // The loads of the step at `from` into registers, and their stores into the stage whose first
    // row is `first`.
    const fetch = (from) => [
        ...indices(roundsA).flatMap((r) => {
            const [m, k] = tileOfA(r);
            return ["{", `    let m = mTile * ${tileM}u + ${m};`, `    let k = ${from} + ${k};`, ...into(`nextA${r}`, [...mCheck, ...kCheck], loadOfA(m)), "}"];
        }),
        ...indices(roundsB).flatMap((c) => {
            const [k, n] = tileOfB(c);
            return ["{", `    let k = ${from} + ${k};`, `    let n = nTile * ${tileN}u + ${n};`, ...into(`nextB${c}`, [...kCheck, ...nCheck], "loadB(p, k, n)"), "}"];
        })
    ];
    const put = (first) => [
        ...indices(roundsA).map((r) => {
            const [m, k] = tileOfA(r);
            return vec ? `tileA[${first} + ${k}][(${m}) / 4u][(${m}) % 4u] = nextA${r};` : `tileA[${first} + ${k}][${m}] = nextA${r};`;
        }),
        ...indices(roundsB).map((c) => {
            const [k, n] = tileOfB(c);
            return vec ? `tileB[${first} + ${k}][(${n}) / 4u][(${n}) % 4u] = nextB${c};` : `tileB[${first} + ${k}][${n}] = nextB${c};`;
        })
    ];
    return [
        ...indices(roundsA).map((r) => `var nextA${r}: ${type};`),
        ...indices(roundsB).map((c) => `var nextB${c}: ${type};`),
        "if (kBegin < kEnd) {",
        ...indent(fetch("kBegin")),
        ...indent(put("0u")),
        "}",
        "workgroupBarrier();",
        "var stage = 0u;",
        `for (var start = kBegin; start < kEnd; start += ${STAGED_STEP}u) {`,
        `    let following = start + ${STAGED_STEP}u;`,
        "    let ahead = select(start, following, following < kEnd);",
        ...indent(fetch("ahead")),
        // Each row of the stage written out: ptxas kept a loop of them as one, its reads of
        // workgroup memory before every row's sums.
        ...indices(STAGED_STEP).flatMap((kk) => indent(["{", `    let kk = ${kk}u;`, ...indent(multiply), "}"])),
        ...indent(put(`${STAGED_STEP}u - stage`)),
        "    workgroupBarrier();",
        `    stage = ${STAGED_STEP}u - stage;`,
        "}"
    ];
}
