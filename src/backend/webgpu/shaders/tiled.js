// A tiled matrix product whose operands are read through index functions: matmul (matmul.js),
// with dense and quantizedMatmul, and the convolutions written as products of an image unfolded
// into rows (implicit GEMM, conv-tiled.js).

import { ZERO } from "../wgsl/index.js";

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

// The tiles of an M x N product with blocks of rows x columns.
export function tileCount(M, N, { rows, columns }) {
    return Math.ceil(M / (TILE * rows)) * Math.ceil(N / (TILE * columns));
}

// The blocks an M x N product can take, { rows, columns }, largest first: each halves the larger
// side of the one before, down to single results. Where the device allows blocks of 8 a side
// (`largest`: the "vulkan" backend's, whose workgroup memory holds tiles of 128) and both sides
// are long, 8 x 8 comes first, then 4 x 4: a block of 4 x 8 is not of vec4s (tiledProduct()).
export function blockSizes(M, N, largest = 4) {
    const sizes = [{ "rows": blocking(M), "columns": blocking(N) }];
    for (let last = sizes[0]; last.rows > 1 || last.columns > 1; last = sizes.at(-1)) {
        sizes.push(last.rows >= last.columns && last.rows > 1 ? { ...last, "rows": last.rows / 2 } : { ...last, "columns": last.columns / 2 });
    }
    return largest >= 8 && M >= 128 && N >= 128 ? [{ "rows": 8, "columns": 8 }, ...sizes] : sizes;
}

// A block of 8 x 8 asks for two workgroups a multiprocessor, which "cuda" tells ptxas (in 128
// registers, where it took 130 and one fitted): GPT-2's float32 products of such blocks took 8 to
// 12% less time; "vulkan" and "webgpu" have no say, and asked of every kernel it made the products
// of 4 x 4 and the split ones 7 to 19% slower (docs/plans/2026-12-21-float32-products-and-attention.md, step 2).
const OCCUPANCY = 2;

// From this many terms a product's sums are long enough that blocks of 8 x 8 pay with as few tiles
// as blocks of 4 x 4 (see blockingOf()).
const LONG_SUM = 2048;

/**
 * The block of results each invocation of an M x N product computes, { rows, columns }: the
 * largest that makes `workgroups` workgroups (the device's parallelWorkgroups) of a product of
 * `layers` layers (a batch of products), or single results. Larger blocks use every loaded value
 * more often; more workgroups keep more of a GPU busy, which wins for a small product. `K`: the
 * terms of each sum.
 */
export function blockingOf(M, N, layers, workgroups, largest = 4, K = 0) {
    const sizes = blockSizes(M, N, largest);
    // A block of 8 x 8 holds a workgroup to its multiprocessor longer (one fits it: 130 registers
    // on "cuda"), and starts and stores more for each tile: over sums shorter than LONG_SUM it pays
    // only with four times the workgroups (a product of 4096 x 768 x 3072 4% faster, of
    // 4096 x 768 x 768 15% slower; ResNet-50's convolutions, sums of 64 to 4,608 terms, 2 to 5%
    // slower with as many as 4 x 4 needs). Over longer ones it pays with as many: GPT-2's weights'
    // gradients, sums of 4,096 terms into 768 x 3,072, took 18% less time on "vulkan" and "cuda"
    // (2026-12-21, docs/plans/2026-12-21-float32-products-and-attention.md, step 2).
    const enough = (blocks) => tileCount(M, N, blocks) * layers >= workgroups * (blocks.rows === 8 && K < LONG_SUM ? 4 : 1);
    return sizes.find(enough) ?? sizes.at(-1);
}

/**
 * The WGSL of a tiled product C[m, n] = sum over k of A[m, k] * B[k, n], after the buffers that
 * the caller declares. Each workgroup computes a tile of C of (TILE * rows) x (TILE * columns),
 * each invocation rows x columns of its elements, which it keeps in registers: for each step of
 * TILE along k, the workgroup loads a tile of A and of B into workgroup memory, and every value
 * read from there is used `rows` or `columns` times. Loads are arranged so that neighbouring
 * invocations read neighbouring memory.
 * - M, N, K:          the sizes
 * - type:             the WGSL type the product is calculated in
 * - loadA, loadB:     the body of `fn loadA(p: u32, m: u32, k: u32) -> type` and of
 *                     `fn loadB(p: u32, k: u32, n: u32) -> type` (lines), called only inside the
 *                     matrices; `p` is the product, of `products`
 * - rowA:             optional, the body of `fn rowA(p: u32, m: u32) -> vec4<i32>`: what loadA
 *                     needs of row m, worked out once a tile rather than at every step along its
 *                     sum; loadA is then `fn loadA(p: u32, row: vec4<i32>, k: u32) -> type`
 * - aAlongK, bAlongN: whether consecutive k of A (consecutive n of B) are next to each other in
 *                     memory; otherwise consecutive m of A (k of B) are, and are loaded so
 * - products:         several products of the same sizes (a batch of matrices); default 1
 * - chunks, chunk:    k is cut into this many chunks of `chunk` (a multiple of TILE), which run
 *                     side by side; the store then writes each chunk's part (`part`)
 * - blocks:           { rows, columns } of each invocation; default blockingOf()
 * - store:            the lines that store `sum`, element (m, n) of product `p` (and `part`)
 * - maxWorkgroups, parallelWorkgroups: the device's (see Shader)
 * Returns { lines, workgroups, occupancy }: with blocks of 8 x 8, the workgroups a multiprocessor
 * should fit (OCCUPANCY), else null.
 */
export function tiledProduct({ M, N, K, type, loadA, loadB, rowA, aAlongK, bAlongN, products = 1, chunks = 1, chunk = K, store, maxWorkgroups, parallelWorkgroups, largestBlock = 4, blocks = blockingOf(M, N, products * chunks, parallelWorkgroups, largestBlock, chunk) }) {
    const zero = ZERO[type];
    const { rows, columns } = blocks;
    // Blocks of 4 x 4 or 8 x 8: each invocation's rows and columns are neighbours, held in workgroup
    // memory as vec4s, so that a step reads a vec4 of A and one of B for 16 multiply-adds, not 8
    // values (the inference-speed plan, step 4); of 8 x 8, two of each for 64.
    const vec = rows === columns && (rows === 4 || rows === 8);
    const vecs = rows / 4;
    const [tileM, tileN] = [TILE * rows, TILE * columns];
    const mTiles = Math.ceil(M / tileM);
    const nTiles = Math.ceil(N / tileN);
    const layers = products * chunks;
    const grid = [nTiles, mTiles, layers].map((count) => Math.max(1, Math.min(count, maxWorkgroups)));
    const indices = (count) => Array.from({ "length": count }, (_, index) => index);

    // Each step loads tileM x TILE values of A and TILE x tileN of B: `rows` and `columns` per
    // invocation. Element e of a tile is (m, k) or (k, n), with the dimension that is contiguous
    // in memory varying fastest. Workgroup memory holds [k][m] and [k][n], one longer than a tile
    // row so that a column is not read from one memory bank.
    // Element `invocation + offset` of a tile as its index along a dimension of `size` and across
    // it, [e / size, e % size], written without the offset where size divides it (it does: sizes
    // are 16 to 128, offsets multiples of 256), so that an invocation's loads share what they
    // compute from the index along: a compiler that does not see (e + 256) % 64 as e % 64 (ptxas)
    // took ResNet-50's kernel gradients apart again for each.
    const split = (offset, size) => (offset % size === 0 ? [`invocation / ${size}u + ${offset / size}u`, `invocation % ${size}u`] : [`(invocation + ${offset}u) / ${size}u`, `(invocation + ${offset}u) % ${size}u`]);
    // Along k (aAlongK), an invocation loads A at one k a step; across it, at `rows` of them, but
    // with rowA at one, its rows TILE apart, so that what loadA works out of k (a convolution's
    // position in the image, by divisions) is worked out once a step rather than once a row.
    const tileOfA = (r) => {
        if (aAlongK) {
            return split(r * TILE * TILE, TILE);
        }
        return rowA === undefined ? split(r * TILE * TILE, tileM).reverse() : [`invocation % ${TILE}u + ${r * TILE}u`, `invocation / ${TILE}u`];
    };
    // With rowA, the rows of A an invocation loads, each worked out once a tile (rowA0, ...).
    const rowsOfA = rowA === undefined ? [] : [...new Set(indices(rows).map((r) => tileOfA(r)[0]))];
    // What a load or a store checks: nothing where the tiles end where every dimension ends (no
    // tile passes M or N; no step of TILE passes the end of a chunk, multiples of TILE, where K is
    // one), as the shapes of most networks have it, and otherwise each its bounds. Without the
    // checks, and the choices of a value that they ask for, ResNet-50's convolutions took 8% less
    // time on "vulkan" and 6% on "cuda", GPT-2's float32 products 2% and 5%; checked along the
    // dimensions that need it alone, GPT-2's products of its vocabulary (N = 50,257) took 15%
    // longer on "vulkan" (tests/bench/large/large-products.mjs).
    const whole = M % tileM === 0 && N % tileN === 0 && K % TILE === 0 && chunk % TILE === 0;
    const mCheck = whole ? [] : [`m < ${M}u`];
    const nCheck = whole ? [] : [`n < ${N}u`];
    const kCheck = whole ? [] : ["k < kEnd"];
    const checked = (checks, value) => (checks.length === 0 ? [`    let value = ${value};`] : [`    var value = ${zero};`, `    if (${checks.join(" && ")}) {`, `        value = ${value};`, "    }"]);
    const loads = [
        ...indices(rows).flatMap((r) => {
            const [m, k] = tileOfA(r);
            return [
                "{",
                `    let mLocal = ${m};`,
                `    let kLocal = ${k};`,
                `    let m = mTile * ${tileM}u + mLocal;`,
                "    let k = start + kLocal;",
                ...checked([...mCheck, ...kCheck], rowA === undefined ? "loadA(p, m, k)" : `loadA(p, rowA${rowsOfA.indexOf(m)}, k)`),
                vec ? "    tileA[kLocal][mLocal / 4u][mLocal % 4u] = value;" : "    tileA[kLocal][mLocal] = value;",
                "}"
            ];
        }),
        ...indices(columns).flatMap((c) => {
            const [k, n] = bAlongN ? split(c * TILE * TILE, tileN) : split(c * TILE * TILE, TILE).reverse();
            return [
                "{",
                `    let kLocal = ${k};`,
                `    let nLocal = ${n};`,
                "    let k = start + kLocal;",
                `    let n = nTile * ${tileN}u + nLocal;`,
                ...checked([...kCheck, ...nCheck], "loadB(p, k, n)"),
                vec ? "    tileB[kLocal][nLocal / 4u][nLocal % 4u] = value;" : "    tileB[kLocal][nLocal] = value;",
                "}"
            ];
        })
    ];
    // The invocation's results: rows local.y + TILE * i, columns local.x + TILE * j, so that
    // neighbouring invocations read neighbouring values of B and store neighbouring results.
    // With vec4s, the rows of vec4 local.y + TILE v (and the columns of vec4 local.x + TILE v), so
    // that neighbouring invocations read neighbouring vec4s; summed in a vec4 for each row and
    // vec4 of columns.
    const cells = indices(rows).flatMap((i) => indices(columns).map((j) => [i, j]));
    // Floats multiply and add in one step, fma(): a compiler that keeps every float operation as
    // written (the "vulkan" backend's asks for that) would not fuse them.
    const float = type === "f32" || type === "f64";
    const multiplyAdd = (sum, a, b, vector) => (float ? `${sum} = fma(${a}, ${vector ? `vec4<${type}>(${b})` : b}, ${sum});` : `${sum} += ${a} * ${b};`);
    const multiply = vec ? [
        ...indices(vecs).map((v) => `let a${v} = tileA[kk][local.y + ${v * TILE}u];`),
        ...indices(vecs).map((v) => `let b${v} = tileB[kk][local.x + ${v * TILE}u];`),
        ...indices(rows).flatMap((i) => indices(vecs).map((v) => multiplyAdd(`sum${i}_${v}`, `b${v}`, `a${Math.floor(i / 4)}[${i % 4}]`, true)))
    ] : [
        ...indices(rows).map((i) => `let a${i} = tileA[kk][local.y + ${i * TILE}u];`),
        ...indices(columns).map((j) => `let b${j} = tileB[kk][local.x + ${j * TILE}u];`),
        ...cells.map(([i, j]) => multiplyAdd(`sum${i}_${j}`, `a${i}`, `b${j}`, false))
    ];
    const storeChecks = [...mCheck, ...nCheck];
    const stores = cells.flatMap(([i, j]) => {
        const lines = [vec ? `let sum = sum${i}_${Math.floor(j / 4)}[${j % 4}];` : `let sum = sum${i}_${j};`, ...store];
        return [
            "{",
            vec ? `    let m = mTile * ${tileM}u + (local.y + ${Math.floor(i / 4) * TILE}u) * 4u + ${i % 4}u;` : `    let m = mTile * ${tileM}u + local.y + ${i * TILE}u;`,
            vec ? `    let n = nTile * ${tileN}u + (local.x + ${Math.floor(j / 4) * TILE}u) * 4u + ${j % 4}u;` : `    let n = nTile * ${tileN}u + local.x + ${j * TILE}u;`,
            ...(storeChecks.length === 0 ? lines.map((line) => `    ${line}`) : [`    if (${storeChecks.join(" && ")}) {`, ...lines.map((line) => `        ${line}`), "    }"]),
            "}"
        ];
    });
    const indent = (lines, depth) => lines.map((line) => `${"    ".repeat(depth)}${line}`);
    return {
        "lines": [
            ...(rowA === undefined ? [] : ["fn rowA(p: u32, m: u32) -> vec4<i32> {", ...indent(rowA, 1), "}", ""]),
            `fn loadA(p: u32, ${rowA === undefined ? "m: u32" : "row: vec4<i32>"}, k: u32) -> ${type} {`,
            ...indent(loadA, 1),
            "}",
            "",
            `fn loadB(p: u32, k: u32, n: u32) -> ${type} {`,
            ...indent(loadB, 1),
            "}",
            "",
            vec ? `var<workgroup> tileA: array<array<vec4<${type}>, ${tileM / 4 + 1}>, ${TILE}>;` : `var<workgroup> tileA: array<array<${type}, ${tileM + 1}>, ${TILE}>;`,
            vec ? `var<workgroup> tileB: array<array<vec4<${type}>, ${tileN / 4 + 1}>, ${TILE}>;` : `var<workgroup> tileB: array<array<${type}, ${tileN + 1}>, ${TILE}>;`,
            "",
            `@compute @workgroup_size(${TILE}, ${TILE})`,
            "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
            `    let invocation = local.y * ${TILE}u + local.x;`,
            `    for (var layer = group.z; layer < ${layers}u; layer += ${grid[2]}u) {`,
            `        let p = layer / ${chunks}u;`,
            `        let part = layer % ${chunks}u;`,
            `        let kBegin = part * ${chunk}u;`,
            `        let kEnd = min(kBegin + ${chunk}u, ${K}u);`,
            `        for (var mTile = group.y; mTile < ${mTiles}u; mTile += ${grid[1]}u) {`,
            ...rowsOfA.map((m, index) => `            let rowA${index} = rowA(p, mTile * ${tileM}u + ${m});`),
            `            for (var nTile = group.x; nTile < ${nTiles}u; nTile += ${grid[0]}u) {`,
            ...indent(vec ? indices(rows).flatMap((i) => indices(vecs).map((v) => `var sum${i}_${v} = vec4<${type}>();`)) : cells.map(([i, j]) => `var sum${i}_${j} = ${zero};`), 4),
            `                for (var start = kBegin; start < kEnd; start += ${TILE}u) {`,
            ...indent(loads, 5),
            "                    workgroupBarrier();",
            `                    for (var kk = 0u; kk < ${TILE}u; kk++) {`,
            ...indent(multiply, 6),
            "                    }",
            "                    workgroupBarrier();",
            "                }",
            ...indent(stores, 4),
            "            }",
            "        }",
            "    }",
            "}"
        ],
        "workgroups": grid,
        "occupancy": rows === 8 ? OCCUPANCY : null
    };
}
