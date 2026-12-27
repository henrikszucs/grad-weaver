// A tiled matrix product whose operands are read through index functions: matmul (matmul.js),
// with dense and quantizedMatmul, and the convolutions written as products of an image unfolded
// into rows (implicit GEMM, conv-tiled.js).

import { ZERO } from "../wgsl/index.js";
import { blockingOf, TILE } from "./blocks.js";
import { bandLines, banded } from "./tiled-order.js";
import { STAGED_STEP, stagedSteps, stagesOf } from "./tiled-stages.js";

// A block of 8 x 8 asks for two workgroups a multiprocessor, which "cuda" tells ptxas (in 128
// registers, where it took 130 and one fitted): GPT-2's float32 products of such blocks took 8 to
// 12% less time; "vulkan" and "webgpu" have no say, and asked of every kernel it made the products
// of 4 x 4 and the split ones 7 to 19% slower
// (docs/plans/done/2026-12-21-float32-products-and-attention.md, step 2).
const OCCUPANCY = 2;

/**
 * The WGSL of a tiled product C[m, n] = sum over k of A[m, k] * B[k, n], after the buffers that
 * the caller declares. A workgroup of across x down invocations (the blocks' `shape`, TILE x TILE
 * unless blocks.js gives another: across along n, down along m) computes a tile of C of
 * (down * rows) x (across * columns), each invocation rows x columns of its elements, which it
 * keeps in registers: for each step of TILE along k, the workgroup loads a tile of A and of B into
 * workgroup memory, and every value read from there is used `rows` or `columns` times. Loads are
 * arranged so that neighbouring invocations read neighbouring memory.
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
 * - blocks:           { rows, columns } of each invocation, and the workgroup's `shape` [across,
 *                     down] where it is not TILE x TILE; default blockingOf() (blocks.js)
 * - store:            the lines that store `sum`, element (m, n) of product `p` (and `part`)
 * - stages:           1, or 2: STAGED_STEP terms of the sums a step, in two stages of
 *                     workgroup memory (tiled-stages.js); default stagesOf()
 * - maxWorkgroups, parallelWorkgroups: the device's (see Shader)
 * - smallBlockWorkgroups: the workgroups blocks of 4 x 4 make (blockingOf()), where the device
 *                     has fewer than its parallelWorkgroups
 * Returns { lines, workgroups, occupancy }: with blocks of 8 x 8, the workgroups a multiprocessor
 * should fit (OCCUPANCY), else null.
 */
export function tiledProduct({ M, N, K, type, loadA, loadB, rowA, aAlongK, bAlongN, products = 1, chunks = 1, chunk = K, store, maxWorkgroups, parallelWorkgroups, smallBlockWorkgroups = parallelWorkgroups, largestBlock = 4, blocks = blockingOf(M, N, products * chunks, parallelWorkgroups, largestBlock, chunk, smallBlockWorkgroups), stages }) {
    const zero = ZERO[type];
    const { rows, columns, shape = [TILE, TILE] } = blocks;
    const [across, down] = shape;
    const invocations = across * down;
    // Blocks of 4 or 8 a side (blocks.js): each invocation's rows and columns are neighbours, held
    // in workgroup memory as vec4s, so that a step reads a vec4 of A and one of B for 16
    // multiply-adds, not 8 values (the inference-speed plan, step 4); of 8 x 8, two of each for 64,
    // and of 8 x 4, two of A and one of B for 32.
    const vec = rows % 4 === 0 && columns % 4 === 0;
    const [vecsA, vecsB] = [rows / 4, columns / 4];
    const [tileM, tileN] = [down * rows, across * columns];
    const mTiles = Math.ceil(M / tileM);
    const nTiles = Math.ceil(N / tileN);
    const staged = stages ?? stagesOf(rows, columns);
    // The terms of the sums a step takes.
    const step = staged === 2 ? STAGED_STEP : TILE;
    const layers = products * chunks;
    const grid = [nTiles, mTiles, layers].map((count) => Math.max(1, Math.min(count, maxWorkgroups)));
    // The workgroups take the tiles in bands of rows where the columns' tiles are many (tiled-order.js).
    const bands = banded(mTiles, nTiles, grid);
    const indices = (count) => Array.from({ "length": count }, (_, index) => index);

    // Each step loads tileM x step values of A and step x tileN of B: `rows` and `columns` per
    // invocation in a workgroup of TILE x TILE, roundsA and roundsB in one of another shape.
    // Element e of a tile is (m, k) or (k, n), with the dimension that is contiguous in memory
    // varying fastest. Workgroup memory holds [k][m] and [k][n], one longer than a tile row so that
    // a column is not read from one memory bank.
    const roundsA = tileM * step / invocations;
    const roundsB = step * tileN / invocations;
    // Element `invocation + offset` of a tile as its index along a dimension of `size` and across
    // it, [e / size, e % size], written without the offset where size divides it (it does: sizes
    // are 8 to 256, offsets multiples of 256), so that an invocation's loads share what they
    // compute from the index along: a compiler that does not see (e + 256) % 64 as e % 64 (ptxas)
    // took ResNet-50's kernel gradients apart again for each.
    const split = (offset, size) => (offset % size === 0 ? [`invocation / ${size}u + ${offset / size}u`, `invocation % ${size}u`] : [`(invocation + ${offset}u) / ${size}u`, `(invocation + ${offset}u) % ${size}u`]);
    // Along k (aAlongK), an invocation loads A at one k a step; across it, at roundsA of them, but
    // with rowA at one, its rows `invocations / TILE` apart, so that what loadA works out of k (a
    // convolution's position in the image, by divisions) is worked out once a step rather than
    // once a row.
    const apart = invocations / step;
    const tileOfA = (r) => {
        if (aAlongK) {
            return split(r * invocations, step);
        }
        return rowA === undefined ? split(r * invocations, tileM).reverse() : [`invocation % ${apart}u + ${r * apart}u`, `invocation / ${apart}u`];
    };
    // With rowA, the rows of A an invocation loads, each worked out once a tile (rowA0, ...).
    const rowsOfA = rowA === undefined ? [] : [...new Set(indices(roundsA).map((r) => tileOfA(r)[0]))];
    // What a load or a store checks: each dimension only where tiles pass its end (M or N not a
    // multiple of a tile's; K or a chunk not of whole steps), which the shapes of most networks
    // never do. Without the checks, and the choices of a value that they ask for, ResNet-50's
    // convolutions took 8% less time on "vulkan" and 6% on "cuda", GPT-2's float32 products 2% and
    // 5% (tests/bench/large/large-products.mjs). Checked along every dimension wherever one needed
    // it, GPT-2's products of its vocabulary (N = 50,257) took 5% longer on "vulkan" and 2 to 6% on
    // "cuda" (2026-12-27; in one stage, before the two, checking N alone had made them slower).
    const mCheck = M % tileM === 0 ? [] : [`m < ${M}u`];
    const nCheck = N % tileN === 0 ? [] : [`n < ${N}u`];
    const kCheck = K % step === 0 && chunk % step === 0 ? [] : ["k < kEnd"];
    const checked = (checks, value) => (checks.length === 0 ? [`    let value = ${value};`] : [`    var value = ${zero};`, `    if (${checks.join(" && ")}) {`, `        value = ${value};`, "    }"]);
    const tileOfB = (c) => (bAlongN ? split(c * invocations, tileN) : split(c * invocations, step).reverse());
    const loadOfA = (m) => (rowA === undefined ? "loadA(p, m, k)" : `loadA(p, rowA${rowsOfA.indexOf(m)}, k)`);
    // A step's loads, which check k with `kChecks`.
    const loadsWith = (kChecks) => [
        ...indices(roundsA).flatMap((r) => {
            const [m, k] = tileOfA(r);
            return [
                "{",
                `    let mLocal = ${m};`,
                `    let kLocal = ${k};`,
                `    let m = mTile * ${tileM}u + mLocal;`,
                "    let k = start + kLocal;",
                ...checked([...mCheck, ...kChecks], loadOfA(m)),
                vec ? "    tileA[kLocal][mLocal / 4u][mLocal % 4u] = value;" : "    tileA[kLocal][mLocal] = value;",
                "}"
            ];
        }),
        ...indices(roundsB).flatMap((c) => {
            const [k, n] = tileOfB(c);
            return [
                "{",
                `    let kLocal = ${k};`,
                `    let nLocal = ${n};`,
                "    let k = start + kLocal;",
                `    let n = nTile * ${tileN}u + nLocal;`,
                ...checked([...kChecks, ...nCheck], "loadB(p, k, n)"),
                vec ? "    tileB[kLocal][nLocal / 4u][nLocal % 4u] = value;" : "    tileB[kLocal][nLocal] = value;",
                "}"
            ];
        })
    ];
    // The invocation's results: rows local.y + down * i, columns local.x + across * j, so that
    // neighbouring invocations read neighbouring values of B and store neighbouring results.
    // With vec4s, the rows of vec4 local.y + down v (and the columns of vec4 local.x + across v),
    // so that neighbouring invocations read neighbouring vec4s; summed in a vec4 for each row and
    // vec4 of columns.
    const cells = indices(rows).flatMap((i) => indices(columns).map((j) => [i, j]));
    // Floats multiply and add in one step, fma(): a compiler that keeps every float operation as
    // written (the "vulkan" backend's asks for that) would not fuse them.
    const float = type === "f32" || type === "f64";
    // The row of the tiles that a step's kk-th sums read: in two stages, of the stage being summed,
    // whose first row is `stage`.
    const row = staged === 2 ? "stage + kk" : "kk";
    const multiplyAdd = (sum, a, b, vector) => (float ? `${sum} = fma(${a}, ${vector ? `vec4<${type}>(${b})` : b}, ${sum});` : `${sum} += ${a} * ${b};`);
    const multiply = vec ? [
        ...indices(vecsA).map((v) => `let a${v} = tileA[${row}][local.y + ${v * down}u];`),
        ...indices(vecsB).map((v) => `let b${v} = tileB[${row}][local.x + ${v * across}u];`),
        ...indices(rows).flatMap((i) => indices(vecsB).map((v) => multiplyAdd(`sum${i}_${v}`, `b${v}`, `a${Math.floor(i / 4)}[${i % 4}]`, true)))
    ] : [
        ...indices(rows).map((i) => `let a${i} = tileA[${row}][local.y + ${i * down}u];`),
        ...indices(columns).map((j) => `let b${j} = tileB[${row}][local.x + ${j * across}u];`),
        ...cells.map(([i, j]) => multiplyAdd(`sum${i}_${j}`, `a${i}`, `b${j}`, false))
    ];
    const storeChecks = [...mCheck, ...nCheck];
    const stores = cells.flatMap(([i, j]) => {
        const lines = [vec ? `let sum = sum${i}_${Math.floor(j / 4)}[${j % 4}];` : `let sum = sum${i}_${j};`, ...store];
        return [
            "{",
            vec ? `    let m = mTile * ${tileM}u + (local.y + ${Math.floor(i / 4) * down}u) * 4u + ${i % 4}u;` : `    let m = mTile * ${tileM}u + local.y + ${i * down}u;`,
            vec ? `    let n = nTile * ${tileN}u + (local.x + ${Math.floor(j / 4) * across}u) * 4u + ${j % 4}u;` : `    let n = nTile * ${tileN}u + local.x + ${j * across}u;`,
            ...(storeChecks.length === 0 ? lines.map((line) => `    ${line}`) : [`    if (${storeChecks.join(" && ")}) {`, ...lines.map((line) => `        ${line}`), "    }"]),
            "}"
        ];
    });
    const indent = (lines, depth) => lines.map((line) => `${"    ".repeat(depth)}${line}`);
    // In one stage, a step's loads, a barrier, its sums and a barrier; where a sum ends within a
    // step, its whole steps load without checks of k and its last checks them: GPT-2's vocabulary's
    // gradient into the last layer's input, a split sum of 50,257 terms, took 11% less time on
    // "vulkan" than with every step checked (17.5 ms where it took 19.7; 15.7 of 50,176 terms,
    // which check nothing), the same on "cuda" (2026-12-27).
    const step1 = (loads) => [...indent(loads, 1), "    workgroupBarrier();", `    for (var kk = 0u; kk < ${TILE}u; kk++) {`, ...indent(multiply, 2), "    }", "    workgroupBarrier();"];
    const steps = kCheck.length === 0 ? [`for (var start = kBegin; start < kEnd; start += ${TILE}u) {`, ...step1(loadsWith([])), "}"] : [
        `let kWhole = kEnd - (kEnd - kBegin) % ${TILE}u;`,
        `for (var start = kBegin; start < kWhole; start += ${TILE}u) {`,
        ...step1(loadsWith([])),
        "}",
        "if (kWhole < kEnd) {",
        "    let start = kWhole;",
        ...step1(loadsWith(kCheck)),
        "}"
    ];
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
            vec ? `var<workgroup> tileA: array<array<vec4<${type}>, ${tileM / 4 + 1}>, ${step * staged}>;` : `var<workgroup> tileA: array<array<${type}, ${tileM + 1}>, ${step * staged}>;`,
            vec ? `var<workgroup> tileB: array<array<vec4<${type}>, ${tileN / 4 + 1}>, ${step * staged}>;` : `var<workgroup> tileB: array<array<${type}, ${tileN + 1}>, ${step * staged}>;`,
            "",
            `@compute @workgroup_size(${across}, ${down})`,
            "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
            `    let invocation = local.y * ${across}u + local.x;`,
            ...(bands ? indent(bandLines(mTiles, nTiles), 1) : []),
            `    for (var layer = group.z; layer < ${layers}u; layer += ${grid[2]}u) {`,
            `        let p = layer / ${chunks}u;`,
            `        let part = layer % ${chunks}u;`,
            `        let kBegin = part * ${chunk}u;`,
            `        let kEnd = min(kBegin + ${chunk}u, ${K}u);`,
            `        for (var mTile = ${bands ? "bandM" : "group.y"}; mTile < ${mTiles}u; mTile += ${grid[1]}u) {`,
            ...rowsOfA.map((m, index) => `            let rowA${index} = rowA(p, mTile * ${tileM}u + ${m});`),
            `            for (var nTile = ${bands ? "bandN" : "group.x"}; nTile < ${nTiles}u; nTile += ${grid[0]}u) {`,
            ...indent(vec ? indices(rows).flatMap((i) => indices(vecsB).map((v) => `var sum${i}_${v} = vec4<${type}>();`)) : cells.map(([i, j]) => `var sum${i}_${j} = ${zero};`), 4),
            ...indent(staged === 2 ? stagedSteps({ multiply, type, zero, vec, roundsA, roundsB, tileOfA, tileOfB, tileM, tileN, loadOfA, mCheck, nCheck, kCheck }) : steps, 4),
            ...indent(stores, 4),
            "            }",
            "        }",
            "    }",
            "}"
        ],
        "workgroups": grid,
        "occupancy": rows === 8 && columns === 8 ? OCCUPANCY : null
    };
}
