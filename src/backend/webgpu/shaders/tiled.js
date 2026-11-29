// A tiled matrix product whose operands are read through index functions, for products whose
// matrices exist only as a way of reading other tensors: the convolutions, written as products
// of an image unfolded into rows (implicit GEMM). See conv-tiled.js.

import { ZERO } from "../wgsl/index.js";

// The product works in square tiles of this size, one result element per invocation.
export const TILE = 16;

/**
 * The WGSL of a tiled product C[m, n] = sum over k of A[m, k] * B[k, n], after the buffers that
 * the caller declares. Each workgroup computes a tile of C: for each step along k, its
 * invocations load a tile of A and of B into workgroup memory, so that a value is read from its
 * buffer once per workgroup rather than once per result element. The loads are arranged so that
 * neighbouring invocations read neighbouring memory.
 * - M, N, K:          the sizes
 * - type:             the WGSL type the product is calculated in
 * - loadA, loadB:     the body of `fn loadA(m: u32, k: u32) -> type` and of
 *                     `fn loadB(k: u32, n: u32) -> type` (lines), called only inside the matrices
 * - aAlongK, bAlongN: whether consecutive k of A (consecutive n of B) are next to each other in
 *                     memory; otherwise consecutive m of A (k of B) are, and are loaded so
 * - chunks:           k is cut into this many chunks of `chunk` (a multiple of TILE), one per
 *                     layer of the grid; the store then writes each chunk's part
 * - store(chunk):     the lines that store `sum`, the element (m, n) of a chunk's product
 * - maxWorkgroups:    the device's limit per grid dimension
 * Returns { lines, workgroups }.
 */
export function tiledProduct({ M, N, K, type, loadA, loadB, aAlongK, bAlongN, chunks = 1, chunk = K, store, maxWorkgroups }) {
    const zero = ZERO[type];
    const mTiles = Math.ceil(M / TILE);
    const nTiles = Math.ceil(N / TILE);
    const grid = [nTiles, mTiles, chunks].map((count) => Math.max(1, Math.min(count, maxWorkgroups)));
    // [m][k] and [k][n], one longer than a tile so that a column is not read from one memory bank.
    const [aRow, aColumn] = aAlongK ? ["local.y", "local.x"] : ["local.x", "local.y"];
    const [bRow, bColumn] = bAlongN ? ["local.y", "local.x"] : ["local.x", "local.y"];
    const lines = [
        `fn loadA(m: u32, k: u32) -> ${type} {`,
        ...loadA.map((line) => `    ${line}`),
        "}",
        "",
        `fn loadB(k: u32, n: u32) -> ${type} {`,
        ...loadB.map((line) => `    ${line}`),
        "}",
        "",
        `var<workgroup> tileA: array<array<${type}, ${TILE + 1}>, ${TILE}>;`,
        `var<workgroup> tileB: array<array<${type}, ${TILE + 1}>, ${TILE}>;`,
        "",
        `@compute @workgroup_size(${TILE}, ${TILE})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    for (var part = group.z; part < ${chunks}u; part += ${grid[2]}u) {`,
        `        let kBegin = part * ${chunk}u;`,
        `        let kEnd = min(kBegin + ${chunk}u, ${K}u);`,
        `        for (var mTile = group.y; mTile < ${mTiles}u; mTile += ${grid[1]}u) {`,
        `            for (var nTile = group.x; nTile < ${nTiles}u; nTile += ${grid[0]}u) {`,
        `                var sum = ${zero};`,
        `                for (var start = kBegin; start < kEnd; start += ${TILE}u) {`,
        `                    let am = mTile * ${TILE}u + ${aRow};`,
        `                    let ak = start + ${aColumn};`,
        `                    var a = ${zero};`,
        `                    if (am < ${M}u && ak < kEnd) {`,
        "                        a = loadA(am, ak);",
        "                    }",
        `                    tileA[${aRow}][${aColumn}] = a;`,
        `                    let bk = start + ${bRow};`,
        `                    let bn = nTile * ${TILE}u + ${bColumn};`,
        `                    var b = ${zero};`,
        `                    if (bk < kEnd && bn < ${N}u) {`,
        "                        b = loadB(bk, bn);",
        "                    }",
        `                    tileB[${bRow}][${bColumn}] = b;`,
        "                    workgroupBarrier();",
        `                    for (var k = 0u; k < ${TILE}u; k++) {`,
        "                        sum += tileA[local.y][k] * tileB[k][local.x];",
        "                    }",
        "                    workgroupBarrier();",
        "                }",
        `                let m = mTile * ${TILE}u + local.y;`,
        `                let n = nTile * ${TILE}u + local.x;`,
        `                if (m < ${M}u && n < ${N}u) {`,
        ...store.map((line) => `                    ${line}`),
        "                }",
        "            }",
        "        }",
        "    }",
        "}"
    ];
    return { lines, "workgroups": grid };
}
