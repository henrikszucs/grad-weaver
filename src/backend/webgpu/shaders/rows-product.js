// A product of few rows (at most MOST_ROWS of A per product: a prediction of a few samples, a
// token of generation), for the matrix products (matmul.js): on the tiled product (tiled.js) its
// blocks of 4 x 4 results spend most of their rows on nothing, and its few tiles leave most of a GPU
// idle, so that a 3072 x 512 product of one row took 0.13 ms (the inference-speed plan). Here
// each workgroup takes `columns` neighbouring columns of one product, and splits each column's sums
// among `slices` invocations, which read B a row at a time, neighbouring invocations neighbouring
// values; each sums every row of A at once, and the slices' sums are added in a tree in
// workgroup memory. One pass, no scratch memory.

import { gridFor, ZERO } from "../wgsl/index.js";

// The most rows of A per product the kernel takes, and the invocations of a workgroup.
export const MOST_ROWS = 4;
const INVOCATIONS = 256;

// The columns a workgroup takes: as few as leave at least `wanted` workgroups, but at least 8,
// so that neighbouring invocations read at least 32 bytes of a row of B together.
function columnsOf(N, products, wanted) {
    let columns = 64;
    while (columns > 8 && Math.ceil(N / columns) * products < wanted) {
        columns /= 2;
    }
    return columns;
}

/**
 * The lines of a product of few rows, and its workgroups: { lines, workgroups }.
 * - M, N, K, type, products: as tiledProduct()'s; M at most MOST_ROWS
 * - loadA, loadB:            the bodies of `fn loadA(p, m, k)` and `fn loadB(p, k, n)` (lines)
 * - store:                   the lines that store `sum`, element (m, n) of product p
 * - maxWorkgroups:           the device's most workgroups per dimension
 * - parallelWorkgroups:      the workgroups that keep the GPU busy
 */
export function rowsProduct({ M, N, K, type, loadA, loadB, products = 1, store, maxWorkgroups, parallelWorkgroups }) {
    if (M > MOST_ROWS) {
        throw new RangeError(`A product of few rows takes at most ${MOST_ROWS} rows, not ${M}.`);
    }
    const columns = columnsOf(N, products, parallelWorkgroups);
    const slices = INVOCATIONS / columns;
    const blocks = Math.max(1, Math.ceil(N / columns));
    const grid = gridFor(products * blocks, 1, maxWorkgroups);
    const rows = Array.from({ "length": M }, (_, m) => m);
    const indent = (lines) => lines.map((line) => `    ${line}`);
    const lines = [
        `fn loadA(p: u32, m: u32, k: u32) -> ${type} {`,
        ...indent(loadA),
        "}",
        "",
        `fn loadB(p: u32, k: u32, n: u32) -> ${type} {`,
        ...indent(loadB),
        "}",
        "",
        `var<workgroup> partial: array<${type}, ${INVOCATIONS * Math.max(M, 1)}>;`,
        "",
        `@compute @workgroup_size(${INVOCATIONS})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    let flat = group.x + group.y * ${grid.stride}u;`,
        `    let p = flat / ${blocks}u;`,
        `    let lane = local.x % ${columns}u;`,
        `    let slice = local.x / ${columns}u;`,
        `    let n = (flat % ${blocks}u) * ${columns}u + lane;`,
        `    let inside = p < ${products}u && n < ${N}u;`,
        ...rows.map((m) => `    var sum${m} = ${ZERO[type]};`),
        "    if (inside) {",
        `        for (var k = slice; k < ${K}u; k += ${slices}u) {`,
        "            let b = loadB(p, k, n);",
        ...rows.map((m) => `            sum${m} += loadA(p, ${m}u, k) * b;`),
        "        }",
        "    }",
        ...rows.map((m) => `    partial[${m * INVOCATIONS}u + local.x] = sum${m};`),
        "    workgroupBarrier();",
        `    for (var half = ${slices / 2}u; half > 0u; half = half / 2u) {`,
        "        if (slice < half) {",
        ...rows.map((m) => `            partial[${m * INVOCATIONS}u + local.x] += partial[${m * INVOCATIONS}u + local.x + half * ${columns}u];`),
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (slice == 0u && inside) {",
        ...rows.flatMap((m) => [
            "        {",
            `            let m = ${m}u;`,
            `            let sum = partial[${m * INVOCATIONS}u + lane];`,
            ...store.map((line) => `            ${line}`),
            "        }"
        ]),
        "    }",
        "}"
    ];
    return { lines, "workgroups": grid.workgroups };
}
