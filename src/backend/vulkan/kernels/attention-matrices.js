// attention of bfloat16 or float16 sequences on the GPU's matrix units (subgroup matrices:
// ../wgsl/matrices.js), after FlashAttention-2: a workgroup of 4 subgroups takes 64 steps of one
// head of one sample, a subgroup 16 of them, whose queries it holds as matrices, and walks over the
// positions 64 at a time, their keys and values loaded into workgroup memory. A subgroup's scores
// (its 16 queries times the 64 keys) are summed by the matrix units in f32 and stored into
// workgroup memory, where two invocations a step keep softmax's largest score and sum (as
// attention.js does, a hidden position skipped) and write the weights in 16 bits; the weights times
// the values, summed by the matrix units again, go through workgroup memory too, and each
// invocation adds them to the half of its step's result it holds, scaled down where a larger score
// came: a matrix's elements cannot be scaled row by row where they are, since which invocation
// holds which is the driver's. With the causal mask, the walk ends at the workgroup's last step. A
// step whose every position is hidden weighs every value alike, as attention.js's does. Heads of
// a multiple of 16 numbers, up to 64 (attention's fusesWell()), in subgroups of 32 (the devices'
// matrix features are offered only so). Where the device works on each element of a matrix and
// reduces its rows (its `matrixElements`), the scores, the rows' largest scores and sums, the
// weights and the results stay in the matrix units' registers (registerLines()), each row's in
// every column of a matrix of sums, and only the results go through workgroup memory, once, at the
// end (docs/plans/done/2026-12-17-rest-of-the-gap.md, Part 2). Shared parts: attention-parts.js.

import { attentionGeometry } from "../../gpu/geometry.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { all, BLOCK, largestOf, load, maskOf, matrixType, prologue, strideOf, sumLines, T, tileLines, WARPS, wordFunctions } from "./attention-parts.js";

const HALF = BLOCK / 2;

// The functions of the elements of matrices that the passes in registers call: the scores masked
// (-3.0e38 where a pair is hidden; of an element's row and column in the tile, and `b`, `h`, the
// subgroup's first step and the tile's first position), the largest of four and of two, the scale
// of the results where a larger score came, the weights, sums of four and of two, the totals.
function elementFunctions({ steps, positions, causal }, mask) {
    const allowed = all(positions % BLOCK !== 0 && `position < ${positions}u`, causal && "position <= r", mask.allows("r", "position"));
    const pair = (name, body) => `fn ${name}(row: u32, column: u32, a: f32, b: f32) -> f32 { return ${body}; }`;
    const four = (name, body) => `fn ${name}(row: u32, column: u32, a: f32, b: f32, c: f32, d: f32) -> f32 { return ${body}; }`;
    return [
        "fn maskedOf(row: u32, column: u32, value: f32, b: u32, h: u32, rows0: u32, columns0: u32) -> f32 {",
        `    let r = min(rows0 + row, ${steps - 1}u);`,
        "    let position = columns0 + column;",
        ...mask.lines,
        `    return select(-3.0e38, value, ${allowed});`,
        "}",
        four("largestOfFour", "max(max(a, b), max(c, d))"),
        four("sumOfFour", "(a + b) + (c + d)"),
        "fn larger(a: f32, b: f32) -> f32 { return max(a, b); }",
        "fn plus(a: f32, b: f32) -> f32 { return a + b; }",
        pair("largerOf", "max(a, b)"),
        pair("scaleOf", "exp(a - b)"),
        pair("scaled", "a * b"),
        pair("weightOf", "select(0.0, exp(a - b), a > -3.0e38)"),
        "fn totalOf(row: u32, column: u32, total: f32, scale: f32, block: f32) -> f32 { return total * scale + block; }"
    ];
}

// The lines of a block of positions in registers (see the file's comment): the four tiles' scores
// masked, the rows' largest, the results and totals scaled, the weights, their sums, the products.
function registerLines(type, { keyDim, valueDim }, [SK, SV]) {
    const tiles = Array.from({ "length": BLOCK / T }, (_, jj) => jj);
    const outs = Array.from({ "length": valueDim / T }, (_, dd) => dd);
    return [
        ...tiles.map((jj) => [
            ...sumLines(`score${jj}`, Array.from({ "length": keyDim / T }, (_, kk) => [`query${kk}`, load("right", type, "keys", jj * T * SK + kk * 2, SK, true)])),
            `let masked${jj} = subgroupMatrixElementwise(score${jj}, maskedOf, b, h, first + warp * ${T}u, start + ${jj * T}u);`
        ]).flat(),
        "let newLargest = subgroupMatrixElementwise(largest, largerOf, subgroupMatrixRowReduce(subgroupMatrixElementwise(masked0, largestOfFour, masked1, masked2, masked3), larger));",
        "let scale = subgroupMatrixElementwise(largest, scaleOf, newLargest);",
        "largest = newLargest;",
        ...outs.map((dd) => `out${dd} = subgroupMatrixElementwise(out${dd}, scaled, scale);`),
        ...tiles.map((jj) => `let weight${jj} = subgroupMatrixElementwise(masked${jj}, weightOf, largest);`),
        "total = subgroupMatrixElementwise(total, totalOf, scale, subgroupMatrixRowReduce(subgroupMatrixElementwise(weight0, sumOfFour, weight1, weight2, weight3), plus));",
        ...tiles.map((jj) => [
            `let weights${jj} = subgroupMatrixConvert<subgroup_matrix_left<${type}, ${T}, ${T}> >(weight${jj});`,
            ...outs.map((dd) => `out${dd} = subgroupMatrixMultiplyAccumulate(weights${jj}, ${load("right", type, "values", jj * T * SV + dd * 2, SV)}, out${dd});`)
        ]).flat()
    ].map((line) => `        ${line}`);
}

/** The passes of an attention node of 16-bit floats (see the file's comment). */
export function attentionMatricesPasses(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const { dtype } = node.output;
    const type = matrixType(dtype);
    const [SQ, SK, SV, SP] = [strideOf(keyDim), strideOf(keyDim), strideOf(valueDim), strideOf(BLOCK)];
    // A subgroup's rows of scores, then of the weights times the values, in f32, padded.
    const SS = Math.max(BLOCK, valueDim) + 4;
    const half = valueDim / 2;
    const mine = Array.from({ "length": half / 4 }, (_, v) => v);
    const start = prologue(shader, node, steps);
    const scores = Array.from({ "length": BLOCK / T }, (_, jj) => [
        ...sumLines(`score${jj}`, Array.from({ "length": keyDim / T }, (_, kk) => [`query${kk}`, load("right", type, "keys", jj * T * SK + kk * 2, SK, true)])),
        `subgroupMatrixStore(&scores, subgroupRows + ${jj * T}u, score${jj}, false, ${SS}u);`
    ]).flat();
    const mixed = Array.from({ "length": valueDim / T }, (_, dd) => [
        ...sumLines(`mixed${dd}`, Array.from({ "length": BLOCK / T }, (_, kk) => [load("left", type, "queriesAndWeights", `warp * ${T * SP}u + ${kk * 2}`, SP), load("right", type, "values", kk * T * SV + dd * 2, SV)])),
        `subgroupMatrixStore(&scores, subgroupRows + ${dd * T}u, mixed${dd}, false, ${SS}u);`
    ]).flat();
    // Whether this side's position `p` is one the step may look at.
    const mask = maskOf(geometry, "input3");
    const allowed = (p) => all(positions % BLOCK !== 0 && `${p} < end`, causal && `${p} <= r`, mask.allows("r", p));
    const columns = Array.from({ "length": HALF }, (_, c) => c);
    const registers = target.matrixElements === true;
    // The block in the subgroup's rows of workgroup memory, two invocations a step: the scores
    // stored and read back, the rows' largest and totals kept, the weights packed and loaded as
    // matrices, the products stored and added to the sums.
    const blockLines = () => [
        ...scores.map((line) => `        ${line}`),
        "        subgroupBarrier();",
        // This side's 32 scores, -3.0e38 where a position is hidden; their largest and the other side's.
        ...columns.map((c) => `        let s${c} = select(-3.0e38, scores[at + side * ${HALF}u + ${c}u], ${allowed(`start + side * ${HALF}u + ${c}u`)});`),
        `        var blockLargest = ${largestOf(columns.map((c) => `s${c}`))};`,
        "        blockLargest = max(blockLargest, subgroupShuffleXor(blockLargest, 1u));",
        "        if (blockLargest > -3.0e38) {",
        "            let newLargest = select(blockLargest, max(largest, blockLargest), seen);",
        "            let scale = select(1.0, exp(largest - newLargest), seen);",
        "            total *= scale;",
        ...mine.map((v) => `            sum${v} *= scale;`),
        "            largest = newLargest;",
        "            seen = true;",
        "        }",
        ...columns.map((c) => `        let w${c} = select(0.0, exp(s${c} - largest), s${c} > -3.0e38);`),
        `        total += ${columns.map((c) => `w${c}`).join(" + ")};`,
        ...Array.from({ "length": HALF / 8 }, (_, g) => `        queriesAndWeights[warp * ${T * SP}u + local * ${SP}u + side * ${HALF / 8}u + ${g}u] = vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(w${8 * g + k}, w${8 * g + k + 1})`).join(", ")});`),
        "        subgroupBarrier();",
        ...mixed.map((line) => `        ${line}`),
        "        subgroupBarrier();",
        ...mine.map((v) => `        sum${v} += vec4f(${[0, 1, 2, 3].map((k) => `scores[at + side * ${half}u + ${4 * v + k}u]`).join(", ")});`)
    ];
    // In registers, the results and the totals into workgroup memory once, each invocation reading
    // its half of its row's and its row's total: 0 where every position is hidden.
    const resultLines = () => [
        ...Array.from({ "length": valueDim / T }, (_, dd) => `    subgroupMatrixStore(&scores, subgroupRows + ${dd * T}u, out${dd}, false, ${SS}u);`),
        "    subgroupBarrier();",
        ...mine.map((v) => `    var sum${v} = vec4f(${[0, 1, 2, 3].map((k) => `scores[at + side * ${half}u + ${4 * v + k}u]`).join(", ")});`),
        "    subgroupBarrier();",
        `    subgroupMatrixStore(&scores, subgroupRows, total, false, ${SS}u);`,
        "    subgroupBarrier();",
        "    var rowTotal = scores[at];",
        "    let seen = rowTotal > 0.0;"
    ];
    const lines = [
        "@group(0) @binding(0) var<storage, read> input0: array<vec4<u32>>;",
        "@group(0) @binding(1) var<storage, read> input1: array<vec4<u32>>;",
        "@group(0) @binding(2) var<storage, read> input2: array<vec4<u32>>;",
        `@group(0) @binding(3) var<storage, read> input3: array<${shader.layout("bool").storage}>;`,
        "@group(0) @binding(4) var<storage, read_write> output0: array<vec4<u32>>;",
        "",
        `var<workgroup> queriesAndWeights: array<vec4<u32>, ${Math.max(BLOCK * SQ, WARPS * T * SP)}>;`,
        `var<workgroup> keys: array<vec4<u32>, ${BLOCK * SK}>;`,
        `var<workgroup> values: array<vec4<u32>, ${BLOCK * SV}>;`,
        `var<workgroup> scores: array<f32, ${WARPS * T * SS}>;`,
        "",
        ...wordFunctions(shader, dtype),
        ...(registers ? elementFunctions(geometry, mask) : []),
        "",
        ...start.lines,
        // The row it reads: the last, past the sequence's end.
        `    let r = min(row, ${steps - 1}u);`,
        `    let subgroupRows = warp * ${T * SS}u;`,
        `    let at = subgroupRows + local * ${SS}u;`,
        ...tileLines("queriesAndWeights", "input0", "first", steps, heads, keyDim),
        "    workgroupBarrier();",
        ...Array.from({ "length": keyDim / T }, (_, kk) => `    let query${kk} = ${load("left", type, "queriesAndWeights", `warp * ${T * SQ}u + ${kk * 2}`, SQ)};`),
        ...(registers ? [
            `    var largest = subgroup_matrix_result<f32, ${T}, ${T}>(-3.0e38);`,
            `    var total = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`,
            ...Array.from({ "length": valueDim / T }, (_, dd) => `    var out${dd} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`)
        ] : [
            ...mine.map((v) => `    var sum${v} = vec4f(0.0);`),
            "    var largest = 0.0;",
            "    var total = 0.0;",
            "    var seen = false;"
        ]),
        `    let end = ${causal ? `min(${positions}u, first + ${BLOCK}u)` : `${positions}u`};`,
        ...mask.lines,
        `    for (var start = 0u; start < end; start += ${BLOCK}u) {`,
        // The queries are in registers before the first weights take their place, and every
        // subgroup is done with the tiles before the next ones.
        "        workgroupBarrier();",
        ...[...tileLines("keys", "input1", "start", positions, heads, keyDim), ...tileLines("values", "input2", "start", positions, heads, valueDim)].map((line) => `    ${line}`),
        "        workgroupBarrier();",
        // The rest is the subgroup's own: in registers, or in its rows of workgroup memory, its two
        // invocations of a step exchanging by shuffles.
        ...(registers ? registerLines(type, geometry, [SK, SV]) : blockLines()),
        "    }",
        ...(registers ? resultLines() : []),
        // A step whose every position is hidden weighs every value alike.
        "    if (!seen) {",
        `        for (var p = 0u; p < ${positions}u; p++) {`,
        `            let from = ((b * ${positions}u + p) * ${heads}u + h) * ${valueDim / 8}u + side * ${half / 8}u;`,
        ...mine.filter((v) => v % 2 === 0).map((v) => `            let words${v} = input2[from + ${v / 2}u];`),
        ...mine.map((v) => `            sum${v} += unpack(words${v - (v % 2)}.${v % 2 === 0 ? "xy" : "zw"});`),
        "        }",
        registers ? `        rowTotal = f32(${positions});` : `        total = f32(${positions}) / 2.0;`,
        "    }",
        // The subgroup's invocations together again after the branch, as a shuffle needs them.
        ...(registers ? [] : ["    subgroupBarrier();", "    total += subgroupShuffleXor(total, 1u);"]),
        `    if (row < ${steps}u) {`,
        `        let to = ((b * ${steps}u + row) * ${heads}u + h) * ${valueDim / 8}u + side * ${half / 8}u;`,
        ...mine.filter((v) => v % 2 === 0).map((v) => `        output0[to + ${v / 2}u] = vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(${[k, k + 1].map((e) => `sum${v + Math.floor(e / 4)}.${"xyzw"[e % 4]} / ${registers ? "rowTotal" : "total"}`).join(", ")})`).join(", ")});`),
        "    }",
        "}"
    ];
    return { "passes": [{ "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads }], "scratch": 0 };
}
