// attentionGrad of bfloat16 or float16 sequences on the GPU's matrix units, after
// FlashAttention-2's backward pass, in three passes (attention-matrices.js has the forward one and
// what they share): the first finds each step's statistics into scratch memory (softmax's largest
// score and sum, as the forward pass finds them, and g . o); the second, the query's gradient, a
// workgroup per 64 steps walking over the positions (attention-keys-matrices.js has the third, the
// key's and the value's). With them, a weight is exp(score - largest) / sum, and a score's
// gradient w (g . v - g . o), 0 where the pair is hidden. A subgroup's scores, and its gradients
// times the values, go through workgroup memory, where two invocations a step find the weights and
// the scores' gradients, which they write in 16 bits for the matrix units: dq = sum of dS k; where
// the device works on each element of a matrix (its `matrixElements`), the scores' gradients stay
// in the matrix units' registers instead. The result holds each sample's gradients of the query,
// the key and the value one after the other, in the sequences' dtype, as attentionGrad's
// decomposition lays them out.

import { attentionGeometry } from "../../gpu/geometry.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { all, BLOCK, bindings, GRADIENT, KEY, largestOf, load, MASK, maskOf, matrixType, OUTPUT, prologue, QUERY, sampleOf, scoreLines, strideOf, sumLines, T, tileLines, VALUE, WARPS, wordFunctions, writtenLines } from "./attention-parts.js";
import { keysPass } from "./attention-keys-matrices.js";

const HALF = BLOCK / 2;
// The first pass: each step's statistics, vec4f(largest + log(sum), sum (0 where every position is
// hidden), g . o, 0): a weight is exp(score - x), one exp, where exp(score - largest) / sum took
// a division too (the sum's rounding into the exponent errs far below the 16-bit weight's).
function statsPass(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const type = matrixType(node.inputs[QUERY].dtype);
    const [SQ, SK, SS] = [strideOf(keyDim), strideOf(keyDim), BLOCK + 4];
    const start = prologue(shader, node, steps);
    const mask = maskOf(geometry, "input2");
    const allowed = (p) => all(positions % BLOCK !== 0 && `${p} < end`, causal && `${p} <= r`, mask.allows("r", p));
    const columns = Array.from({ "length": HALF }, (_, c) => c);
    // The subgroup's invocations together again after a branch, as a shuffle needs them.
    const exchange = (name) => ["    subgroupBarrier();", `    ${name} += subgroupShuffleXor(${name}, 1u);`];
    const lines = [
        ...bindings(shader, [QUERY, KEY, MASK, OUTPUT, GRADIENT], "read_write", false),
        `var<workgroup> queries: array<vec4<u32>, ${BLOCK * SQ}>;`,
        `var<workgroup> keys: array<vec4<u32>, ${BLOCK * SK}>;`,
        `var<workgroup> scores: array<f32, ${WARPS * T * SS}>;`,
        ...wordFunctions(shader, node.inputs[QUERY].dtype),
        ...start.lines,
        `    let r = min(row, ${steps - 1}u);`,
        ...mask.lines,
        `    let subgroupRows = warp * ${T * SS}u;`,
        `    let at = subgroupRows + local * ${SS}u;`,
        ...tileLines("queries", "input0", "first", steps, heads, keyDim),
        "    workgroupBarrier();",
        ...Array.from({ "length": keyDim / T }, (_, kk) => `    let query${kk} = ${load("left", type, "queries", `warp * ${T * SQ}u + ${kk * 2}`, SQ)};`),
        "    var largest = 0.0;",
        "    var total = 0.0;",
        "    var seen = false;",
        `    let end = ${causal ? `min(${positions}u, first + ${BLOCK}u)` : `${positions}u`};`,
        `    for (var start = 0u; start < end; start += ${BLOCK}u) {`,
        "        workgroupBarrier();",
        ...tileLines("keys", "input1", "start", positions, heads, keyDim).map((line) => `    ${line}`),
        "        workgroupBarrier();",
        ...scoreLines("score", type, "query", "keys", SK, keyDim, SS),
        "        subgroupBarrier();",
        // Each score read whether its pair is hidden or not, then chosen: read under a condition,
        // ptxas gave every read one register, each waiting for the one before.
        ...columns.map((c) => `        let ok${c} = ${allowed(`start + side * ${HALF}u + ${c}u`)};`),
        ...columns.map((c) => `        let s${c} = scores[at + side * ${HALF}u + ${c}u];`),
        `        var blockLargest = ${largestOf(columns.map((c) => `select(-3.0e38, s${c}, ok${c})`))};`,
        "        blockLargest = max(blockLargest, subgroupShuffleXor(blockLargest, 1u));",
        "        if (blockLargest > -3.0e38) {",
        "            let newLargest = select(blockLargest, max(largest, blockLargest), seen);",
        "            total *= select(1.0, exp(largest - newLargest), seen);",
        "            largest = newLargest;",
        "            seen = true;",
        ...columns.map((c) => `            total += select(0.0, exp(s${c} - largest), ok${c});`),
        "        }",
        "    }",
        ...exchange("total"),
        // g . o, a side's half of each, then the other's.
        `    let from = ((b * ${steps}u + r) * ${heads}u + h) * ${valueDim / 8}u + side * ${valueDim / 16}u;`,
        "    var product = 0.0;",
        `    for (var v = 0u; v < ${valueDim / 16}u; v++) {`,
        "        let o = input3[from + v];",
        "        let g = input4[from + v];",
        "        product += dot(unpack(o.xy), unpack(g.xy)) + dot(unpack(o.zw), unpack(g.zw));",
        "    }",
        ...exchange("product"),
        `    if (row < ${steps}u && side == 0u) {`,
        `        stats[(b * ${steps}u + row) * ${heads}u + h] = vec4f(largest + log(total), select(0.0, total, seen), product, 0.0);`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads, "inputs": [QUERY, KEY, MASK, OUTPUT, GRADIENT], "result": false };
}

// The query pass's function of an element of the products g v in registers: the score's gradient,
// from the score (an extra matrix), the row's statistics (the subgroup's, in workgroup memory) and
// whether its pair is hidden; of the element's row and column in the tile, and `b`, `h`, the
// subgroup's first step and its rows' statistics, and the tile's first position.
function gradientFunction({ steps, positions, causal }, mask) {
    const allowed = all(positions % BLOCK !== 0 && `position < ${positions}u`, causal && "position <= r", mask.allows("r", "position"));
    return [
        "fn gradientOf(row: u32, column: u32, value: f32, score: f32, b: u32, h: u32, rows0: u32, statistics0: u32, columns0: u32) -> f32 {",
        `    let r = min(rows0 + row, ${steps - 1}u);`,
        "    let position = columns0 + column;",
        ...mask.lines,
        "    let s = rowStatistics[statistics0 + row];",
        `    return select(0.0, exp(score - s.x), ${allowed}) * (value - s.z);`,
        "}"
    ];
}

// The query pass's lines of a block of positions in registers: for each tile of 16, the scores
// and the products g v, the scores' gradients (rounded into a left matrix), dq.
function queryRegisterLines(type, { keyDim, valueDim }, [SK, SV]) {
    return Array.from({ "length": BLOCK / T }, (_, jj) => [
        ...sumLines(`score${jj}`, Array.from({ "length": keyDim / T }, (_, kk) => [`query${kk}`, load("right", type, "tileA", jj * T * SK + kk * 2, SK, true)])),
        ...sumLines(`product${jj}`, Array.from({ "length": valueDim / T }, (_, dd) => [`gradient${dd}`, load("right", type, "tileB", jj * T * SV + dd * 2, SV, true)])),
        `let scoreGradient${jj} = subgroupMatrixConvert<subgroup_matrix_left<${type}, ${T}, ${T}> >(subgroupMatrixElementwise(product${jj}, gradientOf, score${jj}, b, h, first + warp * ${T}u, warp * ${T}u, start + ${jj * T}u));`,
        ...Array.from({ "length": keyDim / T }, (_, kk) => `dq${kk} = subgroupMatrixMultiplyAccumulate(scoreGradient${jj}, ${load("right", type, "tileA", jj * T * SK + kk * 2, SK)}, dq${kk});`)
    ]).flat().map((line) => `        ${line}`);
}

// The second pass: the query's gradient, dq = sum over the positions of dS k.
function queryPass(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const type = matrixType(node.inputs[QUERY].dtype);
    const [SQ, SK, SV, SG, SP] = [strideOf(keyDim), strideOf(keyDim), strideOf(valueDim), strideOf(valueDim), strideOf(BLOCK)];
    const SS = Math.max(BLOCK, keyDim) + 4;
    const start = prologue(shader, node, steps);
    const column = (c) => `start + side * ${HALF}u + ${c}u`;
    const mask = maskOf(geometry, "input3");
    const allowed = (c) => all(positions % BLOCK !== 0 && `${column(c)} < end`, causal && `${column(c)} <= r`, mask.allows("r", column(c)));
    const columns = Array.from({ "length": HALF }, (_, c) => c);
    const registers = target.matrixElements === true;
    // A block in the subgroup's rows of workgroup memory: the scores and the products stored, read
    // back for the scores' gradients, which are stored and loaded as matrices.
    const blockLines = () => [
        ...scoreLines("score", type, "query", "tileA", SK, keyDim, SS),
        "        subgroupBarrier();",
        ...columns.map((c) => `        let w${c} = select(0.0, exp(scores[at + side * ${HALF}u + ${c}u] - statistics.x), ${allowed(c)});`),
        "        subgroupBarrier();",
        ...scoreLines("product", type, "gradient", "tileB", SV, valueDim, SS),
        "        subgroupBarrier();",
        ...Array.from({ "length": HALF / 8 }, (_, g) => `        weights[warp * ${T * SP}u + local * ${SP}u + side * ${HALF / 8}u + ${g}u] = vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(${[k, k + 1].map((e) => `w${8 * g + e} * (scores[at + side * ${HALF}u + ${8 * g + e}u] - statistics.z)`).join(", ")})`).join(", ")});`),
        "        subgroupBarrier();",
        ...Array.from({ "length": keyDim / T }, (_, kk) => Array.from({ "length": BLOCK / T }, (_, jj) => `        dq${kk} = subgroupMatrixMultiplyAccumulate(${load("left", type, "weights", `warp * ${T * SP}u + ${jj * 2}`, SP)}, ${load("right", type, "tileA", jj * T * SK + kk * 2, SK)}, dq${kk});`)).flat()
    ];
    const lines = [
        ...bindings(shader, [QUERY, KEY, VALUE, MASK, GRADIENT], "read"),
        `var<workgroup> tileA: array<vec4<u32>, ${BLOCK * Math.max(SQ, SK)}>;`,
        `var<workgroup> tileB: array<vec4<u32>, ${BLOCK * Math.max(SG, SV)}>;`,
        `var<workgroup> scores: array<f32, ${WARPS * T * SS}>;`,
        ...(registers ? [`var<workgroup> rowStatistics: array<vec4f, ${BLOCK}>;`] : [`var<workgroup> weights: array<vec4<u32>, ${WARPS * T * SP}>;`]),
        ...wordFunctions(shader, node.inputs[QUERY].dtype),
        ...(registers ? gradientFunction(geometry, mask) : []),
        ...start.lines,
        `    let r = min(row, ${steps - 1}u);`,
        ...mask.lines,
        `    let subgroupRows = warp * ${T * SS}u;`,
        `    let at = subgroupRows + local * ${SS}u;`,
        ...tileLines("tileA", "input0", "first", steps, heads, keyDim),
        ...tileLines("tileB", "input4", "first", steps, heads, valueDim),
        "    workgroupBarrier();",
        ...Array.from({ "length": keyDim / T }, (_, kk) => `    let query${kk} = ${load("left", type, "tileA", `warp * ${T * SQ}u + ${kk * 2}`, SQ)};`),
        ...Array.from({ "length": valueDim / T }, (_, dd) => `    let gradient${dd} = ${load("left", type, "tileB", `warp * ${T * SG}u + ${dd * 2}`, SG)};`),
        `    let statistics = stats[(b * ${steps}u + r) * ${heads}u + h];`,
        ...(registers ? ["    if (side == 0u) {", `        rowStatistics[warp * ${T}u + local] = statistics;`, "    }"] : []),
        ...Array.from({ "length": keyDim / T }, (_, kk) => `    var dq${kk} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`),
        `    let end = ${causal ? `min(${positions}u, first + ${BLOCK}u)` : `${positions}u`};`,
        `    for (var start = 0u; start < end; start += ${BLOCK}u) {`,
        "        workgroupBarrier();",
        ...[...tileLines("tileA", "input1", "start", positions, heads, keyDim), ...tileLines("tileB", "input2", "start", positions, heads, valueDim)].map((line) => `    ${line}`),
        "        workgroupBarrier();",
        // The rest is the subgroup's own: in registers, or in its rows of workgroup memory.
        ...(registers ? queryRegisterLines(type, geometry, [SK, SV]) : blockLines()),
        "    }",
        "    subgroupBarrier();",
        ...writtenLines(Array.from({ "length": keyDim / T }, (_, kk) => `dq${kk}`), keyDim, SS, "result", `(b * ${sampleOf(geometry)}u + (row * ${heads}u + h) * ${keyDim}u) / 8u`, `row < ${steps}u`),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads, "inputs": [QUERY, KEY, VALUE, MASK, GRADIENT], "result": true };
}

/** attentionGrad's passes on the matrix units, and the scratch memory of the statistics. */
export function attentionGradMatricesPasses(node, target) {
    const { batch, steps, heads } = attentionGeometry(node);
    return {
        "passes": [statsPass(node, target), queryPass(node, target), keysPass(node, target)],
        "scratch": Math.max(1, batch * steps * heads) * 16
    };
}
