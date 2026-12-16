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
// matrix features are offered only so). Shared parts: attention-parts.js.

import { attentionGeometry } from "../../gpu/geometry.js";
import { maskAllows } from "../../webgpu/shaders/attention.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { BLOCK, LANES, load, matrixType, prologue, strideOf, sumLines, T, tileLines, WARPS, wordFunctions } from "./attention-parts.js";

const HALF = BLOCK / 2;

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
    const allowed = (p) => `${p} < end && ${causal ? `${p} <= r && ` : ""}${maskAllows(geometry, "input3", "r", p)}`;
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
        `var<workgroup> partial: array<f32, ${LANES}>;`,
        "",
        ...wordFunctions(shader, dtype),
        "",
        ...start.lines,
        // The row it reads: the last, past the sequence's end.
        `    let r = min(row, ${steps - 1}u);`,
        `    let subgroupRows = warp * ${T * SS}u;`,
        `    let at = subgroupRows + local * ${SS}u;`,
        ...tileLines("queriesAndWeights", "input0", "first", steps, heads, keyDim),
        "    workgroupBarrier();",
        ...Array.from({ "length": keyDim / T }, (_, kk) => `    let query${kk} = ${load("left", type, "queriesAndWeights", `warp * ${T * SQ}u + ${kk * 2}`, SQ)};`),
        ...mine.map((v) => `    var sum${v} = vec4f(0.0);`),
        "    var largest = 0.0;",
        "    var total = 0.0;",
        "    var seen = false;",
        `    let end = ${causal ? `min(${positions}u, first + ${BLOCK}u)` : `${positions}u`};`,
        `    for (var start = 0u; start < end; start += ${BLOCK}u) {`,
        // The queries are in registers before the first weights take their place.
        "        workgroupBarrier();",
        ...[...tileLines("keys", "input1", "start", positions, heads, keyDim), ...tileLines("values", "input2", "start", positions, heads, valueDim)].map((line) => `    ${line}`),
        "        workgroupBarrier();",
        ...scores.map((line) => `        ${line}`),
        "        workgroupBarrier();",
        // Softmax over this side's 32 positions: their largest allowed score, and the other side's.
        "        var blockLargest = 0.0;",
        "        var blockSeen = false;",
        `        for (var c = 0u; c < ${HALF}u; c++) {`,
        `            let p = start + side * ${HALF}u + c;`,
        `            if (${allowed("p")}) {`,
        `                let score = scores[at + side * ${HALF}u + c];`,
        "                blockLargest = select(score, max(blockLargest, score), blockSeen);",
        "                blockSeen = true;",
        "            }",
        "        }",
        "        partial[lane] = select(-3.0e38, blockLargest, blockSeen);",
        "        workgroupBarrier();",
        "        let other = partial[lane ^ 1u];",
        "        if (blockSeen || other > -3.0e38) {",
        "            let newLargest = max(select(other, max(blockLargest, other), blockSeen), select(-3.0e38, largest, seen));",
        "            let scale = select(1.0, exp(largest - newLargest), seen);",
        "            total *= scale;",
        ...mine.map((v) => `            sum${v} *= scale;`),
        "            largest = newLargest;",
        "            seen = true;",
        "        }",
        `        for (var c = 0u; c < ${HALF}u; c += 8u) {`,
        ...Array.from({ "length": 8 }, (_, k) => [
            `            let p${k} = start + side * ${HALF}u + c + ${k}u;`,
            `            var weight${k} = 0.0;`,
            `            if (seen && ${allowed(`p${k}`)}) {`,
            `                weight${k} = exp(scores[at + side * ${HALF}u + c + ${k}u] - largest);`,
            "            }",
            `            total += weight${k};`
        ]).flat(),
        `            queriesAndWeights[warp * ${T * SP}u + local * ${SP}u + (side * ${HALF}u + c) / 8u] = vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(weight${k}, weight${k + 1})`).join(", ")});`,
        "        }",
        "        workgroupBarrier();",
        ...mixed.map((line) => `        ${line}`),
        "        workgroupBarrier();",
        ...mine.map((v) => `        sum${v} += vec4f(${[0, 1, 2, 3].map((k) => `scores[at + side * ${half}u + ${4 * v + k}u]`).join(", ")});`),
        "    }",
        // A step whose every position is hidden weighs every value alike.
        "    if (!seen) {",
        `        for (var p = 0u; p < ${positions}u; p++) {`,
        `            let from = ((b * ${positions}u + p) * ${heads}u + h) * ${valueDim / 8}u + side * ${half / 8}u;`,
        ...mine.filter((v) => v % 2 === 0).map((v) => `            let words${v} = input2[from + ${v / 2}u];`),
        ...mine.map((v) => `            sum${v} += unpack(words${v - (v % 2)}.${v % 2 === 0 ? "xy" : "zw"});`),
        "        }",
        `        total = f32(${positions}) / 2.0;`,
        "    }",
        "    workgroupBarrier();",
        "    partial[lane] = total;",
        "    workgroupBarrier();",
        "    total += partial[lane ^ 1u];",
        `    if (row < ${steps}u) {`,
        `        let to = ((b * ${steps}u + row) * ${heads}u + h) * ${valueDim / 8}u + side * ${half / 8}u;`,
        ...mine.filter((v) => v % 2 === 0).map((v) => `        output0[to + ${v / 2}u] = vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(${[k, k + 1].map((e) => `sum${v + Math.floor(e / 4)}.${"xyzw"[e % 4]} / total`).join(", ")})`).join(", ")});`),
        "    }",
        "}"
    ];
    return { "passes": [{ "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads }], "scratch": 0 };
}
