// The third pass of attentionGrad on the matrix units (attention-grad-matrices.js): the gradients of
// the key and the value, a workgroup per 64 positions of one head of one sample, a subgroup 16 of
// them, whose keys and values it holds as matrices, walking over the steps 64 at a time: their
// queries, the gradients of their results and their statistics loaded into workgroup memory. The
// transposed scores of a subgroup's positions and the steps (k q) go through workgroup memory,
// where two invocations a position find the weights (in 16 bits, for the matrix units), and so do
// the transposed gradients of the weights (v g); dv sums the weights times the gradients of the
// results, dk the scores' gradients times the queries, in matrices of sums that need no scaling.
// A step whose every position is hidden weighs every position alike: it adds 1 / positions of its
// gradient to every value's (and nothing to the key's). With the causal mask, the walk starts at
// the workgroup's first position, but for blocks of steps with such a step. Where the device works
// on each element of a matrix (its `matrixElements`: the compiler's subgroupMatrixElementwise and
// subgroupMatrixConvert), the weights and their gradients stay in the matrix units' registers,
// a tile of 16 steps at a time, without workgroup memory or barriers between
// (docs/plans/done/2026-12-17-rest-of-the-gap.md, Part 2).

import { attentionGeometry } from "../../gpu/geometry.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { all, bindings, BLOCK, GRADIENT, KEY, load, MASK, maskOf, matrixType, prologue, QUERY, sampleOf, scoreLines, strideOf, sumLines, T, tileLines, VALUE, WARPS, wordFunctions, writtenLines } from "./attention-parts.js";

const HALF = BLOCK / 2;

// The functions of an element of the scores (k q) and of their gradients (v g) in registers: the
// weight, and the gradient of the score from the weight; of the element's row and column in the
// tile, and `b`, `h`, the subgroup's first position, the block's first step and the tile's first.
function elementFunctions({ steps, causal }, mask, positions) {
    const inside = [steps % BLOCK !== 0 && `step < ${steps}u`, positions % BLOCK !== 0 && `position < ${positions}u`];
    const allowed = all(...inside, causal && "position <= step", mask.allows(steps % BLOCK !== 0 ? `min(step, ${steps - 1}u)` : "step", "p"));
    const head = (name, extra) => [
        `fn ${name}(row: u32, column: u32, value: f32, ${extra}b: u32, h: u32, rows0: u32, steps0: u32, columns0: u32) -> f32 {`,
        "    let position = rows0 + row;",
        "    let c = columns0 + column;",
        "    let step = steps0 + c;",
        `    let p = min(position, ${positions - 1}u);`,
        ...mask.lines,
        "    let s = statistics[c];"
    ];
    return [
        ...head("weightOf", ""),
        `    return select(select(0.0, ${1 / positions}, ${all(...inside, "s.y == 0.0")}), exp(value - s.x), ${allowed});`,
        "}",
        ...head("gradientOf", "weight: f32, "),
        `    return select(0.0, weight * (value - s.z), ${allowed});`,
        "}"
    ];
}

// The lines of a block of steps in registers: for each tile of 16 steps, the scores, the weights
// (rounded into a left matrix), dv, the products v g, the scores' gradients, dk.
function registerLines(type, { keyDim, valueDim }, [SQ, SG]) {
    const left = (name) => `subgroupMatrixConvert<subgroup_matrix_left<${type}, ${T}, ${T}> >(${name})`;
    const places = `b, h, first + warp * ${T}u, start`;
    return Array.from({ "length": BLOCK / T }, (_, jj) => [
        ...sumLines(`score${jj}`, Array.from({ "length": keyDim / T }, (_, kk) => [`key${kk}`, load("right", type, "tileA", jj * T * SQ + kk * 2, SQ, true)])),
        `let w${jj} = subgroupMatrixElementwise(score${jj}, weightOf, ${places}, ${jj * T}u);`,
        `let weights${jj} = ${left(`w${jj}`)};`,
        ...Array.from({ "length": valueDim / T }, (_, dd) => `dv${dd} = subgroupMatrixMultiplyAccumulate(weights${jj}, ${load("right", type, "tileB", jj * T * SG + dd * 2, SG)}, dv${dd});`),
        ...sumLines(`product${jj}`, Array.from({ "length": valueDim / T }, (_, dd) => [`value${dd}`, load("right", type, "tileB", jj * T * SG + dd * 2, SG, true)])),
        `let gradient${jj} = ${left(`subgroupMatrixElementwise(product${jj}, gradientOf, w${jj}, ${places}, ${jj * T}u)`)};`,
        ...Array.from({ "length": keyDim / T }, (_, kk) => `dk${kk} = subgroupMatrixMultiplyAccumulate(gradient${jj}, ${load("right", type, "tileA", jj * T * SQ + kk * 2, SQ)}, dk${kk});`)
    ]).flat().map((line) => `        ${line}`);
}

/** The pass of the key's and the value's gradients of an attentionGrad node (see the file's comment). */
export function keysPass(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const type = matrixType(node.inputs[QUERY].dtype);
    const [SQ, SK, SV, SG, SP] = [strideOf(keyDim), strideOf(keyDim), strideOf(valueDim), strideOf(valueDim), strideOf(BLOCK)];
    const SS = Math.max(BLOCK, keyDim, valueDim) + 4;
    const start = prologue(shader, node, positions);
    const columns = Array.from({ "length": HALF }, (_, c) => c);
    const mask = maskOf(geometry, "input3");
    const registers = target.matrixElements === true;
    // Step `c` of this side, its statistics, and whether this position is one it may look at.
    const step = (c) => `start + side * ${HALF}u + ${c}u`;
    const inside = (c) => [steps % BLOCK !== 0 && `${step(c)} < ${steps}u`, positions % BLOCK !== 0 && `row < ${positions}u`];
    const allowed = (c) => all(...inside(c), causal && `row <= ${step(c)}`, mask.allows(steps % BLOCK !== 0 ? `min(${step(c)}, ${steps - 1}u)` : step(c), "p"));
    // A block in the subgroup's rows of workgroup memory: the scores stored, read back for the
    // weights, the weights stored and loaded as matrices; the same for their gradients.
    const blockLines = () => [
        ...scoreLines("score", type, "key", "tileA", SQ, keyDim, SS),
        "        subgroupBarrier();",
        ...columns.map((c) => [
            `        let s${c} = statistics[side * ${HALF}u + ${c}u];`,
            `        let ok${c} = ${allowed(c)};`,
            `        let w${c} = select(select(0.0, ${1 / positions}, ${all(...inside(c), `s${c}.y == 0.0`)}), exp(scores[at + side * ${HALF}u + ${c}u] - s${c}.x), ok${c});`
        ]).flat(),
        ...Array.from({ "length": HALF / 8 }, (_, g) => `        weights[warp * ${T * SP}u + local * ${SP}u + side * ${HALF / 8}u + ${g}u] = vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(w${8 * g + k}, w${8 * g + k + 1})`).join(", ")});`),
        "        subgroupBarrier();",
        ...Array.from({ "length": valueDim / T }, (_, dd) => Array.from({ "length": BLOCK / T }, (_, jj) => `        dv${dd} = subgroupMatrixMultiplyAccumulate(${load("left", type, "weights", `warp * ${T * SP}u + ${jj * 2}`, SP)}, ${load("right", type, "tileB", jj * T * SG + dd * 2, SG)}, dv${dd});`)).flat(),
        ...scoreLines("product", type, "value", "tileB", SG, valueDim, SS),
        "        subgroupBarrier();",
        ...Array.from({ "length": HALF / 8 }, (_, g) => `        weights[warp * ${T * SP}u + local * ${SP}u + side * ${HALF / 8}u + ${g}u] = vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(${[k, k + 1].map((e) => `select(0.0, w${8 * g + e} * (scores[at + side * ${HALF}u + ${8 * g + e}u] - statistics[side * ${HALF}u + ${8 * g + e}u].z), ${allowed(8 * g + e)})`).join(", ")})`).join(", ")});`),
        "        subgroupBarrier();",
        ...Array.from({ "length": keyDim / T }, (_, kk) => Array.from({ "length": BLOCK / T }, (_, jj) => `        dk${kk} = subgroupMatrixMultiplyAccumulate(${load("left", type, "weights", `warp * ${T * SP}u + ${jj * 2}`, SP)}, ${load("right", type, "tileA", jj * T * SQ + kk * 2, SQ)}, dk${kk});`)).flat()
    ];
    const lines = [
        ...bindings(shader, [QUERY, KEY, VALUE, MASK, GRADIENT], "read"),
        `var<workgroup> tileA: array<vec4<u32>, ${BLOCK * Math.max(SQ, SK)}>;`,
        `var<workgroup> tileB: array<vec4<u32>, ${BLOCK * Math.max(SG, SV)}>;`,
        `var<workgroup> statistics: array<vec4f, ${BLOCK}>;`,
        `var<workgroup> scores: array<f32, ${WARPS * T * SS}>;`,
        ...(registers ? [] : [`var<workgroup> weights: array<vec4<u32>, ${WARPS * T * SP}>;`]),
        "var<workgroup> hidden: array<u32, 2>;",
        ...wordFunctions(shader, node.inputs[QUERY].dtype),
        ...(registers ? elementFunctions(geometry, mask, positions) : []),
        ...start.lines,
        `    let p = min(row, ${positions - 1}u);`,
        ...mask.lines,
        `    let subgroupRows = warp * ${T * SS}u;`,
        `    let at = subgroupRows + local * ${SS}u;`,
        ...tileLines("tileA", "input1", "first", positions, heads, keyDim),
        ...tileLines("tileB", "input2", "first", positions, heads, valueDim),
        "    workgroupBarrier();",
        ...Array.from({ "length": keyDim / T }, (_, kk) => `    let key${kk} = ${load("left", type, "tileA", `warp * ${T * SK}u + ${kk * 2}`, SK)};`),
        ...Array.from({ "length": valueDim / T }, (_, dd) => `    let value${dd} = ${load("left", type, "tileB", `warp * ${T * SV}u + ${dd * 2}`, SV)};`),
        ...Array.from({ "length": keyDim / T }, (_, kk) => `    var dk${kk} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`),
        ...Array.from({ "length": valueDim / T }, (_, dd) => `    var dv${dd} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`),
        // Whether a block of steps has one that sees nothing: set by any invocation, two flags by
        // turns, so that the first clears the next block's, which every invocation has read.
        "    if (lane == 0u) {",
        "        hidden[0] = 0u;",
        "        hidden[1] = 0u;",
        "    }",
        `    for (var start = 0u; start < ${steps}u; start += ${BLOCK}u) {`,
        `        let turn = (start / ${BLOCK}u) % 2u;`,
        "        workgroupBarrier();",
        ...[...tileLines("tileA", "input0", "start", steps, heads, keyDim), ...tileLines("tileB", "input4", "start", steps, heads, valueDim)].map((line) => `    ${line}`),
        `        if (lane < ${BLOCK}u) {`,
        "            var found = vec4f(0.0);",
        `            if (start + lane < ${steps}u) {`,
        `                found = stats[(b * ${steps}u + start + lane) * ${heads}u + h];`,
        "                if (found.y == 0.0) {",
        "                    hidden[turn] = 1u;",
        "                }",
        "            }",
        "            statistics[lane] = found;",
        "        }",
        "        workgroupBarrier();",
        // With the causal mask, steps before every position of the workgroup only weigh them where
        // they see nothing.
        "        let anyHidden = hidden[turn] != 0u;",
        "        if (lane == 0u) {",
        "            hidden[1u - turn] = 0u;",
        "        }",
        ...(causal ? [`        if (start + ${BLOCK}u <= first && !anyHidden) {`, "            continue;", "        }"] : []),
        // The rest is the subgroup's own: in registers, or in its rows of workgroup memory.
        ...(registers ? registerLines(type, geometry, [SQ, SG]) : blockLines()),
        "    }",
        "    subgroupBarrier();",
        ...writtenLines(Array.from({ "length": keyDim / T }, (_, kk) => `dk${kk}`), keyDim, SS, "result", `(b * ${sampleOf(geometry)}u + ${steps * heads * keyDim}u + (row * ${heads}u + h) * ${keyDim}u) / 8u`, `row < ${positions}u`),
        "    subgroupBarrier();",
        ...writtenLines(Array.from({ "length": valueDim / T }, (_, dd) => `dv${dd}`), valueDim, SS, "result", `(b * ${sampleOf(geometry)}u + ${(steps + positions) * heads * keyDim}u + (row * ${heads}u + h) * ${valueDim}u) / 8u`, `row < ${positions}u`),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * positions * heads, "inputs": [QUERY, KEY, VALUE, MASK, GRADIENT], "result": true };
}
