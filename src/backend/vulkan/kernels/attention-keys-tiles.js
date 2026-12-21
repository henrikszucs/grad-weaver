// The third pass of attentionGrad of float32 by tiles (attention-grad-tiles.js): the gradients of the
// key and the value, a workgroup of 64 invocations per 32 positions of one head of one sample
// (ty + 8 i), whose keys and values it holds in workgroup memory, walking over the steps 32 at a
// time (tx + 8 c): their queries, the gradients of their results and their statistics loaded there
// too. Each invocation works out its 4 x 4 pairs' scores (k q) and the gradients of their weights
// (v g), from which their weights and the scores' gradients, which go through workgroup memory, a
// vec4 of the 4 positions for each step, for the products with the gradients of the results (dv)
// and with the queries (dk). A step that sees no position weighs every position alike: it adds
// 1 / positions of its gradient to every value's, and nothing to the key's. With the causal mask,
// the steps before the block's first position see none of its positions, and count only where
// they see nothing at all: the walk starts at the block's first position where none of them does,
// which a mask of one value tells at once (true), and the statistics of those steps otherwise.

import { attentionGeometry } from "../../gpu/geometry.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { all, GRADIENT, KEY, MASK, maskOf, QUERY, sampleOf, VALUE } from "./attention-parts.js";
import { bindings, FOUR, indented, loadLines, LOWEST, products, range, start } from "./attention-tile-parts.js";

// The rows of a block of positions, and of a tile of steps (and of positions, in the other passes).
export const BLOCK = 32;

/**
 * The workgroup memory of the pass, in bytes, for keys and values of `keyDim` and `valueDim`
 * numbers, the most of the gradient's three: the block's keys and values and a tile's queries and
 * gradients (32 rows of keyDim / 4 + 1 and valueDim / 4 + 1 vec4s, one of padding), the tile's
 * statistics (32), its weights and scores' gradients (32 of 9), and a flag (walkStart()). 44 KB for
 * heads of 64, 28 KB for those of 32.
 */
export const keysBytes = (keyDim, valueDim) => 16 * (2 * BLOCK * (keyDim / 4 + valueDim / 4 + 2) + BLOCK + 2 * BLOCK * 9) + 4;

// Where the walk over the steps starts (see the file's comment): { lines, from }, the lines that
// find out whether a step before the block sees nothing (into the workgroup's `unseen`).
function walkStart({ causal, maskShape, steps, heads }) {
    if (!causal) {
        return { "lines": [], "from": "0u" };
    }
    if (maskShape.every((size) => size === 1)) {
        return { "lines": [], "from": "select(0u, first, visible)" };
    }
    return {
        "lines": [
            "    if (lane == 0u) {",
            "        unseen = 0u;",
            "    }",
            "    workgroupBarrier();",
            `    for (var t = lane; t < min(first, ${steps}u); t += 64u) {`,
            `        if (stats[(b * ${steps}u + t) * ${heads}u + h].x == ${LOWEST}) {`,
            "            unseen = 1u;",
            "        }",
            "    }",
            "    workgroupBarrier();"
        ],
        "from": "select(first, 0u, unseen != 0u)"
    };
}

/** The third pass of attentionGrad by tiles (see the file's comment). */
export function keysPass(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const [K4, V4, SK, SV] = [keyDim / 4, valueDim / 4, keyDim / 4 + 1, valueDim / 4 + 1];
    const inputs = [QUERY, KEY, VALUE, MASK, GRADIENT];
    const mask = maskOf(geometry, "input3");
    const begin = start(shader, geometry, positions, BLOCK, 64);
    const [keyOuts, valueOuts] = [range(K4 / 8), range(V4 / 8)];
    const walk = walkStart(geometry);
    const sample = sampleOf(geometry);
    const lines = [
        ...bindings(shader, inputs, "read", true),
        "",
        `var<workgroup> keys: array<vec4f, ${BLOCK * SK}>;`,
        `var<workgroup> values: array<vec4f, ${BLOCK * SV}>;`,
        `var<workgroup> queries: array<vec4f, ${BLOCK * SK}>;`,
        `var<workgroup> gradients: array<vec4f, ${BLOCK * SV}>;`,
        `var<workgroup> statistics: array<vec4f, ${BLOCK}>;`,
        `var<workgroup> weights: array<vec4f, ${BLOCK * 9}>;`,
        `var<workgroup> scoreGrads: array<vec4f, ${BLOCK * 9}>;`,
        ...(walk.lines.length > 0 ? ["var<workgroup> unseen: u32;"] : []),
        "",
        ...begin.lines,
        ...indented(loadLines("keys", "input1", "first", positions, heads, K4, BLOCK, SK, 64), 1),
        ...indented(loadLines("values", "input2", "first", positions, heads, V4, BLOCK, SV, 64), 1),
        // Its positions (the last for one past the sequence's end, whose gradients are not stored).
        ...FOUR.flatMap((i) => [
            `    let p${i} = first + ty + ${8 * i}u;`,
            `    let pr${i} = min(p${i}, ${positions - 1}u);`,
            ...keyOuts.map((u) => `    var dk${i}_${u} = vec4f(0.0);`),
            ...valueOuts.map((u) => `    var dv${i}_${u} = vec4f(0.0);`)
        ]),
        ...mask.lines,
        ...walk.lines,
        `    for (var start = ${walk.from}; start < ${steps}u; start += ${BLOCK}u) {`,
        "        workgroupBarrier();",
        ...indented(loadLines("queries", "input0", "start", steps, heads, K4, BLOCK, SK, 64), 2),
        ...indented(loadLines("gradients", "input4", "start", steps, heads, V4, BLOCK, SV, 64), 2),
        // The statistics of the steps, zeros past the end: such a step weighs nothing.
        `        if (lane < ${BLOCK}u) {`,
        `            let read = stats[(b * ${steps}u + min(start + lane, ${steps - 1}u)) * ${heads}u + h];`,
        `            statistics[lane] = select(vec4f(0.0), read, start + lane < ${steps}u);`,
        "        }",
        "        workgroupBarrier();",
        ...indented([...products("s", "keys", "queries", 8, SK, K4), ...products("d", "values", "gradients", 8, SV, V4)], 2),
        ...FOUR.flatMap((c) => [
            `        let t${c} = start + tx + ${8 * c}u;`,
            `        let tr${c} = min(t${c}, ${steps - 1}u);`,
            `        let stat${c} = statistics[tx + ${8 * c}u];`,
            `        let alike${c} = select(0.0, stat${c}.y, stat${c}.x == ${LOWEST});`
        ]),
        // Each pair's weight and its score's gradient; a hidden pair's weight is its step's alike one.
        ...FOUR.flatMap((i) => FOUR.flatMap((c) => [
            `        let allowed${i}_${c} = ${all(steps % BLOCK !== 0 && `t${c} < ${steps}u`, causal && `p${i} <= t${c}`, mask.allows(`tr${c}`, `pr${i}`))};`,
            `        let w${i}_${c} = select(alike${c}, exp(s${i}_${c} - stat${c}.x) * stat${c}.y, allowed${i}_${c});`,
            `        let e${i}_${c} = select(0.0, w${i}_${c} * (d${i}_${c} - stat${c}.z), allowed${i}_${c});`
        ])),
        ...FOUR.flatMap((c) => [
            `        weights[(tx + ${8 * c}u) * 9u + ty] = vec4f(${FOUR.map((i) => `w${i}_${c}`).join(", ")});`,
            `        scoreGrads[(tx + ${8 * c}u) * 9u + ty] = vec4f(${FOUR.map((i) => `e${i}_${c}`).join(", ")});`
        ]),
        "        workgroupBarrier();",
        `        for (var j = 0u; j < ${BLOCK}u; j++) {`,
        "            let w = weights[j * 9u + ty];",
        "            let e = scoreGrads[j * 9u + ty];",
        ...valueOuts.map((u) => `            let g${u} = gradients[j * ${SV}u + tx + ${8 * u}u];`),
        ...keyOuts.map((u) => `            let q${u} = queries[j * ${SK}u + tx + ${8 * u}u];`),
        ...FOUR.flatMap((i) => [
            ...valueOuts.map((u) => `            dv${i}_${u} = fma(vec4f(w.${"xyzw"[i]}), g${u}, dv${i}_${u});`),
            ...keyOuts.map((u) => `            dk${i}_${u} = fma(vec4f(e.${"xyzw"[i]}), q${u}, dk${i}_${u});`)
        ]),
        "        }",
        "    }",
        ...FOUR.flatMap((i) => [
            `    if (p${i} < ${positions}u) {`,
            ...keyOuts.map((u) => `        result[(b * ${sample}u + ${steps * heads * keyDim}u + (p${i} * ${heads}u + h) * ${keyDim}u) / 4u + tx + ${8 * u}u] = dk${i}_${u};`),
            ...valueOuts.map((u) => `        result[(b * ${sample}u + ${(steps + positions) * heads * keyDim}u + (p${i} * ${heads}u + h) * ${valueDim}u) / 4u + tx + ${8 * u}u] = dv${i}_${u};`),
            "    }"
        ]),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": begin.workgroups, "count": batch * positions * heads, inputs, "result": true };
}
