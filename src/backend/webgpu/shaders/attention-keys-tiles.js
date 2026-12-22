// The third pass of attentionGrad of float32 by tiles (attention-grad-tiles.js): the gradients of the
// key and the value, a workgroup of 64 invocations per 32 positions of one head of one sample
// (ty + 8 i), whose keys and values it holds in workgroup memory, walking over the steps a tile at
// a time (tx + 8 c; a tile of 32 or 16, as the second pass's): their queries, the gradients of
// their results and their statistics loaded there too. Each invocation works out its pairs' scores
// (k q) and the gradients of their weights (v g), from which their weights and the scores'
// gradients, which go through workgroup memory, a vec4 of the 4 positions for each step, for the
// products with the gradients of the results (dv) and with the queries (dk). A step that sees no
// position weighs every position alike: it adds 1 / positions of its gradient to every value's,
// and nothing to the key's. With the causal mask, the steps before the block's first position see
// none of its positions, and count only where they see nothing at all: the walk starts at the
// block's first position where none of them does, which a mask of one value tells at once (true),
// and the statistics of those steps otherwise.

import { attentionGeometry } from "../../gpu/geometry.js";
import { shaderFor } from "../wgsl/index.js";
import { all, bindings, columnsOf, FOUR, GRADIENT, indented, KEY, loadLines, LOWEST, MASK, maskOf, products, QUERY, range, sampleOf, start, TILES, VALUE } from "./attention-tile-parts.js";

// The rows of a block of positions, and of a block of steps in the other passes.
export const BLOCK = 32;

/**
 * The workgroup memory of the pass, in bytes, for keys and values of `keyDim` and `valueDim`
 * numbers and tiles of `tile` steps, the most of the gradient's three: the block's keys and values
 * and a tile's queries and gradients (32 and `tile` rows of keyDim / 4 + 1 and valueDim / 4 + 1
 * vec4s, one of padding), the tile's statistics (`tile`), its weights and scores' gradients (`tile`
 * of 9), and a flag (walkStart()). 44 KB for heads of 64 with tiles of 32, 31 KB with tiles of 16,
 * 28 KB for heads of 32.
 */
export const keysBytes = (keyDim, valueDim, tile = TILES[0]) => 16 * ((BLOCK + tile) * (keyDim / 4 + valueDim / 4 + 2) + tile + 2 * tile * 9) + 4;

// Where the walk over the steps starts (see the file's comment): { lines, from }, the lines that
// find out whether a step before the block sees nothing (into the workgroup's `unseen`, read alike
// by every invocation as `shader` reads it: the walk's barriers depend on it).
function walkStart({ causal, maskShape, steps, heads }, shader) {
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
        "from": `select(first, 0u, ${shader.uniformLoad?.("unseen") ?? "unseen"} != 0u)`
    };
}

/** The third pass of attentionGrad by tiles, its walk over the steps `tile` at a time (see the file's comment). */
export function keysPass(node, target, tile) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const [K4, V4, SK, SV] = [keyDim / 4, valueDim / 4, keyDim / 4 + 1, valueDim / 4 + 1];
    const inputs = [QUERY, KEY, VALUE, MASK, GRADIENT];
    const mask = maskOf(geometry, "input3");
    const begin = start(shader, geometry, positions, BLOCK, 64);
    const [keyOuts, valueOuts] = [range(K4 / 8), range(V4 / 8)];
    const walk = walkStart(geometry, shader);
    const sample = sampleOf(geometry);
    const columns = columnsOf(tile);
    const lines = [
        ...bindings(shader, inputs, "read", true),
        "",
        `var<workgroup> keys: array<vec4f, ${BLOCK * SK}>;`,
        `var<workgroup> values: array<vec4f, ${BLOCK * SV}>;`,
        `var<workgroup> queries: array<vec4f, ${tile * SK}>;`,
        `var<workgroup> gradients: array<vec4f, ${tile * SV}>;`,
        `var<workgroup> statistics: array<vec4f, ${tile}>;`,
        `var<workgroup> weights: array<vec4f, ${tile * 9}>;`,
        `var<workgroup> scoreGrads: array<vec4f, ${tile * 9}>;`,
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
        `    for (var start = ${walk.from}; start < ${steps}u; start += ${tile}u) {`,
        "        workgroupBarrier();",
        ...indented(loadLines("queries", "input0", "start", steps, heads, K4, tile, SK, 64), 2),
        ...indented(loadLines("gradients", "input4", "start", steps, heads, V4, tile, SV, 64), 2),
        // The statistics of the steps, zeros past the end: such a step weighs nothing.
        `        if (lane < ${tile}u) {`,
        `            let read = stats[(b * ${steps}u + min(start + lane, ${steps - 1}u)) * ${heads}u + h];`,
        `            statistics[lane] = select(vec4f(0.0), read, start + lane < ${steps}u);`,
        "        }",
        "        workgroupBarrier();",
        ...indented([...products("s", "keys", "queries", 8, SK, K4, columns), ...products("d", "values", "gradients", 8, SV, V4, columns)], 2),
        ...columns.flatMap((c) => [
            `        let t${c} = start + tx + ${8 * c}u;`,
            `        let tr${c} = min(t${c}, ${steps - 1}u);`,
            `        let stat${c} = statistics[tx + ${8 * c}u];`,
            `        let alike${c} = select(0.0, stat${c}.y, stat${c}.x == ${LOWEST});`
        ]),
        // Each pair's weight and its score's gradient; a hidden pair's weight is its step's alike one.
        ...FOUR.flatMap((i) => columns.flatMap((c) => [
            `        let allowed${i}_${c} = ${all(steps % tile !== 0 && `t${c} < ${steps}u`, causal && `p${i} <= t${c}`, mask.allows(`tr${c}`, `pr${i}`))};`,
            `        let w${i}_${c} = select(alike${c}, exp(s${i}_${c} - stat${c}.x) * stat${c}.y, allowed${i}_${c});`,
            `        let e${i}_${c} = select(0.0, w${i}_${c} * (d${i}_${c} - stat${c}.z), allowed${i}_${c});`
        ])),
        ...columns.flatMap((c) => [
            `        weights[(tx + ${8 * c}u) * 9u + ty] = vec4f(${FOUR.map((i) => `w${i}_${c}`).join(", ")});`,
            `        scoreGrads[(tx + ${8 * c}u) * 9u + ty] = vec4f(${FOUR.map((i) => `e${i}_${c}`).join(", ")});`
        ]),
        "        workgroupBarrier();",
        `        for (var j = 0u; j < ${tile}u; j++) {`,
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
