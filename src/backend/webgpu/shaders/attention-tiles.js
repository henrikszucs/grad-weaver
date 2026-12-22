// attention of float32 sequences on the GPU after FlashAttention-2, its two products by tiles in
// registers (attention.js gives each step an invocation, which uses each value it reads from
// workgroup memory once: 4 TFLOPS at GPT-2's 1,024 tokens): a workgroup of 128 invocations takes
// 64 steps of one head of one sample, their queries in workgroup memory, and walks over the
// positions a tile at a time, their keys and values loaded there too: 32 positions, or 16 where
// the device's workgroup memory holds no more (tileOf()). Invocation (ty, tx) of 16 x 8 works out
// the scores of its 4 steps (ty + 16 i) and of the tile's positions tx + 8 c (4 of 32, 2 of 16)
// from vec4s of the queries and keys, and holds its steps' results in vec4s tx + 8 u of the values:
// rows and columns apart, so that a subgroup's reads of workgroup memory fall on different banks.
// The 8 invocations of a step are neighbours in a subgroup, which find its largest score and its
// sum by shuffles, softmax kept online as attention.js keeps it; the weights go through workgroup
// memory, a vec4 of the 4 steps for each position, to be multiplied by the values. A hidden pair
// weighs nothing, and a step whose every position is hidden weighs every value alike, as attention.js's
// kernel does. With the causal mask, the walk ends at the workgroup's last step. Float32 sequences
// whose keys are of a multiple of 4 numbers up to 64 and values of 32 or 64 (attention's oneOp()),
// on a device whose subgroups shuffle, of a multiple of 8 invocations (those of a step stay in
// one), and that has the workgroup memory (workgroupBytes()): 42 KB for heads of 64 with tiles of
// 32 positions, 30 KB with tiles of 16 (WebGPU's 32 KB, lavapipe's), 26 KB for heads of 32.
// attentionDropout stays attention.js's. attention-tile-parts.js has what it shares with the
// gradient's kernel.

import { attentionGeometry } from "../../gpu/geometry.js";
import { shaderFor } from "../wgsl/index.js";
import { all, columnsOf, FOUR, indented, largestOf, loadLines, LOWEST, maskOf, products, range, shuffled, start, sumOf, TILES } from "./attention-tile-parts.js";

const [STEPS, LANES] = [64, 128];

/**
 * The workgroup memory of the kernel, in bytes, for keys and values of `keyDim` and `valueDim`
 * numbers and tiles of `tile` positions: the queries (64 rows of keyDim / 4 + 1 vec4s, one of
 * padding), a tile's keys (`tile` rows of as many), values (`tile` of valueDim / 4) and weights
 * (`tile` of 17).
 */
export const workgroupBytes = (keyDim, valueDim, tile = TILES[0]) => 16 * ((STEPS + tile) * (keyDim / 4 + 1) + tile * (valueDim / 4 + STEPS / 4 + 1));

// The positions of a tile on a device of `target`: the most whose workgroup memory it holds, or 0.
const tileOf = (keyDim, valueDim, { sharedPerBlock = 0 }) => TILES.find((tile) => sharedPerBlock >= workgroupBytes(keyDim, valueDim, tile)) ?? 0;

/** Whether the kernel takes an attention node on `device` (see the file's comment). */
export function attentionTilesTake(node, device) {
    const { keyDim, valueDim, steps, positions } = attentionGeometry(node);
    const { subgroupSize, shuffles } = device.target;
    return node.inputs[0].dtype === "float32" && keyDim % 4 === 0 && keyDim <= 64 && (valueDim === 32 || valueDim === 64)
        && steps > 0 && positions > 0 && shuffles === true && subgroupSize % 8 === 0 && tileOf(keyDim, valueDim, device.target) > 0;
}

/** The pass of a float32 attention node (see the file's comment). */
export function attentionTilesPasses(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const [K4, V4, SQ, SP] = [keyDim / 4, valueDim / 4, keyDim / 4 + 1, STEPS / 4 + 1];
    const OUTS = range(V4 / 8);
    const POSITIONS = tileOf(keyDim, valueDim, target);
    const COLUMNS = columnsOf(POSITIONS);
    const begin = start(shader, geometry, steps, STEPS, LANES);
    const mask = maskOf(geometry, "input3");
    const lines = [
        "@group(0) @binding(0) var<storage, read> input0: array<vec4f>;",
        "@group(0) @binding(1) var<storage, read> input1: array<vec4f>;",
        "@group(0) @binding(2) var<storage, read> input2: array<vec4f>;",
        `@group(0) @binding(3) var<storage, read> input3: array<${shader.layout("bool").storage}>;`,
        "@group(0) @binding(4) var<storage, read_write> output0: array<vec4f>;",
        "",
        `var<workgroup> queries: array<vec4f, ${STEPS * SQ}>;`,
        `var<workgroup> keys: array<vec4f, ${POSITIONS * SQ}>;`,
        `var<workgroup> values: array<vec4f, ${POSITIONS * V4}>;`,
        `var<workgroup> weights: array<vec4f, ${POSITIONS * SP}>;`,
        "",
        ...begin.lines,
        ...indented(loadLines("queries", "input0", "first", steps, heads, K4, STEPS, SQ, LANES), 1),
        // Its steps (the last for one past the sequence's end, whose result is not stored), their
        // largest scores so far, sums and results.
        ...FOUR.flatMap((i) => [
            `    let step${i} = first + ty + ${16 * i}u;`,
            `    let r${i} = min(step${i}, ${steps - 1}u);`,
            `    var largest${i} = ${LOWEST};`,
            `    var total${i} = 0.0;`,
            ...OUTS.map((u) => `    var out${i}_${u} = vec4f(0.0);`)
        ]),
        `    let end = ${causal ? `min(${positions}u, first + ${STEPS}u)` : `${positions}u`};`,
        ...mask.lines,
        `    for (var start = 0u; start < end; start += ${POSITIONS}u) {`,
        // Every invocation is done with the tiles before the next ones.
        "        workgroupBarrier();",
        ...indented(loadLines("keys", "input1", "start", positions, heads, K4, POSITIONS, SQ, LANES), 2),
        ...indented(loadLines("values", "input2", "start", positions, heads, V4, POSITIONS, V4, LANES), 2),
        "        workgroupBarrier();",
        ...indented(products("s", "queries", "keys", 16, SQ, K4, COLUMNS), 2),
        // The tile's positions of this invocation (the last for one past the end, for the mask).
        ...COLUMNS.flatMap((c) => [`        let p${c} = start + tx + ${8 * c}u;`, `        let pc${c} = min(p${c}, ${positions - 1}u);`]),
        // Each step's scores, LOWEST where hidden; its largest, its weights and their sum, over its 8 invocations.
        ...FOUR.flatMap((i) => [
            ...COLUMNS.map((c) => `        let a${i}_${c} = select(${LOWEST}, s${i}_${c}, ${all(`p${c} < end`, causal && `p${c} <= r${i}`, mask.allows(`r${i}`, `pc${c}`))});`),
            `        var tileLargest${i} = ${largestOf(COLUMNS.map((c) => `a${i}_${c}`))};`,
            ...indented(shuffled(`tileLargest${i}`, (a, b) => `max(${a}, ${b})`), 2),
            `        let newLargest${i} = max(largest${i}, tileLargest${i});`,
            `        let scale${i} = exp(largest${i} - newLargest${i});`,
            ...COLUMNS.map((c) => `        let w${i}_${c} = select(0.0, exp(a${i}_${c} - newLargest${i}), a${i}_${c} > ${LOWEST});`),
            `        var tileTotal${i} = ${sumOf(COLUMNS.map((c) => `w${i}_${c}`))};`,
            ...indented(shuffled(`tileTotal${i}`, (a, b) => `${a} + ${b}`), 2),
            `        total${i} = total${i} * scale${i} + tileTotal${i};`,
            `        largest${i} = newLargest${i};`,
            ...OUTS.map((u) => `        out${i}_${u} *= scale${i};`)
        ]),
        // The weights of the 4 steps at each of its positions, then the products with the values.
        ...COLUMNS.map((c) => `        weights[(tx + ${8 * c}u) * ${SP}u + ty] = vec4f(${FOUR.map((i) => `w${i}_${c}`).join(", ")});`),
        "        workgroupBarrier();",
        `        for (var j = 0u; j < ${POSITIONS}u; j++) {`,
        `            let w = weights[j * ${SP}u + ty];`,
        ...OUTS.map((u) => `            let v${u} = values[j * ${V4}u + tx + ${8 * u}u];`),
        ...FOUR.flatMap((i) => OUTS.map((u) => `            out${i}_${u} = fma(vec4f(w.${"xyzw"[i]}), v${u}, out${i}_${u});`)),
        "        }",
        "    }",
        // A step whose every position is hidden weighs every value alike; then each step's result.
        ...FOUR.flatMap((i) => [
            `    if (total${i} == 0.0) {`,
            `        for (var p = 0u; p < ${positions}u; p++) {`,
            ...OUTS.map((u) => `            out${i}_${u} += input2[((b * ${positions}u + p) * ${heads}u + h) * ${V4}u + tx + ${8 * u}u];`),
            "        }",
            `        total${i} = f32(${positions});`,
            "    }",
            `    if (step${i} < ${steps}u) {`,
            ...OUTS.map((u) => `        output0[((b * ${steps}u + step${i}) * ${heads}u + h) * ${V4}u + tx + ${8 * u}u] = out${i}_${u} / total${i};`),
            "    }"
        ]),
        "}"
    ];
    return { "passes": [{ "source": shader.source(lines), "workgroups": begin.workgroups, "count": batch * steps * heads }], "scratch": 0 };
}
