// attention of float32 sequences on the GPU after FlashAttention-2, its two products by tiles in
// registers (attention.js gives each step an invocation, which uses each value it reads from
// workgroup memory once: 4 TFLOPS at GPT-2's 1,024 tokens): a workgroup of 128 invocations takes
// 64 steps of one head of one sample, their queries in workgroup memory, and walks over the
// positions 32 at a time, their keys and values loaded there too. Invocation (ty, tx) of 16 x 8
// works out the scores of its 4 steps (ty + 16 i) and the tile's 4 positions (tx + 8 c) from vec4s
// of the queries and keys, and holds its steps' results in vec4s tx + 8 u of the values: rows and
// columns apart, so that a subgroup's reads of workgroup memory fall on different banks. The 8
// invocations of a step are neighbours in a subgroup of 32, which find its largest score and its
// sum by shuffles, softmax kept online as attention.js keeps it; the weights go through workgroup
// memory, a vec4 of the 4 steps for each position, to be multiplied by the values. A hidden pair
// weighs nothing, and a step whose every position is hidden weighs every value alike, as attention.js's
// kernel does. With the causal mask, the walk ends at the workgroup's last step. Float32 sequences
// whose keys are of a multiple of 4 numbers up to 64 and values of 32 or 64 (attention's fusesWell()),
// on a device with subgroups of 32 and WORKGROUP_BYTES of workgroup memory; attentionDropout
// stays attention.js's.

import { attentionGeometry } from "../../gpu/geometry.js";
import { gridFor, shaderFor } from "../../webgpu/wgsl/index.js";
import { all, maskOf } from "./attention-parts.js";

const [STEPS, POSITIONS, LANES, SPREAD] = [64, 32, 128, 8];
const HIDDEN = "-3.0e38";
const range = (count) => Array.from({ "length": count }, (_, index) => index);
const [ROWS, COLUMNS] = [range(4), range(4)];

// The workgroup memory it takes at most, keys and values of 64: the queries (64 rows of 17 vec4s,
// one of padding), a tile's keys (32 of 17), values (32 of 16) and weights (32 of 17).
export const WORKGROUP_BYTES = 16 * (STEPS * 17 + POSITIONS * 17 + POSITIONS * 16 + POSITIONS * 17);

/** Whether the kernel takes an attention node on `device` (see the file's comment). */
export function attentionTilesTake(node, device) {
    const { keyDim, valueDim } = attentionGeometry(node);
    const { subgroupSize, sharedPerBlock = 0 } = device.target;
    return node.inputs[0].dtype === "float32" && keyDim % 4 === 0 && keyDim <= 64 && (valueDim === 32 || valueDim === 64)
        && subgroupSize === 32 && sharedPerBlock >= WORKGROUP_BYTES;
}

// Lines that load `count` vec4s of rows `width` vec4s wide of a sequence (`input`, [batch, length,
// heads, width]) from row `from` into `tile`, rows `stride` apart: zeros past its `length`.
function loadLines(tile, input, from, length, heads, width, count, stride) {
    return [
        `for (var i = lane; i < ${count * width}u; i += ${LANES}u) {`,
        `    let at = ${from} + i / ${width}u;`,
        `    let read = ${input}[((b * ${length}u + min(at, ${length - 1}u)) * ${heads}u + h) * ${width}u + i % ${width}u];`,
        `    ${tile}[(i / ${width}u) * ${stride}u + i % ${width}u] = select(vec4f(0.0), read, at < ${length}u);`,
        "}"
    ];
}

/** The pass of a float32 attention node (see the file's comment). */
export function attentionTilesPasses(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const [K4, V4, SQ, SP] = [keyDim / 4, valueDim / 4, keyDim / 4 + 1, STEPS / 4 + 1];
    const OUTS = range(V4 / SPREAD);
    const parts = Math.ceil(steps / STEPS);
    const blocks = batch * heads * parts;
    const grid = gridFor(blocks, 1, shader.maxWorkgroups);
    const mask = maskOf(geometry, "input3");
    const shuffled = (name, combine) => [1, 2, 4].map((mask) => `${name} = ${combine(name, `subgroupShuffleXor(${name}, ${mask}u)`)};`);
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
        `@compute @workgroup_size(${LANES})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {",
        `    let block = group.x + group.y * ${grid.stride}u;`,
        `    if (block >= ${blocks}u) {`,
        "        return;",
        "    }",
        `    let h = (block / ${parts}u) % ${heads}u;`,
        `    let b = block / ${parts * heads}u;`,
        `    let first = (block % ${parts}u) * ${STEPS}u;`,
        `    let ty = lane / ${SPREAD}u;`,
        `    let tx = lane % ${SPREAD}u;`,
        ...loadLines("queries", "input0", "first", steps, heads, K4, STEPS, SQ).map((line) => `    ${line}`),
        // Its steps (the last for one past the sequence's end, whose result is not stored), their
        // largest scores so far, sums and results.
        ...ROWS.flatMap((i) => [
            `    let step${i} = first + ty + ${16 * i}u;`,
            `    let r${i} = min(step${i}, ${steps - 1}u);`,
            `    var largest${i} = ${HIDDEN};`,
            `    var total${i} = 0.0;`,
            ...OUTS.map((u) => `    var out${i}_${u} = vec4f(0.0);`)
        ]),
        `    let end = ${causal ? `min(${positions}u, first + ${STEPS}u)` : `${positions}u`};`,
        ...mask.lines,
        `    for (var start = 0u; start < end; start += ${POSITIONS}u) {`,
        // Every invocation is done with the tiles before the next ones.
        "        workgroupBarrier();",
        ...loadLines("keys", "input1", "start", positions, heads, K4, POSITIONS, SQ).map((line) => `        ${line}`),
        ...loadLines("values", "input2", "start", positions, heads, V4, POSITIONS, V4).map((line) => `        ${line}`),
        "        workgroupBarrier();",
        ...ROWS.flatMap((i) => COLUMNS.map((c) => `        var s${i}_${c} = 0.0;`)),
        `        for (var k = 0u; k < ${K4}u; k++) {`,
        ...ROWS.map((i) => `            let q${i} = queries[(ty + ${16 * i}u) * ${SQ}u + k];`),
        ...COLUMNS.map((c) => `            let k${c} = keys[(tx + ${8 * c}u) * ${SQ}u + k];`),
        ...ROWS.flatMap((i) => COLUMNS.map((c) => `            s${i}_${c} += dot(q${i}, k${c});`)),
        "        }",
        // The tile's positions of this invocation (the last for one past the end, for the mask).
        ...COLUMNS.flatMap((c) => [`        let p${c} = start + tx + ${8 * c}u;`, `        let pc${c} = min(p${c}, ${positions - 1}u);`]),
        // Each step's scores, HIDDEN where hidden; its largest, its weights and their sum, over its 8 invocations.
        ...ROWS.flatMap((i) => [
            ...COLUMNS.map((c) => `        let a${i}_${c} = select(${HIDDEN}, s${i}_${c}, ${all(`p${c} < end`, causal && `p${c} <= r${i}`, mask.allows(`r${i}`, `pc${c}`))});`),
            `        var tileLargest${i} = max(max(a${i}_0, a${i}_1), max(a${i}_2, a${i}_3));`,
            ...shuffled(`tileLargest${i}`, (a, b) => `max(${a}, ${b})`).map((line) => `        ${line}`),
            `        let newLargest${i} = max(largest${i}, tileLargest${i});`,
            `        let scale${i} = exp(largest${i} - newLargest${i});`,
            ...COLUMNS.map((c) => `        let w${i}_${c} = select(0.0, exp(a${i}_${c} - newLargest${i}), a${i}_${c} > ${HIDDEN});`),
            `        var tileTotal${i} = (w${i}_0 + w${i}_1) + (w${i}_2 + w${i}_3);`,
            ...shuffled(`tileTotal${i}`, (a, b) => `${a} + ${b}`).map((line) => `        ${line}`),
            `        total${i} = total${i} * scale${i} + tileTotal${i};`,
            `        largest${i} = newLargest${i};`,
            ...OUTS.map((u) => `        out${i}_${u} *= scale${i};`)
        ]),
        // The weights of the 4 steps at each of its positions, then the products with the values.
        ...COLUMNS.map((c) => `        weights[(tx + ${8 * c}u) * ${SP}u + ty] = vec4f(${ROWS.map((i) => `w${i}_${c}`).join(", ")});`),
        "        workgroupBarrier();",
        `        for (var j = 0u; j < ${POSITIONS}u; j++) {`,
        `            let w = weights[j * ${SP}u + ty];`,
        ...OUTS.map((u) => `            let v${u} = values[j * ${V4}u + tx + ${8 * u}u];`),
        ...ROWS.flatMap((i) => OUTS.map((u) => `            out${i}_${u} = fma(vec4f(w.${"xyzw"[i]}), v${u}, out${i}_${u});`)),
        "        }",
        "    }",
        // A step whose every position is hidden weighs every value alike; then each step's result.
        ...ROWS.flatMap((i) => [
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
    return { "passes": [{ "source": shader.source(lines), "workgroups": grid.workgroups, "count": batch * steps * heads }], "scratch": 0 };
}
