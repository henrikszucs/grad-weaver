// attentionGrad of float32 sequences on the GPU after FlashAttention-2's backward pass, its products
// by tiles in registers, in three passes (attention-grad.js of "webgpu" gives each step or position
// an invocation: 2 to 3 TFLOPS at GPT-2's 1,024 tokens). The first finds each step's statistics
// into scratch memory as attention-tiles.js walks (64 steps a workgroup, the positions 32 at a
// time): its largest score (LOWEST where it sees no position), the inverse of softmax's sum (of the
// positions, where it sees none) and the dot product of its result with its gradient. With them,
// a weight is exp(score - largest) / sum, and a score's gradient w (g . v - g . o), 0 where the
// pair is hidden. The second, the query's gradient: a workgroup of 64 invocations takes 32 steps
// (ty + 8 i) and walks over the positions a tile at a time (tx + 8 c), the scores' gradients going
// through workgroup memory for the product with the keys. The third (attention-keys-tiles.js), the
// key's and the value's gradients. No sum is shared by two workgroups. The result holds each
// sample's gradients of the query, the key and the value one after the other, as attentionGrad's
// decomposition lays them out. The second and third passes walk tiles of 32 rows, or of 16 where
// the device's workgroup memory holds no more (tileOf()): heads of 64 in WebGPU's 32 KB. Float32
// keys and values of 32 or 64 numbers, on a device whose subgroups shuffle, of a multiple of 8
// invocations, and that has the third pass's workgroup memory (keysBytes()); attentionDropoutGrad
// stays attention-grad.js's.

import { attentionGeometry } from "../../gpu/geometry.js";
import { shaderFor } from "../wgsl/index.js";
import { all, bindings, columnsOf, FOUR, GRADIENT, indented, KEY, loadLines, LOWEST, MASK, maskOf, OUTPUT, products, QUERY, range, sampleOf, shuffled, start, TILES, VALUE } from "./attention-tile-parts.js";
import { BLOCK, keysBytes, keysPass } from "./attention-keys-tiles.js";

// The rows of the tiles that the second and third passes walk on a device of `target`: the most
// whose workgroup memory it holds, or 0.
const tileOf = (keyDim, valueDim, { sharedPerBlock = 0 }) => TILES.find((tile) => sharedPerBlock >= keysBytes(keyDim, valueDim, tile)) ?? 0;

/** Whether the kernel takes an attentionGrad node on `device` (see the file's comment). */
export function attentionGradTilesTake(node, device) {
    const { keyDim, valueDim, steps, positions } = attentionGeometry(node);
    const { subgroupSize, shuffles } = device.target;
    return node.inputs[0].dtype === "float32" && [32, 64].includes(keyDim) && [32, 64].includes(valueDim)
        && steps > 0 && positions > 0 && shuffles === true && subgroupSize % 8 === 0 && tileOf(keyDim, valueDim, device.target) > 0;
}

// The first pass: each step's statistics, vec4f(largest, 1 / sum, g . o, 0), by a workgroup of 128
// invocations of 64 steps (ty + 16 i).
function statsPass(node, target) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const [K4, V4, SK] = [keyDim / 4, valueDim / 4, keyDim / 4 + 1];
    const inputs = [QUERY, KEY, MASK, OUTPUT, GRADIENT];
    const mask = maskOf(geometry, "input2");
    const begin = start(shader, geometry, steps, 64, 128);
    const lines = [
        ...bindings(shader, inputs, "read_write", false),
        "",
        `var<workgroup> queries: array<vec4f, ${64 * SK}>;`,
        `var<workgroup> keys: array<vec4f, ${BLOCK * SK}>;`,
        "",
        ...begin.lines,
        ...indented(loadLines("queries", "input0", "first", steps, heads, K4, 64, SK, 128), 1),
        ...FOUR.flatMap((i) => [`    let step${i} = first + ty + ${16 * i}u;`, `    let r${i} = min(step${i}, ${steps - 1}u);`, `    var largest${i} = ${LOWEST};`, `    var total${i} = 0.0;`]),
        `    let end = ${causal ? `min(${positions}u, first + 64u)` : `${positions}u`};`,
        ...mask.lines,
        `    for (var start = 0u; start < end; start += ${BLOCK}u) {`,
        "        workgroupBarrier();",
        ...indented(loadLines("keys", "input1", "start", positions, heads, K4, BLOCK, SK, 128), 2),
        "        workgroupBarrier();",
        ...indented(products("s", "queries", "keys", 16, SK, K4), 2),
        ...FOUR.flatMap((c) => [`        let p${c} = start + tx + ${8 * c}u;`, `        let pc${c} = min(p${c}, ${positions - 1}u);`]),
        // Softmax's largest score and sum kept online, as attention-tiles.js keeps them.
        ...FOUR.flatMap((i) => [
            ...FOUR.map((c) => `        let a${i}_${c} = select(${LOWEST}, s${i}_${c}, ${all(positions % BLOCK !== 0 && `p${c} < ${positions}u`, causal && `p${c} <= r${i}`, mask.allows(`r${i}`, `pc${c}`))});`),
            `        var tileLargest${i} = max(max(a${i}_0, a${i}_1), max(a${i}_2, a${i}_3));`,
            ...indented(shuffled(`tileLargest${i}`, (a, b) => `max(${a}, ${b})`), 2),
            `        let newLargest${i} = max(largest${i}, tileLargest${i});`,
            `        var tileTotal${i} = ${FOUR.map((c) => `select(0.0, exp(a${i}_${c} - newLargest${i}), a${i}_${c} > ${LOWEST})`).join(" + ")};`,
            ...indented(shuffled(`tileTotal${i}`, (a, b) => `${a} + ${b}`), 2),
            `        total${i} = total${i} * exp(largest${i} - newLargest${i}) + tileTotal${i};`,
            `        largest${i} = newLargest${i};`
        ]),
        "    }",
        // Each step's g . o, over its 8 invocations; a step that sees no position weighs every one alike.
        ...FOUR.flatMap((i) => [
            `    let at${i} = ((b * ${steps}u + r${i}) * ${heads}u + h) * ${V4}u + tx;`,
            `    var outputDot${i} = ${range(V4 / 8).map((u) => `dot(input4[at${i} + ${8 * u}u], input3[at${i} + ${8 * u}u])`).join(" + ")};`,
            ...indented(shuffled(`outputDot${i}`, (a, b) => `${a} + ${b}`), 1),
            `    if (total${i} == 0.0) {`,
            `        total${i} = f32(${positions});`,
            "    }",
            `    if (tx == 0u && step${i} < ${steps}u) {`,
            `        stats[(b * ${steps}u + step${i}) * ${heads}u + h] = vec4f(largest${i}, 1.0 / total${i}, outputDot${i}, 0.0);`,
            "    }"
        ]),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": begin.workgroups, "count": batch * steps * heads, inputs, "result": false };
}

// The second pass: the query's gradient, dq = the sum of dS k over the step's positions, which it
// walks `tile` at a time.
function queryPass(node, target, tile) {
    const shader = shaderFor(target);
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const [K4, V4, SK, SV] = [keyDim / 4, valueDim / 4, keyDim / 4 + 1, valueDim / 4 + 1];
    const inputs = [QUERY, KEY, VALUE, MASK, GRADIENT];
    const mask = maskOf(geometry, "input3");
    const begin = start(shader, geometry, steps, BLOCK, 64);
    const outs = range(K4 / 8);
    const columns = columnsOf(tile);
    const lines = [
        ...bindings(shader, inputs, "read", true),
        "",
        `var<workgroup> queries: array<vec4f, ${BLOCK * SK}>;`,
        `var<workgroup> gradients: array<vec4f, ${BLOCK * SV}>;`,
        `var<workgroup> keys: array<vec4f, ${tile * SK}>;`,
        `var<workgroup> values: array<vec4f, ${tile * SV}>;`,
        `var<workgroup> scoreGrads: array<vec4f, ${tile * 9}>;`,
        "",
        ...begin.lines,
        ...indented(loadLines("queries", "input0", "first", steps, heads, K4, BLOCK, SK, 64), 1),
        ...indented(loadLines("gradients", "input4", "first", steps, heads, V4, BLOCK, SV, 64), 1),
        ...FOUR.flatMap((i) => [
            `    let step${i} = first + ty + ${8 * i}u;`,
            `    let r${i} = min(step${i}, ${steps - 1}u);`,
            `    let stat${i} = stats[(b * ${steps}u + r${i}) * ${heads}u + h];`,
            ...outs.map((u) => `    var dq${i}_${u} = vec4f(0.0);`)
        ]),
        `    let end = ${causal ? `min(${positions}u, first + ${BLOCK}u)` : `${positions}u`};`,
        ...mask.lines,
        `    for (var start = 0u; start < end; start += ${tile}u) {`,
        "        workgroupBarrier();",
        ...indented(loadLines("keys", "input1", "start", positions, heads, K4, tile, SK, 64), 2),
        ...indented(loadLines("values", "input2", "start", positions, heads, V4, tile, SV, 64), 2),
        "        workgroupBarrier();",
        ...indented([...products("s", "queries", "keys", 8, SK, K4, columns), ...products("d", "gradients", "values", 8, SV, V4, columns)], 2),
        ...columns.flatMap((c) => [`        let p${c} = start + tx + ${8 * c}u;`, `        let pc${c} = min(p${c}, ${positions - 1}u);`]),
        // The scores' gradients of the 4 steps at each of its positions, then the products with the keys.
        ...FOUR.flatMap((i) => columns.map((c) => `        let e${i}_${c} = select(0.0, exp(s${i}_${c} - stat${i}.x) * stat${i}.y * (d${i}_${c} - stat${i}.z), ${all(positions % tile !== 0 && `p${c} < ${positions}u`, causal && `p${c} <= r${i}`, mask.allows(`r${i}`, `pc${c}`))});`)),
        ...columns.map((c) => `        scoreGrads[(tx + ${8 * c}u) * 9u + ty] = vec4f(${FOUR.map((i) => `e${i}_${c}`).join(", ")});`),
        "        workgroupBarrier();",
        `        for (var j = 0u; j < ${tile}u; j++) {`,
        "            let e = scoreGrads[j * 9u + ty];",
        ...outs.map((u) => `            let k${u} = keys[j * ${SK}u + tx + ${8 * u}u];`),
        ...FOUR.flatMap((i) => outs.map((u) => `            dq${i}_${u} = fma(vec4f(e.${"xyzw"[i]}), k${u}, dq${i}_${u});`)),
        "        }",
        "    }",
        ...FOUR.flatMap((i) => [
            `    if (step${i} < ${steps}u) {`,
            ...outs.map((u) => `        result[(b * ${sampleOf(geometry)}u + (step${i} * ${heads}u + h) * ${keyDim}u) / 4u + tx + ${8 * u}u] = dq${i}_${u};`),
            "    }"
        ]),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": begin.workgroups, "count": batch * steps * heads, inputs, "result": true };
}

/** attentionGrad's passes by tiles, and the scratch memory of the statistics. */
export function attentionGradTilesPasses(node, target) {
    const { batch, steps, heads, keyDim, valueDim } = attentionGeometry(node);
    const tile = tileOf(keyDim, valueDim, target);
    return {
        "passes": [statsPass(node, target), queryPass(node, target, tile), keysPass(node, target, tile)],
        "scratch": Math.max(1, batch * steps * heads) * 16
    };
}
