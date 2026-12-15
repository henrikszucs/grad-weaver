// The kernel of attentionGrad (ops/definitions/composite/attention-grad.js) on the GPU, for
// float32, in four passes made of the parts of attention.js. The first finds each step's
// statistics into scratch memory: the largest score, softmax's sum, and the dot product of the
// result with its gradient. With them, each later pass finds a weight from its score, w =
// exp(score - largest) / sum, and the gradient of a score as w (g . v - g . o). The query's
// gradient walks over the positions, as attention does; the key's and the value's walk over the
// steps, a tile of their queries, gradients and statistics at a time. They write one result: each
// sample's gradients of the query, the key and the value, one after the other. With dropout
// (attentionDropoutGrad), the first pass also draws, writing which pairs are dropped as bits after
// the statistics (attention-dropout.js), and the gradient of a score is w (d - g . o), d being
// g . v scaled where the pair is kept and 0 where it is dropped; the value's gradient takes what
// dropout keeps of each weight.

import { gradientSizes } from "../../../ops/definitions/composite/attention.js";
import { attentionGeometry, HIDDEN } from "../../gpu/geometry.js";
import { shaderFor } from "../wgsl/index.js";
import { accumulators, addLines, declarations, dotLines, indent, maskAllows, onlineSoftmax, positionsWalk, prologue, registers, rowAt, storeLines, tileLoad, tileRows, vec4s } from "./attention.js";
import { bitAt, BITS, droppedBit, dropoutConstants, dropoutFunctions, drawLines, kept } from "./attention-dropout.js";

// The inputs of attentionGrad, and of attentionDropoutGrad, which takes the step before the result.
const [QUERY, KEY, VALUE, MASK, STEP] = [0, 1, 2, 3, 4];
const OUTPUT = (dropout) => (dropout ? 5 : 4);
const GRADIENT = (dropout) => (dropout ? 6 : 5);

// What a pass needs of the dropout of `node`, or null without: where the bits start in scratch
// memory (after a vec4 of statistics for each step), and the vec4u of bits each step has.
function dropoutOf(node) {
    if (node.op !== "attentionDropoutGrad") {
        return null;
    }
    const { batch, steps, heads, positions } = attentionGeometry(node);
    return { "bitsAt": batch * steps * heads, "chunks": Math.ceil(positions / BITS) };
}

// A step's statistics at `at` read and written: with dropout, as the bits of their floats.
const statAt = (dropout, at) => (dropout ? `bitcast<vec4f>(stats[${at}])` : `stats[${at}]`);
const setStat = (dropout, at, value) => `stats[${at}] = ${dropout ? `bitcast<vec4u>(${value})` : value};`;

// Where row `index` of head h of sample b of a gradient starts in the result, the gradients of a
// sample starting at `offset` within its part.
function resultAt(node, index, offset, size) {
    const { heads } = attentionGeometry(node);
    const sample = gradientSizes(...node.inputs.slice(0, 3).map((input) => input.shape)).reduce((a, b) => a + b);
    return `b * ${sample}u + ${offset}u + (${index} * ${heads}u + h) * ${size}u`;
}

// The first pass: each step's statistics, as the vec4 (largest, sum, g . o, 0).
function statsPass(node, target) {
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim } = geometry;
    const dropout = dropoutOf(node);
    const [OUT, GRAD] = [OUTPUT(dropout), GRADIENT(dropout)];
    const inputs = dropout ? [QUERY, KEY, MASK, STEP, OUT, GRAD] : [QUERY, KEY, MASK, OUT, GRAD];
    const buffer = (index) => `input${inputs.indexOf(index)}`;
    const shader = shaderFor(target);
    const rows = tileRows(vec4s(keyDim));
    const start = prologue(shader, geometry, steps);
    const pair = [...dotLines("score", "q", "keys", `t * ${vec4s(keyDim)}u`, keyDim), ...onlineSoftmax([])];
    const lines = [
        ...declarations(shader, node, inputs, "read_write", false),
        ...(dropout ? ["", dropoutFunctions(buffer(STEP))] : []),
        "",
        `var<workgroup> keys: array<vec4f, ${rows * vec4s(keyDim)}>;`,
        "",
        ...start.lines,
        `    let qAt = ${rowAt("r", steps, heads, keyDim)};`,
        ...indent([...registers("q", buffer(QUERY), "qAt", keyDim), "var largest = 0.0;", "var sum = 0.0;", "var seen = false;"], 1),
        ...positionsWalk(geometry, [["keys", buffer(KEY), keyDim]], rows, buffer(MASK), pair),
        "    if (!inside) {",
        "        return;",
        "    }",
        ...(dropout ? indent(drawLines(geometry, rowAt("row", steps, heads, 1), dropout.bitsAt), 1) : []),
        "    if (!seen) {",
        "        // Every position hidden: all scores are MASKED, the largest too, and all weigh alike.",
        `        largest = ${HIDDEN};`,
        `        sum = f32(${positions});`,
        "    }",
        `    let oAt = ${rowAt("row", steps, heads, valueDim)};`,
        "    var outputDot = 0.0;",
        `    for (var d = 0u; d < ${valueDim}u; d++) {`,
        `        outputDot += ${buffer(GRAD)}[oAt + d] * ${buffer(OUT)}[oAt + d];`,
        "    }",
        `    ${setStat(dropout, rowAt("row", steps, heads, 1), "vec4f(largest, sum, outputDot, 0.0)")}`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads, inputs, "result": false };
}

// The query's gradient: for each step, the sum over its positions of the score's gradient times
// the key.
function queryPass(node, target) {
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, valueDim } = geometry;
    const dropout = dropoutOf(node);
    const GRAD = GRADIENT(dropout);
    const inputs = [QUERY, KEY, VALUE, MASK, GRAD];
    const buffer = (index) => `input${inputs.indexOf(index)}`;
    const shader = shaderFor(target);
    const rows = tileRows(vec4s(keyDim) + vec4s(valueDim));
    const start = prologue(shader, geometry, steps);
    const pair = [
        ...dotLines("score", "q", "keys", `t * ${vec4s(keyDim)}u`, keyDim),
        ...dotLines("product", "g", "values", `t * ${vec4s(valueDim)}u`, valueDim),
        `let grad = exp(score - stat.x) / stat.y * (${dropout ? kept("product", bitAt("bits", "j")) : "product"} - stat.z);`,
        ...addLines("acc", "grad", (c) => `keys[t * ${vec4s(keyDim)}u + ${c}u]`, keyDim)
    ];
    const lines = [
        ...declarations(shader, node, inputs, "read"),
        "",
        `var<workgroup> keys: array<vec4f, ${rows * vec4s(keyDim)}>;`,
        `var<workgroup> values: array<vec4f, ${rows * vec4s(valueDim)}>;`,
        "",
        ...start.lines,
        ...indent([
            `let qAt = ${rowAt("r", steps, heads, keyDim)};`,
            `let gAt = ${rowAt("r", steps, heads, valueDim)};`,
            ...registers("q", buffer(QUERY), "qAt", keyDim),
            ...registers("g", buffer(GRAD), "gAt", valueDim),
            `let stat = ${statAt(dropout, rowAt("r", steps, heads, 1))};`,
            ...(dropout ? [`let bits = ${dropout.bitsAt}u + ${rowAt("r", steps, heads, 1)} * ${dropout.chunks}u;`] : []),
            ...accumulators("acc", keyDim)
        ], 1),
        ...positionsWalk(geometry, [["keys", buffer(KEY), keyDim], ["values", buffer(VALUE), valueDim]], rows, buffer(MASK), pair),
        "    if (inside) {",
        `        let at = ${resultAt(node, "row", 0, keyDim)};`,
        ...indent(storeLines("acc", "result", "at", keyDim), 2),
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads, inputs, "result": true };
}

/**
 * The key's or the value's gradient (`ofKey`): for each position, a sum over the steps, which the
 * pass walks a tile of their queries, gradients and statistics at a time. The key's: of each pair
 * the step may look at, the score's gradient times the query. The value's: of each pair, the
 * weight times the step's gradient; a hidden pair weighs nothing, but where a step may look at no
 * position, all its scores are MASKED, the largest too, and its weights are alike.
 */
function positionPass(node, target, ofKey) {
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const dropout = dropoutOf(node);
    const GRAD = GRADIENT(dropout);
    const inputs = ofKey ? [QUERY, KEY, VALUE, MASK, GRAD] : [QUERY, KEY, MASK, GRAD];
    const buffer = (index) => `input${inputs.indexOf(index)}`;
    const shader = shaderFor(target);
    const rows = tileRows(vec4s(keyDim) + vec4s(valueDim) + (dropout ? 2 : 1));
    // With dropout, what it keeps of a weight, from the bits of the tile's step t.
    const share = (weight) => (dropout ? kept(weight, droppedBit("drops[t]", "row")) : weight);
    const start = prologue(shader, geometry, positions);
    const allowed = `${causal ? "row <= i && " : ""}${maskAllows(geometry, buffer(MASK), "i", "row")}`;
    const score = dotLines("score", "k", "queries", `t * ${vec4s(keyDim)}u`, keyDim);
    const pair = ofKey
        ? [
            `if (!(${allowed})) {`,
            "    continue;",
            "}",
            ...score,
            ...dotLines("product", "v", "gradients", `t * ${vec4s(valueDim)}u`, valueDim),
            `let grad = exp(score - stat.x) / stat.y * (${share("product")} - stat.z);`,
            ...addLines("acc", "grad", (c) => `queries[t * ${vec4s(keyDim)}u + ${c}u]`, keyDim)
        ]
        : [
            "var weight = 0.0;",
            `if (${allowed}) {`,
            ...indent([...score, "weight = exp(score - stat.x) / stat.y;"], 1),
            `} else if (stat.x > ${HIDDEN}) {`,
            "    continue;",
            "} else {",
            `    weight = exp(${HIDDEN} - stat.x) / stat.y;`,
            "}",
            ...addLines("acc", share("weight"), (c) => `gradients[t * ${vec4s(valueDim)}u + ${c}u]`, valueDim)
        ];
    const [size, offset] = ofKey ? [keyDim, steps * heads * keyDim] : [valueDim, (steps + positions) * heads * keyDim];
    const lines = [
        ...declarations(shader, node, inputs, "read"),
        "",
        `var<workgroup> queries: array<vec4f, ${rows * vec4s(keyDim)}>;`,
        `var<workgroup> gradients: array<vec4f, ${rows * vec4s(valueDim)}>;`,
        `var<workgroup> statistics: array<vec4f, ${rows}>;`,
        ...(dropout ? [`var<workgroup> drops: array<vec4u, ${rows}>;`] : []),
        "",
        ...start.lines,
        ...indent([
            `let kAt = ${rowAt("r", positions, heads, keyDim)};`,
            ...registers("k", buffer(KEY), "kAt", keyDim),
            ...(ofKey ? [`let vAt = ${rowAt("r", positions, heads, valueDim)};`, ...registers("v", buffer(VALUE), "vAt", valueDim)] : []),
            ...accumulators("acc", size),
            // With the causal mask, the steps before the workgroup's first position see none of
            // its positions; but every step counts for the value where some step sees nothing.
            `for (var start = ${causal && ofKey ? "first" : "0u"}; start < ${steps}u; start += ${rows}u) {`,
            `    let count = min(${rows}u, ${steps}u - start);`,
            "    workgroupBarrier();",
            "    if (local < count) {",
            `        let at = ${rowAt("start + local", steps, heads, 1)};`,
            `        let qAt = at * ${keyDim}u;`,
            `        let gAt = at * ${valueDim}u;`,
            ...indent([...tileLoad("queries", buffer(QUERY), "qAt", keyDim), ...tileLoad("gradients", buffer(GRAD), "gAt", valueDim)], 2),
            `        statistics[local] = ${statAt(dropout, "at")};`,
            // The bits of the workgroup's positions, which are within one vec4u.
            ...(dropout ? [`        drops[local] = stats[${dropout.bitsAt}u + at * ${dropout.chunks}u + first / ${BITS}u];`] : []),
            "    }",
            "    workgroupBarrier();",
            "    if (inside) {",
            "        for (var t = 0u; t < count; t++) {",
            "            let i = start + t;",
            "            let stat = statistics[t];",
            ...indent(pair, 3),
            "        }",
            "    }",
            "}",
            "if (inside) {",
            `    let at = ${resultAt(node, "row", offset, size)};`,
            ...indent(storeLines("acc", "result", "at", size), 1),
            "}"
        ], 1),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * positions * heads, inputs, "result": true };
}

// attentionGrad's passes, and the scratch memory of the statistics (a vec4 per step and head),
// with dropout followed by the bits of each step.
export function attentionGradPasses(node, target) {
    const { batch, steps, heads } = attentionGeometry(node);
    const dropout = dropoutOf(node);
    return {
        "passes": [statsPass(node, target), queryPass(node, target), positionPass(node, target, true), positionPass(node, target, false)],
        "scratch": Math.max(1, batch * steps * heads * (dropout ? 1 + dropout.chunks : 1)) * 16,
        "constants": dropout ? dropoutConstants(node) : []
    };
}
