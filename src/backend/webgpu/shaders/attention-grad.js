// The kernel of attentionGrad (ops/definitions/composite/attention-grad.js) on the GPU, for
// float32, in four passes made of the parts of attention.js. The first finds each step's
// statistics into scratch memory: the largest score, softmax's sum, and the dot product of the
// result with its gradient. With them, each later pass finds a weight from its score, w =
// exp(score - largest) / sum, and the gradient of a score as w (g . v - g . o). The query's
// gradient walks over the positions, as attention does; the key's and the value's walk over the
// steps, a tile of their queries, gradients and statistics at a time. They write one result: each
// sample's gradients of the query, the key and the value, one after the other.

import { gradientSizes } from "../../../ops/definitions/composite/attention-grad.js";
import { Shader } from "../wgsl/index.js";
import { accumulators, addLines, declarations, dotLines, geometryOf, HIDDEN, indent, maskAllows, onlineSoftmax, positionsWalk, prologue, registers, rowAt, storeLines, tileLoad, tileRows, vec4s } from "./attention.js";

// attentionGrad's inputs.
const [QUERY, KEY, VALUE, MASK, OUTPUT, GRADIENT] = [0, 1, 2, 3, 4, 5];

// Where row `index` of head h of sample b of a gradient starts in the result, the gradients of a
// sample starting at `offset` within its part.
function resultAt(node, index, offset, size) {
    const { heads } = geometryOf(node);
    const sample = gradientSizes(...node.inputs.slice(0, 3).map((input) => input.shape)).reduce((a, b) => a + b);
    return `b * ${sample}u + ${offset}u + (${index} * ${heads}u + h) * ${size}u`;
}

// The first pass: each step's statistics, as the vec4 (largest, sum, g . o, 0).
function statsPass(node, target) {
    const geometry = geometryOf(node);
    const { batch, steps, heads, keyDim, positions, valueDim } = geometry;
    const inputs = [QUERY, KEY, MASK, OUTPUT, GRADIENT];
    const buffer = (index) => `input${inputs.indexOf(index)}`;
    const shader = new Shader(target);
    const rows = tileRows(vec4s(keyDim));
    const start = prologue(shader, geometry, steps);
    const pair = [...dotLines("score", "q", "keys", `t * ${vec4s(keyDim)}u`, keyDim), ...onlineSoftmax([])];
    const lines = [
        ...declarations(node, inputs, "read_write", false),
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
        "    if (!seen) {",
        "        // Every position hidden: all scores are MASKED, the largest too, and all weigh alike.",
        `        largest = ${HIDDEN};`,
        `        sum = f32(${positions});`,
        "    }",
        `    let oAt = ${rowAt("row", steps, heads, valueDim)};`,
        "    var outputDot = 0.0;",
        `    for (var d = 0u; d < ${valueDim}u; d++) {`,
        `        outputDot += ${buffer(GRADIENT)}[oAt + d] * ${buffer(OUTPUT)}[oAt + d];`,
        "    }",
        `    stats[${rowAt("row", steps, heads, 1)}] = vec4f(largest, sum, outputDot, 0.0);`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads, inputs, "stats": true, "result": false };
}

// The query's gradient: for each step, the sum over its positions of the score's gradient times
// the key.
function queryPass(node, target) {
    const geometry = geometryOf(node);
    const { batch, steps, heads, keyDim, valueDim } = geometry;
    const inputs = [QUERY, KEY, VALUE, MASK, GRADIENT];
    const buffer = (index) => `input${inputs.indexOf(index)}`;
    const shader = new Shader(target);
    const rows = tileRows(vec4s(keyDim) + vec4s(valueDim));
    const start = prologue(shader, geometry, steps);
    const pair = [
        ...dotLines("score", "q", "keys", `t * ${vec4s(keyDim)}u`, keyDim),
        ...dotLines("product", "g", "values", `t * ${vec4s(valueDim)}u`, valueDim),
        "let grad = exp(score - stat.x) / stat.y * (product - stat.z);",
        ...addLines("acc", "grad", (c) => `keys[t * ${vec4s(keyDim)}u + ${c}u]`, keyDim)
    ];
    const lines = [
        ...declarations(node, inputs, "read"),
        "",
        `var<workgroup> keys: array<vec4f, ${rows * vec4s(keyDim)}>;`,
        `var<workgroup> values: array<vec4f, ${rows * vec4s(valueDim)}>;`,
        "",
        ...start.lines,
        ...indent([
            `let qAt = ${rowAt("r", steps, heads, keyDim)};`,
            `let gAt = ${rowAt("r", steps, heads, valueDim)};`,
            ...registers("q", buffer(QUERY), "qAt", keyDim),
            ...registers("g", buffer(GRADIENT), "gAt", valueDim),
            `let stat = stats[${rowAt("r", steps, heads, 1)}];`,
            ...accumulators("acc", keyDim)
        ], 1),
        ...positionsWalk(geometry, [["keys", buffer(KEY), keyDim], ["values", buffer(VALUE), valueDim]], rows, buffer(MASK), pair),
        "    if (inside) {",
        `        let at = ${resultAt(node, "row", 0, keyDim)};`,
        ...indent(storeLines("acc", "result", "at", keyDim), 2),
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads, inputs, "stats": true, "result": true };
}

/**
 * The key's or the value's gradient (`ofKey`): for each position, a sum over the steps, which the
 * pass walks a tile of their queries, gradients and statistics at a time. The key's: of each pair
 * the step may look at, the score's gradient times the query. The value's: of each pair, the
 * weight times the step's gradient; a hidden pair weighs nothing, but where a step may look at no
 * position, all its scores are MASKED, the largest too, and its weights are alike.
 */
function positionPass(node, target, ofKey) {
    const geometry = geometryOf(node);
    const { batch, steps, heads, keyDim, positions, valueDim, causal } = geometry;
    const inputs = ofKey ? [QUERY, KEY, VALUE, MASK, GRADIENT] : [QUERY, KEY, MASK, GRADIENT];
    const buffer = (index) => `input${inputs.indexOf(index)}`;
    const shader = new Shader(target);
    const rows = tileRows(vec4s(keyDim) + vec4s(valueDim) + 1);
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
            "let grad = exp(score - stat.x) / stat.y * (product - stat.z);",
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
            ...addLines("acc", "weight", (c) => `gradients[t * ${vec4s(valueDim)}u + ${c}u]`, valueDim)
        ];
    const [size, offset] = ofKey ? [keyDim, steps * heads * keyDim] : [valueDim, (steps + positions) * heads * keyDim];
    const lines = [
        ...declarations(node, inputs, "read"),
        "",
        `var<workgroup> queries: array<vec4f, ${rows * vec4s(keyDim)}>;`,
        `var<workgroup> gradients: array<vec4f, ${rows * vec4s(valueDim)}>;`,
        `var<workgroup> statistics: array<vec4f, ${rows}>;`,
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
            ...indent([...tileLoad("queries", buffer(QUERY), "qAt", keyDim), ...tileLoad("gradients", buffer(GRADIENT), "gAt", valueDim)], 2),
            "        statistics[local] = stats[at];",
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
    return { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * positions * heads, inputs, "stats": true, "result": true };
}

// attentionGrad's passes, and the scratch memory of the statistics (a vec4 per step and head).
export function attentionGradShader(node, target) {
    const { batch, steps, heads } = geometryOf(node);
    return {
        "passes": [statsPass(node, target), queryPass(node, target), positionPass(node, target, true), positionPass(node, target, false)],
        "scratch": Math.max(1, batch * steps * heads) * 16
    };
}
