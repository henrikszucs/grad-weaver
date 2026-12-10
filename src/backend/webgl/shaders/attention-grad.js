// attentionGrad (ops/definitions/composite/attention-grad.js) on WebGL, for float32, in four
// draws, as WebGPU's kernel (webgpu/shaders/attention-grad.js) computes it. The first packs the
// query, the key, the value and the result's gradient (attention.js). The second finds each step's
// statistics, a texel of (largest score, softmax's sum, g . o, 0), with which a weight is
// exp(score - largest) / sum and the gradient of a score w (g . v - g . o). The third takes a pixel
// for each chunk of a row of each gradient: of the query's for each step, walking over the
// positions it may look at; of the key's and of the value's for each position, walking over the
// steps. Where a step may look at no position, all its scores are MASKED, the largest too, and its
// weights alike: the value's gradient counts them. The pixel writes a texel of its chunk to each of
// up to four textures, and the fourth draw lays the gradients out, each sample's three one after
// the other.

import { sizeOf } from "../../../core/graph/shape.js";
import { gradientSizes } from "../../../ops/definitions/composite/attention.js";
import { attentionGeometry, HIDDEN } from "../../gpu/geometry.js";
import { Glsl } from "../glsl/index.js";
import { chunkOf, dotLines, layoutLines, maskOf, onlineSoftmax, positionsWalk } from "./attention.js";
import { packPass, texelsOf } from "./packing.js";

// Lines that set registers `${name}0`, ... to the `count` texels of scratch0 from `at`.
const registers = (glsl, name, at, count) => Array.from({ "length": count }, (_, g) => `vec4 ${name}${g} = input0_at4(${at} + ${glsl.literal(g)});`);

// Lines that set b, `along` (t or s) and h from row `r` of [batch, length, heads].
const rowLines = (glsl, along, length, heads) => [
    `${glsl.index} h = ${glsl.mod("r", heads)};`,
    `${glsl.index} ${along} = ${glsl.mod(glsl.div("r", heads), length)};`,
    `${glsl.index} b = ${glsl.div("r", heads * length)};`
];

// The second draw: each step's statistics, from the packed query and key (input0), the mask
// (input1), the result and its gradient (input2, input3).
function statsPass(node, target, pack) {
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim } = geometry;
    const [queries, keys] = pack.starts;
    const keyTexels = texelsOf(keyDim);
    const rows = batch * steps * heads;
    const glsl = new Glsl(target);
    const index = glsl.index;
    const pair = [glsl.code`${index} k = ${keys} + row * ${keyTexels};`, ...dotLines(glsl, "score", "q", "k", keyTexels), ...onlineSoftmax(glsl, [])];
    const source = glsl.source({
        "inputs": [{ "count": pack.texels, "packed": true }, { "count": sizeOf(node.inputs[3].shape), "dtype": "bool" }, ...[4, 5].map(() => ({ "count": rows * valueDim, "dtype": "float32" }))],
        "count": rows,
        "body": [
            `${index} r = i;`,
            ...rowLines(glsl, "t", steps, heads),
            ...registers(glsl, "q", glsl.code`${queries} + r * ${keyTexels}`, keyTexels),
            "float largest = 0.0;",
            "float sum = 0.0;",
            "bool seen = false;",
            ...positionsWalk(glsl, geometry, maskOf(glsl, geometry, 1), pair),
            "if (!seen) {",
            `    largest = ${HIDDEN};`,
            `    sum = ${positions}.0;`,
            "}",
            "float outputDot = 0.0;",
            `${glsl.loop("d", valueDim)} {`,
            glsl.code`    outputDot += input2_at(r * ${valueDim} + d) * input3_at(r * ${valueDim} + d);`,
            "}"
        ],
        "results": [{ "value": "vec4(largest, sum, outputDot, 0.0)", "packed": true }]
    });
    return { source, "inputs": ["scratch0", 3, 4, 5], "output": "scratch1" };
}

/**
 * The lines of a walk of position s of head h of sample b over the steps t that may look at it
 * (from s on, with the causal mask): `pair` lines for each, with `row`, the step's row, and
 * `stat`, its statistics. With `hidden` lines, over every step, those for each that may not.
 */
function stepsWalk(glsl, geometry, mask, pair, hidden = null) {
    const { steps, heads, causal } = geometry;
    const conditions = [...(causal ? ["s <= t"] : []), ...(mask.alongSteps || mask.alongPositions ? [mask.allows("t", "s")] : [])];
    const fixed = mask.alongSteps || mask.alongPositions ? [] : [mask.allows("t", "s")];
    const head = [
        `${glsl.loop("t", steps)} {`,
        glsl.code`    ${glsl.index} row = (b * ${steps} + t) * ${heads} + h;`,
        "    vec4 stat = input1_at4(row);"
    ];
    if (hidden === null) {
        return [
            ...fixed.map((condition) => `if (${condition}) {`),
            ...head,
            ...(conditions.length === 0 ? [] : [`    if (!(${conditions.join(" && ")})) {`, "        continue;", "    }"]),
            ...pair.map((line) => `    ${line}`),
            "}",
            ...fixed.map(() => "}")
        ];
    }
    // The mask is in one of the two: the condition is never empty.
    return [
        ...head,
        `    if (${[...conditions, ...fixed].join(" && ")}) {`,
        ...pair.map((line) => `        ${line}`),
        "    } else {",
        ...hidden.map((line) => `        ${line}`),
        "    }",
        "}"
    ];
}

/**
 * The third draw: the gradients of the query, the key and the value, each row in chunks of
 * `outputs` texels, a chunk a pixel, from the packed sequences (input0), the statistics (input1)
 * and the mask (input2). Returns the pass and where each gradient's pixels start.
 */
function gradientsPass(node, target, pack, outputs) {
    const geometry = attentionGeometry(node);
    const { batch, steps, heads, keyDim, positions, valueDim } = geometry;
    const [queries, keys, values, gradients] = pack.starts;
    const [keyTexels, valueTexels] = [texelsOf(keyDim), texelsOf(valueDim)];
    const [keyChunks, valueChunks] = [keyTexels / outputs, valueTexels / outputs];
    const stepRows = batch * steps * heads;
    const positionRows = batch * positions * heads;
    const starts = [0, stepRows * keyChunks, (stepRows + positionRows) * keyChunks];
    const count = starts[2] + positionRows * valueChunks;
    const glsl = new Glsl(target);
    const index = glsl.index;
    const exp = glsl.use("expF32");
    const mask = maskOf(glsl, geometry, 2);
    const accumulators = Array.from({ "length": outputs }, (_, j) => `acc${j}`);
    const add = (factor, at) => accumulators.map((acc, j) => `${acc} += ${factor} * input0_at4(${at} + ${glsl.literal(j)});`);
    const chunk = (start, chunks) => [
        `${index} u = i - ${glsl.literal(start)};`,
        `${index} c = ${glsl.mod("u", chunks)};`,
        `${index} r = ${glsl.div("u", chunks)};`
    ];
    const gradient = `float grad = ${exp}(score - stat.x) / stat.y * (product - stat.z);`;
    // The query's: of each position the step may look at, the score's gradient times the key.
    const query = [
        ...chunk(starts[0], keyChunks),
        ...rowLines(glsl, "t", steps, heads),
        ...registers(glsl, "q", glsl.code`${queries} + r * ${keyTexels}`, keyTexels),
        ...registers(glsl, "g", glsl.code`${gradients} + r * ${valueTexels}`, valueTexels),
        "vec4 stat = input1_at4(r);",
        ...positionsWalk(glsl, geometry, mask, [
            glsl.code`${index} k = ${keys} + row * ${keyTexels};`,
            ...dotLines(glsl, "score", "q", "k", keyTexels),
            ...dotLines(glsl, "product", "g", glsl.code`${values} + row * ${valueTexels}`, valueTexels),
            gradient,
            ...add("grad", glsl.code`k + c * ${outputs}`)
        ])
    ];
    // The key's: of each step that may look at the position, the score's gradient times the query.
    const key = [
        ...chunk(starts[1], keyChunks),
        ...rowLines(glsl, "s", positions, heads),
        ...registers(glsl, "k", glsl.code`${keys} + r * ${keyTexels}`, keyTexels),
        ...registers(glsl, "v", glsl.code`${values} + r * ${valueTexels}`, valueTexels),
        ...stepsWalk(glsl, geometry, mask, [
            glsl.code`${index} q = ${queries} + row * ${keyTexels};`,
            ...dotLines(glsl, "score", "k", "q", keyTexels),
            ...dotLines(glsl, "product", "v", glsl.code`${gradients} + row * ${valueTexels}`, valueTexels),
            gradient,
            ...add("grad", glsl.code`q + c * ${outputs}`)
        ])
    ];
    // The value's: of each step, the weight times the step's gradient.
    const value = [
        ...chunk(starts[2], valueChunks),
        ...rowLines(glsl, "s", positions, heads),
        ...registers(glsl, "k", glsl.code`${keys} + r * ${keyTexels}`, keyTexels),
        ...stepsWalk(glsl, geometry, mask, [
            ...dotLines(glsl, "score", "k", glsl.code`${queries} + row * ${keyTexels}`, keyTexels),
            `float weight = ${exp}(score - stat.x) / stat.y;`,
            ...add("weight", glsl.code`${gradients} + row * ${valueTexels} + c * ${outputs}`)
        ], [
            `if (stat.x > ${HIDDEN}) {`,
            "    continue;",
            "}",
            `float weight = ${exp}(${HIDDEN} - stat.x) / stat.y;`,
            ...add("weight", glsl.code`${gradients} + row * ${valueTexels} + c * ${outputs}`)
        ])
    ];
    const indented = (lines) => lines.map((line) => `    ${line}`);
    const source = glsl.source({
        "inputs": [{ "count": pack.texels, "packed": true }, { "count": stepRows, "packed": true }, { "count": sizeOf(node.inputs[3].shape), "dtype": "bool" }],
        count,
        "body": [
            ...accumulators.map((acc) => `vec4 ${acc} = vec4(0.0);`),
            `if (i < ${glsl.literal(starts[1])}) {`,
            ...indented(query),
            `} else if (i < ${glsl.literal(starts[2])}) {`,
            ...indented(key),
            "} else {",
            ...indented(value),
            "}"
        ],
        "results": accumulators.map((acc) => ({ "value": acc, "packed": true }))
    });
    return { "pass": { source, "inputs": ["scratch0", "scratch1", 3], "output": accumulators.map((_, j) => `scratch${j + 2}`) }, starts, count };
}

// The fourth draw: each sample's gradients of the query, the key and the value, one after the
// other, from the textures the third wrote (inputs 0, ...).
function layoutPass(node, target, outputs, starts, count) {
    const { batch, steps, heads, keyDim, positions, valueDim } = attentionGeometry(node);
    const [queryPart, keyPart, valuePart] = gradientSizes(...node.inputs.slice(0, 3).map((input) => input.shape));
    const sample = queryPart + keyPart + valuePart;
    const [keyChunks, valueChunks] = [texelsOf(keyDim) / outputs, texelsOf(valueDim) / outputs];
    const glsl = new Glsl(target);
    const index = glsl.index;
    // Number e of a sample's gradient of rows of `size`, `length` rows a sample, `chunks` a row.
    const part = (e, length, size, start, chunks) => [
        glsl.code`    r = b * ${length * heads} + ${glsl.div(e, size)};`,
        glsl.code`    d = ${e} - ${glsl.div(e, size)} * ${size};`,
        `    first = ${glsl.literal(start)};`,
        `    chunks = ${glsl.literal(chunks)};`
    ];
    const source = glsl.source({
        "inputs": Array.from({ "length": outputs }, () => ({ count, "packed": true })),
        "count": batch * sample,
        "body": [
            `${index} b = ${glsl.div("i", sample)};`,
            glsl.code`${index} e = i - b * ${sample};`,
            `${index} r;`,
            `${index} d;`,
            `${index} first;`,
            `${index} chunks;`,
            `if (e < ${glsl.literal(queryPart)}) {`,
            ...part("e", steps, keyDim, starts[0], keyChunks),
            `} else if (e < ${glsl.literal(queryPart + keyPart)}) {`,
            ...part(glsl.code`(e - ${queryPart})`, positions, keyDim, starts[1], keyChunks),
            "} else {",
            ...part(glsl.code`(e - ${queryPart + keyPart})`, positions, valueDim, starts[2], valueChunks),
            "}",
            ...layoutLines(glsl, outputs, (c) => `first + r * chunks + ${c}`)
        ],
        "results": [{ "value": "value", "dtype": "float32" }]
    });
    return { source, "inputs": Array.from({ "length": outputs }, (_, j) => `scratch${j + 2}`), "output": "result" };
}

// attentionGrad: the four draws (passesKernel()).
export function attentionGradPasses(node, target) {
    const { batch, steps, heads, keyDim, positions, valueDim } = attentionGeometry(node);
    const stepRows = batch * steps * heads;
    const positionRows = batch * positions * heads;
    const pack = packPass(node, target, [[0, stepRows, keyDim], [1, positionRows, keyDim], [2, positionRows, valueDim], [5, stepRows, valueDim]]);
    const outputs = chunkOf([texelsOf(keyDim), texelsOf(valueDim)], target.maxDrawBuffers);
    const gradients = gradientsPass(node, target, pack, outputs);
    const written = { "count": gradients.count, "packed": true };
    return {
        "passes": [pack.pass, statsPass(node, target, pack), gradients.pass, layoutPass(node, target, outputs, gradients.starts, gradients.count)],
        "scratch": [{ "count": pack.texels, "packed": true }, { "count": stepRows, "packed": true }, ...Array.from({ "length": outputs }, () => written)]
    };
}
