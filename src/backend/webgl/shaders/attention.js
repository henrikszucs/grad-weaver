// attention (ops/definitions/composite/attention.js) on WebGL, for float32, after FlashAttention
// as on WebGPU (webgpu/shaders/attention.js), in three draws. WebGL has no workgroup memory: the
// first draw packs the rows of the query, the key and the value into the kernel's own texture,
// four numbers a texel, padded with zeros, so that a row of 16 numbers is 4 fetches. The second
// takes a pixel for each step of the query (of one head of one sample) and each chunk of its
// value's texels, walks over the positions it may look at, keeping softmax's largest score and sum
// as each score comes, and writes its chunk of the result, a texel to each of up to four textures
// through draw buffers. The third lays the result out. No score or weight of every pair is stored.
// A step whose every position is hidden weighs them all alike, as the decomposition's MASKED
// scores do. This file has the parts that attentionGrad's draws share too (attention-grad.js).

import { sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps } from "../../../ops/reference/util.js";
import { Glsl, isTrue } from "../glsl/index.js";
import { lanes } from "./packed.js";

// The sizes of an attention or attentionGrad node: query [batch, steps, heads, keyDim], key
// [batch, positions, heads, keyDim], value [batch, positions, heads, valueDim]; the mask's shape,
// and the causal mask.
export function geometryOf(node) {
    const [query, key, value, mask] = node.inputs;
    const [batch, steps, heads, keyDim] = query.shape;
    return { batch, steps, heads, keyDim, "positions": key.shape[1], "valueDim": value.shape[3], "maskShape": mask.shape, "causal": node.attrs.causal };
}

// The texels a row of `size` numbers takes.
export const texelsOf = (size) => Math.ceil(size / 4);

// How many texels of a row a pixel writes (one to each output), for rows of each of `texels`:
// the most that divide them all evenly, up to four and up to `most` (the draw buffers).
export function chunkOf(texels, most) {
    return [4, 3, 2, 1].find((n) => n <= most && texels.every((count) => count % n === 0));
}

/**
 * The draw that packs sequences into scratch0, one after the other, a row's texels together:
 * `parts` are [input, rows, size], the node's input `input` as `rows` rows of `size` numbers.
 * Returns { pass, starts, texels }: where each part starts, in texels, and how many all take.
 */
export function packPass(target, parts) {
    const glsl = new Glsl(target);
    const index = glsl.index;
    const starts = [];
    let texels = 0;
    for (const [, rows, size] of parts) {
        starts.push(texels);
        texels += rows * texelsOf(size);
    }
    const body = ["vec4 result = vec4(0.0);"];
    parts.forEach(([, rows, size], k) => {
        const width = texelsOf(size);
        body.push(
            `${k === 0 ? "" : "} else "}if (i < ${glsl.literal(starts[k] + rows * width)}) {`,
            `    ${index} u = i - ${glsl.literal(starts[k])};`,
            `    ${index} row = ${glsl.div("u", width)};`,
            glsl.code`    ${index} g = u - row * ${width};`,
            `    result = ${lanes(glsl, size, "g", (column) => glsl.code`input${k}_at(row * ${size} + ${column})`)};`
        );
    });
    body.push("}");
    const source = glsl.source({
        "inputs": parts.map(([, rows, size]) => ({ "count": rows * size, "dtype": "float32" })),
        "count": texels,
        body,
        "results": [{ "value": "result", "packed": true }]
    });
    return { "pass": { source, "inputs": parts.map(([input]) => input), "output": "scratch0" }, starts, texels };
}

/**
 * The GLSL condition that the mask (input `sampler`, bools that broadcast to [batch, heads,
 * steps, positions]) lets step `step` of head h of sample b look at position `position`, and
 * whether it depends on the position and on the step at all.
 */
export function maskOf(glsl, { batch, heads, steps, positions, maskShape }, sampler) {
    const strides = broadcastSteps(maskShape, [batch, heads, steps, positions]);
    return {
        "allows": (step, position) => {
            const terms = strides.map((stride, axis) => [stride, ["b", "h", step, position][axis]]).filter(([stride]) => stride !== 0)
                .map(([stride, name]) => (stride === 1 ? name : glsl.code`${name} * ${stride}`));
            return isTrue(glsl, `input${sampler}_at(${terms.length === 0 ? glsl.literal(0) : terms.join(" + ")})`);
        },
        "alongPositions": strides[3] !== 0,
        "alongSteps": strides[2] !== 0
    };
}

// Lines that set `name` to the dot product of registers `${register}0`, ... and the `count`
// texels of scratch0 from `at`.
export const dotLines = (glsl, name, register, at, count) => [
    `float ${name} = ${Array.from({ "length": count }, (_, g) => `dot(${register}${g}, input0_at4(${at} + ${glsl.literal(g)}))`).join(" + ")};`
];

// Lines that keep softmax's largest score and sum as each score comes: when a larger one comes,
// what was added before is scaled down, `rescale` lines run with `scale`.
export function onlineSoftmax(glsl, rescale) {
    const exp = glsl.use("expF32");
    return [
        "if (!seen) {",
        "    largest = score;",
        "    seen = true;",
        "} else if (score > largest) {",
        `    float scale = ${exp}(largest - score);`,
        "    sum *= scale;",
        ...rescale.map((line) => `    ${line}`),
        "    largest = score;",
        "}",
        `float weight = ${exp}(score - largest);`,
        "sum += weight;"
    ];
}

/**
 * The lines of a walk of step t of head h of sample b over the positions s it may look at (up to
 * t, with the causal mask): `pair` lines for each, with `row`, the position's row of the key and
 * the value. `mask` as maskOf() gives it.
 */
export function positionsWalk(glsl, geometry, mask, pair) {
    const { positions, heads, causal } = geometry;
    const index = glsl.index;
    return [
        ...(mask.alongPositions ? [] : [`if (${mask.allows("t", glsl.literal(0))}) {`]),
        `${glsl.loop("s", positions)} {`,
        ...(causal ? ["    if (s > t) {", "        break;", "    }"] : []),
        ...(mask.alongPositions ? [`    if (!(${mask.allows("t", "s")})) {`, "        continue;", "    }"] : []),
        glsl.code`    ${index} row = (b * ${positions} + s) * ${heads} + h;`,
        ...pair.map((line) => `    ${line}`),
        "}",
        ...(mask.alongPositions ? [] : ["}"])
    ];
}

/**
 * Lines that set `value` to number d of a row from the textures that a walk wrote, inputs 0, ...:
 * `outputs` of them, chunk c of the row (its texels c * outputs, ..., one in each texture) at
 * texel `texel("c")` of each.
 */
export function layoutLines(glsl, outputs, texel) {
    const index = glsl.index;
    const fetch = (j) => `input${j}_at4(${texel("c")})`;
    const pick = Array.from({ "length": outputs - 1 }, (_, j) => `j == ${glsl.literal(j)} ? ${fetch(j)} : `).join("") + fetch(outputs - 1);
    return [
        `${index} g = ${glsl.div("d", 4)};`,
        glsl.code`${index} lane = d - g * ${4};`,
        `${index} c = ${glsl.div("g", outputs)};`,
        glsl.code`${index} j = g - c * ${outputs};`,
        `vec4 four = ${pick};`,
        glsl.code`float value = lane == ${0} ? four.x : lane == ${1} ? four.y : lane == ${2} ? four.z : four.w;`
    ];
}

// attention: the three draws (passesKernel()).
export function attentionPasses(node, target) {
    const geometry = geometryOf(node);
    const { batch, steps, heads, keyDim, positions, valueDim } = geometry;
    const keyTexels = texelsOf(keyDim);
    const valueTexels = texelsOf(valueDim);
    const outputs = chunkOf([valueTexels], target.maxDrawBuffers);
    const chunks = valueTexels / outputs;
    const rows = batch * steps * heads;
    const pack = packPass(target, [[0, rows, keyDim], [1, batch * positions * heads, keyDim], [2, batch * positions * heads, valueDim]]);
    const [queries, keys, values] = pack.starts;

    const glsl = new Glsl(target);
    const index = glsl.index;
    const mask = maskOf(glsl, geometry, 1);
    const accumulators = Array.from({ "length": outputs }, (_, j) => `acc${j}`);
    const pair = [
        glsl.code`${index} k = ${keys} + row * ${keyTexels};`,
        ...dotLines(glsl, "score", "q", "k", keyTexels),
        ...onlineSoftmax(glsl, accumulators.map((acc) => `${acc} *= scale;`)),
        glsl.code`${index} v = ${values} + row * ${valueTexels} + c * ${outputs};`,
        ...accumulators.map((acc, j) => glsl.code`${acc} += weight * input0_at4(v + ${j});`)
    ];
    const walk = {
        "source": glsl.source({
            "inputs": [{ "count": pack.texels, "packed": true }, { "count": sizeOf(node.inputs[3].shape), "dtype": "bool" }],
            "count": rows * chunks,
            "body": [
                `${index} c = ${glsl.mod("i", chunks)};`,
                `${index} r = ${glsl.div("i", chunks)};`,
                `${index} h = ${glsl.mod("r", heads)};`,
                `${index} t = ${glsl.mod(glsl.div("r", heads), steps)};`,
                `${index} b = ${glsl.div("r", heads * steps)};`,
                ...Array.from({ "length": keyTexels }, (_, g) => `vec4 q${g} = ${glsl.code`input0_at4(${queries} + r * ${keyTexels} + ${g})`};`),
                ...accumulators.map((acc) => `vec4 ${acc} = vec4(0.0);`),
                "float largest = 0.0;",
                "float sum = 0.0;",
                "bool seen = false;",
                ...positionsWalk(glsl, geometry, mask, pair),
                "if (!seen) {",
                "    // Every position hidden: all scores are MASKED, so all weights are alike.",
                `    ${glsl.loop("s", positions)} {`,
                glsl.code`        ${index} v = ${values} + ((b * ${positions} + s) * ${heads} + h) * ${valueTexels} + c * ${outputs};`,
                ...accumulators.map((acc, j) => glsl.code`        ${acc} += input0_at4(v + ${j});`),
                "    }",
                `    sum = ${positions}.0;`,
                "}"
            ],
            "results": accumulators.map((acc) => ({ "value": `${acc} / sum`, "packed": true }))
        }),
        "inputs": ["scratch0", 3],
        "output": accumulators.map((_, j) => `scratch${j + 1}`)
    };

    const laying = new Glsl(target);
    const at = laying.index;
    const layout = {
        "source": laying.source({
            "inputs": accumulators.map(() => ({ "count": rows * chunks, "packed": true })),
            "count": rows * valueDim,
            "body": [
                `${at} r = ${laying.div("i", valueDim)};`,
                laying.code`${at} d = i - r * ${valueDim};`,
                ...layoutLines(laying, outputs, (c) => laying.code`r * ${chunks} + ${c}`)
            ],
            "results": [{ "value": "value", "dtype": "float32" }]
        }),
        "inputs": accumulators.map((_, j) => `scratch${j + 1}`),
        "output": "result"
    };
    const written = { "count": rows * chunks, "packed": true };
    return { "passes": [pack.pass, walk, layout], "scratch": [{ "count": pack.texels, "packed": true }, ...accumulators.map(() => written)] };
}
