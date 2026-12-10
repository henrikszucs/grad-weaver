// matmul, dense and matmulTransposed on WebGL with four values per texel, as the convolutions have
// them (packed.js); matmulTransposed's pack reads its inputs through the transposes.
// A draw packs both operands along the sum into the kernel's own texture, four of the inner
// dimension's values in each texel: a's rows, then b's columns, each a group of the inner
// dimension after another, so that neighbouring pixels (neighbouring columns of the result) read
// neighbouring texels of b. A draw sums the dot() of texel pairs, a fetch per four values. Where
// the results are too few to keep a GPU busy (a weight's gradient: few results, each a long sum),
// the sum is split into chunks of the inner dimension, as many as leave about PIXELS pixels: the
// second draw writes a partial sum per chunk into a second texture, and a third adds them up.
// dense's bias and activation come where the sum ends. float32, on texels of words or floats
// (bytes hold one value a texel); kernel selection takes it where the sum runs over two texels or
// more (matmulPackedPays()).

import { Glsl, inputsOf } from "../glsl/index.js";
import { chunksOf, lanes } from "./packing.js";
import { elementOf, productOperands, productSum, stepOf } from "./products.js";

const PIXELS = 131072;
// The fewest texel pairs a chunk sums, and the inner dimension below which packing does not pay.
const LEAST = 16;
const INNER = 8;

// True where packing pays: a sum over enough values, on a device whose texels can be packed.
export function matmulPackedPays(node, device) {
    return device.target?.texels !== "bytes" && productOperands(node).inner >= INNER;
}

// The first draw, which the blocked kernels share: { pass, texels }, the draw and the texels it
// packs, a's (products * groups * M) and then b's.
export function productsPack(node, target) {
    const { readA, readB, "count": products, "rows": M, "inner": K, "columns": N, batched } = productOperands(node);
    const groups = Math.ceil(K / 4);
    const aTexels = products * groups * M;
    const texels = Math.max(1, aTexels + (batched ? products : 1) * groups * N);
    const inputs = inputsOf(node);
    const packing = new Glsl(target);
    const at = packing.index;
    const pass = {
        "source": packing.source({
            "inputs": [inputs[0], inputs[1]],
            "count": texels,
            "body": [
                "vec4 result;",
                `if (i < ${packing.literal(aTexels)}) {`,
                `    ${at} m = ${packing.mod("i", M)};`,
                `    ${at} g = ${packing.mod(packing.div("i", M), groups)};`,
                `    ${at} p = ${packing.div("i", M * groups)};`,
                `    ${at} start = ${elementOf(packing, readA, packing.code`(p * ${M} + m) * ${K}`)};`,
                `    result = ${lanes(packing, K, "g", (column) => packing.code`input0_at(start + (${column}) * ${stepOf(readA, -1)})`)};`,
                "} else {",
                `    ${at} u = i - ${packing.literal(aTexels)};`,
                `    ${at} n = ${packing.mod("u", N)};`,
                `    ${at} g = ${packing.mod(packing.div("u", N), groups)};`,
                `    ${at} p = ${packing.div("u", N * groups)};`,
                `    ${at} start = ${elementOf(packing, readB, packing.code`p * ${K * N} + n`)};`,
                `    result = ${lanes(packing, K, "g", (column) => packing.code`input1_at(start + (${column}) * ${stepOf(readB, -2)})`)};`,
                "}"
            ],
            "results": [{ "value": "result", "packed": true }]
        }),
        "inputs": [0, 1],
        "output": "scratch0"
    };
    return { pass, texels };
}

// The draws (passesKernel()) and the kernel's textures; `pixels` what the second draw aims at,
// `least` the fewest texel pairs a chunk sums (a test makes both small, to split small products).
export function matmulPackedPasses(node, target, { pixels = PIXELS, least = LEAST } = {}) {
    const { "count": products, "rows": M, "inner": K, "columns": N, batched } = productOperands(node);
    const bias = node.inputs.length === 3;
    const groups = Math.ceil(K / 4);
    const results = products * M * N;
    const { chunkGroups, chunks } = chunksOf(groups, results, { pixels, least });
    const aTexels = products * groups * M;
    const { "pass": pack, texels } = productsPack(node, target);
    const inputs = inputsOf(node);

    // The sums: of every group where there is one chunk, which ends with dense's bias.
    const glsl = new Glsl(target);
    const index = glsl.index;
    const whole = chunks === 1;
    const sum = productSum(glsl, node, "n", "input1");
    const body = [
        `${index} n = ${glsl.mod("i", N)};`,
        `${index} m = ${glsl.mod(glsl.div("i", N), M)};`,
        `${index} p = ${glsl.mod(glsl.div("i", M * N), products)};`,
        glsl.code`${index} aBase = p * ${groups * M} + m;`,
        glsl.code`${index} bBase = ${aTexels} + ${batched ? glsl.code`p * ${groups * N} + n` : "n"};`,
        "float sum = 0.0;"
    ];
    if (whole) {
        body.push(
            `${glsl.loop("g", groups)} {`,
            glsl.code`    sum += dot(input0_at4(aBase + g * ${M}), input0_at4(bBase + g * ${N}));`,
            "}",
            ...sum.end
        );
    } else {
        body.push(
            glsl.code`${index} first = ${glsl.div("i", results)} * ${chunkGroups};`,
            `${glsl.loop("j", chunkGroups)} {`,
            `    ${index} g = first + j;`,
            `    if (g < ${glsl.literal(groups)}) {`,
            glsl.code`        sum += dot(input0_at4(aBase + g * ${M}), input0_at4(bBase + g * ${N}));`,
            "    }",
            "}"
        );
    }
    const sums = {
        "source": glsl.source({
            "inputs": [{ "count": texels, "packed": true }, ...(whole && bias ? [inputs[2]] : [])],
            "count": chunks * results,
            body,
            "results": [whole ? sum.result : { "value": "sum", "dtype": "float32" }]
        }),
        "inputs": ["scratch0", ...(whole && bias ? [2] : [])],
        "output": whole ? "result" : "scratch1"
    };
    if (whole) {
        return { "passes": [pack, sums], "scratch": [{ "count": texels, "packed": true }] };
    }

    // The chunks' partial sums added up, then dense's bias.
    const adding = new Glsl(target);
    const total = productSum(adding, node, "n", "input1");
    const add = {
        "source": adding.source({
            "inputs": [{ "count": chunks * results, "dtype": "float32" }, ...(bias ? [inputs[2]] : [])],
            "count": results,
            "body": [
                `${adding.index} n = ${adding.mod("i", N)};`,
                "float sum = 0.0;",
                `${adding.loop("k", chunks)} {`,
                adding.code`    sum += input0_at(k * ${results} + i);`,
                "}",
                ...total.end
            ],
            "results": [total.result]
        }),
        "inputs": ["scratch1", ...(bias ? [2] : [])],
        "output": "result"
    };
    return { "passes": [pack, sums, add], "scratch": [{ "count": texels, "packed": true }, { "count": chunks * results, "packed": false }] };
}
