// variance, normalize and normalizeGrad of few long groups on WebGL, split into chunks as the
// reductions are (reduce-split.js): a pixel per group would leave most of a GPU idle, and a
// BatchNormalization's groups are its channels, each of every position of a batch (ResNet-50's
// first: 64 groups of 200,704 values at a batch of 16, where the statistics took 70% of a step,
// 406 ms of 587; split, 22).
// A pixel per chunk of a group draws the chunk's statistics into the kernel's own texture,
// neighbouring pixels taking neighbouring groups, so that they read neighbouring memory; a pixel
// per group combines its chunks; and normalize and normalizeGrad then draw each element as their
// unsplit kernels do (normalize.js). The mean and variance combine the chunks' means and sums of
// squared distances from them (Chan, Golub and LeVeque), which keeps the two loops of the unsplit
// kernel's accuracy. Kernel selection takes these where normalizeSplitPays(), for float32.

import { Glsl, inputsOf } from "../glsl/index.js";
import { groupLayout, pass } from "./groups.js";
import { gradientElement, normalizeElements, normalizeGradElements } from "./normalize.js";
import { CHUNK, FEW } from "./packing.js";
import { chunkOf } from "./reduce-split.js";

// The groups of a node's first input over its axes: { groups, size }.
const groupsOf = (node) => groupLayout(null, node.inputs[0].shape, node.attrs.axes);

// True where the split kernels pay: few groups, each of a chunk's elements or more (from 4,096,
// the reductions' bound, to 1,024 took ResNet-50's statistics from 45 ms a step to 22).
export function normalizeSplitPays(node) {
    const { groups, size } = groupsOf(node);
    return groups > 0 && groups < FEW && size >= CHUNK;
}

// The chunks of a group of `size` elements: { chunk, chunks, last }, the elements of each and of
// the last.
function chunking(size) {
    const chunk = chunkOf(size);
    const chunks = Math.ceil(size / chunk);
    return { chunk, chunks, "last": size - (chunks - 1) * chunk };
}

// The first lines of a pixel of a chunk's draw: `k`, which of the two values it draws; `base`, its
// group's first element; `start`, its chunk's first element along the group. Pixel
// (chunk * groups + group) * 2 + k.
function chunkPixel(glsl, groups, chunk) {
    const index = glsl.index;
    return [
        `${index} k = ${glsl.mod("i", 2)};`,
        `${index} p = ${glsl.div("i", 2)};`,
        `${index} base = ${groups.base(glsl.mod("p", groups.groups))};`,
        glsl.code`${index} start = ${glsl.div("p", groups.groups)} * ${chunk};`
    ];
}

// A loop over the elements of a pixel's chunk, `lines` for each at `r`, its index in the group.
function overChunk(glsl, groups, chunk, lines) {
    return [
        `${glsl.loop("j", chunk)} {`,
        `    ${glsl.index} r = start + j;`,
        `    if (r < ${glsl.literal(groups.size)}) {`,
        ...lines.map((line) => `        ${line}`),
        "    }",
        "}"
    ];
}

// The draw of each chunk's mean (k = 0) and sum of squared distances from it (k = 1) into
// "scratch0", two values a chunk.
function chunkStatistics(node, target, { chunk, chunks }) {
    const glsl = new Glsl(target);
    const groups = groupLayout(glsl, node.inputs[0].shape, node.attrs.axes);
    const at = `input0_at(base + ${groups.element("r")})`;
    return pass(glsl, {
        "inputs": [[0, inputsOf(node)[0]]],
        "count": 2 * groups.groups * chunks,
        "body": [
            ...chunkPixel(glsl, groups, chunk),
            "float n = 0.0;",
            "float mean = 0.0;",
            ...overChunk(glsl, groups, chunk, [`mean += ${at};`, "n += 1.0;"]),
            "mean = mean / n;",
            "float result = mean;",
            glsl.code`if (k == ${1}) {`,
            "    result = 0.0;",
            ...overChunk(glsl, groups, chunk, [`float deviation = ${at} - mean;`, "result += deviation * deviation;"]).map((line) => `    ${line}`),
            "}"
        ],
        "value": "result",
        "output": "scratch0"
    });
}

// The draw that combines the chunks of `groups` ({ groups, size }) into each one's mean (k = 0)
// and variance (k = 1), from "scratch0" into `output`, two values a group; with `only`
// "variance", one value a group.
function combinedStatistics(target, groups, { chunk, chunks, last }, output, only = null) {
    const glsl = new Glsl(target);
    const index = glsl.index;
    const count = 2 * groups.groups * chunks;
    const partial = (k) => glsl.code`input0_at((c * ${groups.groups} + g) * ${2} + ${k})`;
    const size = `float n = c == ${glsl.literal(chunks - 1)} ? ${last}.0 : ${chunk}.0;`;
    return pass(glsl, {
        "inputs": [["scratch0", { count, "dtype": "float32" }]],
        "count": only ? groups.groups : 2 * groups.groups,
        "body": [
            only ? `${index} g = i;` : `${index} g = ${glsl.div("i", 2)};`,
            "float mean = 0.0;",
            `${glsl.loop("c", chunks)} {`,
            `    ${size}`,
            `    mean += n * ${partial(0)};`,
            "}",
            `mean = mean / ${groups.size}.0;`,
            "float result = mean;",
            ...(only ? [] : [glsl.code`if (${glsl.mod("i", 2)} == ${1}) {`]),
            "    float squares = 0.0;",
            `    ${glsl.loop("c", chunks)} {`,
            `        ${size}`,
            `        float deviation = ${partial(0)} - mean;`,
            `        squares += ${partial(1)} + n * deviation * deviation;`,
            "    }",
            `    result = squares / ${groups.size}.0;`,
            ...(only ? [] : ["}"])
        ],
        "value": "result",
        output
    });
}

// variance: the chunks' statistics, then each group's variance.
export function varianceSplitPasses(node, target) {
    const groups = groupsOf(node);
    const chunks = chunking(groups.size);
    return {
        "passes": [chunkStatistics(node, target, chunks), combinedStatistics(target, groups, chunks, "result", "variance")],
        "scratch": [{ "count": 2 * groups.groups * chunks.chunks }]
    };
}

// normalize: the chunks' statistics, each group's mean and variance, then each element.
export function normalizeSplitPasses(node, target) {
    const groups = groupsOf(node);
    const chunks = chunking(groups.size);
    const statistics = 2 * groups.groups;
    return {
        "passes": [
            chunkStatistics(node, target, chunks),
            combinedStatistics(target, groups, chunks, "scratch1"),
            normalizeElements(node, target, ["scratch1", { "count": statistics, "dtype": "float32" }])
        ],
        "scratch": [{ "count": 2 * groups.groups * chunks.chunks }, { "count": statistics }]
    };
}

// normalizeGrad: each chunk's sums of h (k = 0) and of h * y (k = 1), each group's, then each
// element.
export function normalizeGradSplitPasses(node, target) {
    const all = inputsOf(node).map((input, index) => [index, input]);
    const glsl = new Glsl(target);
    const groups = groupLayout(glsl, node.inputs[0].shape, node.attrs.axes);
    const { chunk, chunks } = chunking(groups.size);
    const partials = 2 * groups.groups * chunks;
    const first = pass(glsl, {
        "inputs": all,
        "count": partials,
        "body": [
            ...chunkPixel(glsl, groups, chunk),
            "float sum = 0.0;",
            ...overChunk(glsl, groups, chunk, [
                `${glsl.index} at = base + ${groups.element("r")};`,
                ...gradientElement(node, glsl, "at"),
                glsl.code`sum += k == ${1} ? h * normalized : h;`
            ])
        ],
        "value": "sum",
        "output": "scratch0"
    });
    const total = new Glsl(target);
    const second = pass(total, {
        "inputs": [["scratch0", { "count": partials, "dtype": "float32" }]],
        "count": 2 * groups.groups,
        "body": [
            "float sum = 0.0;",
            `${total.loop("c", chunks)} {`,
            total.code`    sum += input0_at(c * ${2 * groups.groups} + i);`,
            "}"
        ],
        "value": "sum",
        "output": "scratch1"
    });
    const sums = 2 * groups.groups;
    return {
        "passes": [first, second, normalizeGradElements(node, target, ["scratch1", { "count": sums, "dtype": "float32" }])],
        "scratch": [{ "count": partials }, { "count": sums }]
    };
}
