// What the kernels of float32 attention and of its gradient by tiles share (attention-tiles.js,
// attention-grad-tiles.js, attention-keys-tiles.js): attentionGrad's inputs and a sample's numbers
// in its result, the mask read once where it is one value, and conditions joined, which "vulkan"'s
// kernels on the matrix units use too (../../vulkan/kernels/attention-parts.js); a workgroup takes
// a block of rows of one head of one sample, its invocations (ty, tx) 8 to a row of the block, each
// 4 of its rows and the columns tx + 8 c of a tile whose rows it walks over: 4 of a tile of 32
// rows, 2 of one of 16 where the device's workgroup memory holds no more (WebGPU's 32 KB, heads of
// 64); the rows of a sequence loaded into workgroup memory, the dot products of an invocation's
// rows and columns, sums over the 8 invocations of a row by shuffles, and the bindings of the
// gradient's passes.

import { gridFor } from "../wgsl/index.js";
import { maskAllows } from "./attention.js";

// attentionGrad's inputs.
export const [QUERY, KEY, VALUE, MASK, OUTPUT, GRADIENT] = [0, 1, 2, 3, 4, 5];

// The numbers of a sample's gradients in attentionGrad's result: the query's, the key's and the value's.
export const sampleOf = ({ steps, positions, heads, keyDim, valueDim }) => steps * heads * keyDim + positions * heads * (keyDim + valueDim);

/**
 * The mask of an attention node in `buffer`: { lines, allows(step, position) }, the lines that read
 * it once where it is one value (a model's attention without a mask of its own: read for each pair,
 * it took most of the gradient's first pass), and the WGSL condition that it lets a step look at a
 * position.
 */
export function maskOf(geometry, buffer) {
    if (geometry.maskShape.every((size) => size === 1)) {
        return { "lines": [`    let visible = u32(${buffer}[0]) != 0u;`], "allows": () => "visible" };
    }
    return { "lines": [], "allows": (step, position) => maskAllows(geometry, buffer, step, position) };
}

/**
 * The WGSL condition that every one of `conditions` holds, those given as false left out (a test
 * known to pass where a length is a multiple of a block: blocks start at multiples of it, so that
 * every row of one lies inside): "true" for none.
 */
export const all = (...conditions) => conditions.filter(Boolean).join(" && ") || "true";

// The score of a hidden pair: below every score, so that a step's largest stays it where it sees
// no position.
export const LOWEST = "-3.0e38";

export const range = (count) => Array.from({ "length": count }, (_, index) => index);

// An invocation's rows of a block: 4.
export const FOUR = range(4);

// The rows of a tile, a workgroup's walk takes at a time: 32, or 16 where the memory is short.
export const TILES = [32, 16];

// An invocation's columns of a tile of `rows` rows: tx + 8 c for each c.
export const columnsOf = (rows) => range(rows / 8);

/**
 * The start of main() of a workgroup of `lanes` invocations that takes `rows` rows (of `length`)
 * of one head of one sample: `h`, `b`, `first` (its first row), and an invocation's `ty` (of
 * lanes / 8) and `tx` (of 8). Returns { lines, workgroups }.
 */
export function start(shader, { batch, heads }, length, rows, lanes) {
    const parts = Math.ceil(length / rows);
    const blocks = batch * heads * parts;
    const grid = gridFor(blocks, 1, shader.maxWorkgroups);
    return {
        "lines": [
            `@compute @workgroup_size(${lanes})`,
            "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {",
            `    let block = group.x + group.y * ${grid.stride}u;`,
            `    if (block >= ${blocks}u) {`,
            "        return;",
            "    }",
            `    let h = (block / ${parts}u) % ${heads}u;`,
            `    let b = block / ${parts * heads}u;`,
            `    let first = (block % ${parts}u) * ${rows}u;`,
            "    let ty = lane / 8u;",
            "    let tx = lane % 8u;"
        ],
        "workgroups": grid.workgroups
    };
}

/**
 * Lines that load `count` rows `width` vec4s wide of a sequence (`input`, [batch, length, heads,
 * width]) from row `from` into `tile`, rows `stride` apart, `lanes` invocations sharing the loads:
 * zeros past its `length`.
 */
export function loadLines(tile, input, from, length, heads, width, count, stride, lanes) {
    return [
        `for (var i = lane; i < ${count * width}u; i += ${lanes}u) {`,
        `    let at = ${from} + i / ${width}u;`,
        `    let read = ${input}[((b * ${length}u + min(at, ${length - 1}u)) * ${heads}u + h) * ${width}u + i % ${width}u];`,
        `    ${tile}[(i / ${width}u) * ${stride}u + i % ${width}u] = select(vec4f(0.0), read, at < ${length}u);`,
        "}"
    ];
}

/**
 * Lines of the dot products `name`i_c of rows ty + `apart` i of `left` and tx + 8 c of `right`
 * (c of `columns`), both in workgroup memory, rows `stride` vec4s apart and `width` long: rows and
 * columns apart, so that a subgroup's reads fall on different banks.
 */
export const products = (name, left, right, apart, stride, width, columns = FOUR) => [
    ...FOUR.flatMap((i) => columns.map((c) => `var ${name}${i}_${c} = 0.0;`)),
    `for (var k = 0u; k < ${width}u; k++) {`,
    ...FOUR.map((i) => `    let l${i} = ${left}[(ty + ${apart * i}u) * ${stride}u + k];`),
    ...columns.map((c) => `    let r${c} = ${right}[(tx + ${8 * c}u) * ${stride}u + k];`),
    ...FOUR.flatMap((i) => columns.map((c) => `    ${name}${i}_${c} += dot(l${i}, r${c});`)),
    "}"
];

// Lines that make `name` the `combine` of its values over the 8 invocations of a row, neighbours
// in a subgroup: the same in each, since each combines the same pairs.
export const shuffled = (name, combine) => [1, 2, 4].map((bit) => `${name} = ${combine(name, `subgroupShuffleXor(${name}, ${bit}u)`)};`);

// The WGSL of the largest of `terms`, and of their sum, as trees whose levels do not wait for one another.
export const largestOf = (terms) => (terms.length === 1 ? terms[0] : `max(${largestOf(terms.slice(0, terms.length / 2))}, ${largestOf(terms.slice(terms.length / 2))})`);
export const sumOf = (terms) => (terms.length <= 2 ? terms.join(" + ") : `(${sumOf(terms.slice(0, terms.length / 2))}) + (${sumOf(terms.slice(terms.length / 2))})`);

/**
 * The declarations of a pass of attentionGrad by tiles: the node's inputs `inputs` (by index, as
 * vec4fs but the mask), the statistics (`stats`: "read" or "read_write"), and the result (vec4fs)
 * unless `result` is false.
 */
export function bindings(shader, inputs, stats, result) {
    return [
        ...inputs.map((index, position) => `@group(0) @binding(${position}) var<storage, read> input${position}: array<${index === MASK ? shader.layout("bool").storage : "vec4f"}>;`),
        `@group(0) @binding(${inputs.length}) var<storage, ${stats}> stats: array<vec4f>;`,
        ...(result ? [`@group(0) @binding(${inputs.length + 1}) var<storage, read_write> result: array<vec4f>;`] : [])
    ];
}

// Lines indented by `depth` levels of 4 spaces.
export const indented = (lines, depth) => lines.map((line) => `${" ".repeat(4 * depth)}${line}`);
