// What the WebGL kernels with four values per texel, in blocks or split into chunks share
// (conv-packed.js, conv-blocked.js, kernel-gradient*.js, products-packed.js, products-blocked.js,
// attention.js, reduce-split.js): the draw that packs rows of the node's inputs, a vec4 of four
// values of a row, a lane of a vec4, a texel of one of four textures, how long sums are cut into
// chunks, and the split kernels' sizes.

import { Glsl } from "../glsl/index.js";

// Elements a pixel of a split kernel's first draw adds up (at most), and the results below which
// splitting pays.
export const CHUNK = 1024;
export const FEW = 16384;

// A vec4 of four values of a row of `n` from group `group` on, read by `read(column)`: zeros past
// the row's end, which only its last group passes.
export function lanes(glsl, n, group, read) {
    return `vec4(${[0, 1, 2, 3].map((q) => {
        const value = read(glsl.code`${group} * ${4} + ${q}`);
        return n % 4 === 0 || q < n % 4 ? value : `(${group} < ${glsl.literal(Math.floor(n / 4))} ? ${value} : 0.0)`;
    }).join(", ")})`;
}

// The texels a row of `size` numbers takes.
export const texelsOf = (size) => Math.ceil(size / 4);

/**
 * The draw that packs rows of the node's inputs into scratch0, one part after the other, a row's
 * texels together, padded with zeros: `parts` are [input, rows, size, at], the node's input
 * `input` as `rows` rows of `size` numbers, number `column` of row `row` at `at(glsl, row,
 * column)` in it (by default row * size + column). Returns { pass, starts, texels }: where each
 * part starts, in texels, and how many all take.
 */
export function packPass(node, target, parts) {
    const glsl = new Glsl(target);
    const index = glsl.index;
    const starts = [];
    let texels = 0;
    for (const [, rows, size] of parts) {
        starts.push(texels);
        texels += rows * texelsOf(size);
    }
    const body = ["vec4 result = vec4(0.0);"];
    parts.forEach(([, rows, size, at = null], k) => {
        const width = texelsOf(size);
        const element = (column) => (at === null ? glsl.code`row * ${size} + ${column}` : at(glsl, "row", column));
        body.push(
            `${k === 0 ? "" : "} else "}if (i < ${glsl.literal(starts[k] + rows * width)}) {`,
            `    ${index} u = i - ${glsl.literal(starts[k])};`,
            `    ${index} row = ${glsl.div("u", width)};`,
            glsl.code`    ${index} g = u - row * ${width};`,
            `    result = ${lanes(glsl, size, "g", (column) => `input${k}_at(${element(column)})`)};`
        );
    });
    body.push("}");
    const source = glsl.source({
        "inputs": parts.map(([input, rows, size]) => ({ "count": rows * size, "dtype": node.inputs[input].dtype })),
        "count": texels,
        body,
        "results": [{ "value": "result", "packed": true }]
    });
    return { "pass": { source, "inputs": parts.map(([input]) => input), "output": "scratch0" }, starts, texels };
}

// Lane `lane` (an index from 0 to 3, in GLSL) of the vec4 `vector`.
export const laneOf = (glsl, lane, vector) => glsl.code`${lane} == ${0} ? ${vector}.x : ${lane} == ${1} ? ${vector}.y : ${lane} == ${2} ? ${vector}.z : ${vector}.w`;

// Texel `texel` of input `which` (an index from 0 to count - 1, in GLSL) of the `count` packed
// inputs 0, 1, ...
export function textureOf4(glsl, which, texel, count = 4) {
    const fetch = (j) => `input${j}_at4(${texel})`;
    return Array.from({ "length": count - 1 }, (_, j) => `${which} == ${glsl.literal(j)} ? ${fetch(j)} : `).join("") + fetch(count - 1);
}

/**
 * The chunks of a product's sums of `groups` texel pairs, for `results` pixels (results, or
 * blocks of them): as many as leave the draw about `pixels` pixels, each of at least `least`
 * pairs (where there are as many). { chunkGroups, chunks }: the pairs a chunk sums, and how many.
 */
export function chunksOf(groups, results, { pixels, least }) {
    const chunkGroups = Math.ceil(groups / Math.max(1, Math.min(Math.ceil(groups / least), Math.floor(pixels / results))));
    return { chunkGroups, "chunks": Math.max(1, Math.ceil(groups / Math.max(1, chunkGroups))) };
}

/**
 * The chunks of a kernel gradient's sums over `rows` rows of the result's gradient, for `perRow`
 * pixels a chunk of rows: as many as leave the draw about `pixels` pixels. { chunkRows, chunks }:
 * the rows a chunk sums, and how many.
 */
export function chunkRowsOf(rows, perRow, pixels) {
    const chunkRows = Math.max(1, Math.min(rows, Math.floor(rows * perRow / pixels)));
    return { chunkRows, "chunks": Math.ceil(rows / chunkRows) };
}
