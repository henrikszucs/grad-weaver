// What the kernels of attention and of its gradient on the matrix units share
// (attention-matrices.js, attention-grad-matrices.js, attention-keys-matrices.js): attentionGrad's
// inputs and the bindings of its passes; their geometry (a workgroup of 4 subgroups
// of 32, a block of 64 rows of a sequence, 16 a subgroup), the loading of a block of a sequence
// into workgroup memory, matrices loaded and multiplied, 16-bit values packed into and out of
// words, and a subgroup's matrices of sums written out through workgroup memory, rounded.

import { attentionGeometry } from "../../gpu/geometry.js";
import { maskAllows } from "../../webgpu/shaders/attention.js";
import { gridFor } from "../../webgpu/wgsl/index.js";

export const T = 16;
export const BLOCK = 64;
export const SUBGROUP = 32;
export const WARPS = BLOCK / T;
export const LANES = WARPS * SUBGROUP;

// attentionGrad's inputs.
export const [QUERY, KEY, VALUE, MASK, OUTPUT, GRADIENT] = [0, 1, 2, 3, 4, 5];

/**
 * The declarations of a pass of attentionGrad's buffers: the node's inputs `inputs` (by index, as
 * vec4<u32>s of 16-bit values but the mask), the statistics (`stats`: "read" or "read_write"),
 * and the result (vec4<u32>s) unless `result` is false.
 */
export function bindings(shader, inputs, stats, result = true) {
    const lines = inputs.map((index, position) => `@group(0) @binding(${position}) var<storage, read> input${position}: array<${index === MASK ? shader.layout("bool").storage : "vec4<u32>"}>;`);
    lines.push(`@group(0) @binding(${inputs.length}) var<storage, ${stats}> stats: array<vec4f>;`);
    if (result) {
        lines.push(`@group(0) @binding(${inputs.length + 1}) var<storage, read_write> result: array<vec4<u32>>;`);
    }
    return lines;
}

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
 * known to pass where a length is a multiple of BLOCK: blocks start at multiples of it, so that
 * every row of one lies inside): "true" for none.
 */
export const all = (...conditions) => conditions.filter(Boolean).join(" && ") || "true";

// The largest of WGSL values `terms`, as a tree of max(), whose levels do not wait for one another.
export const largestOf = (terms) => (terms.length === 1 ? terms[0] : `max(${largestOf(terms.slice(0, terms.length / 2))}, ${largestOf(terms.slice(terms.length / 2))})`);

// The vec4s of a line of `size` 16-bit values in workgroup memory, one of padding.
export const strideOf = (size) => size / 8 + 1;

/**
 * Lines that load BLOCK rows of `size` numbers of a sequence (`input`, [batch, length, heads,
 * size] as vec4<u32>s of 8 values) of head h of sample b from row `start` (a multiple of BLOCK)
 * into `tile`, rows strideOf(size) vec4s apart, zeros past `length`. Every load comes first, from
 * a row inside the sequence (the last, past it), and the zeros are chosen as they are stored: a
 * choice right after each load made "cuda"'s warps wait for each in turn (ptxas does not move the
 * loads ahead), which took twice "vulkan"'s time in attentionGrad's first and third passes.
 */
export function tileLines(tile, input, start, length, heads, size) {
    const vectors = size / 8;
    const loads = Array.from({ "length": (BLOCK * vectors) / LANES }, (_, l) => l);
    const whole = length % BLOCK === 0;
    const row = (l) => (whole ? `${start} + ${tile}Row${l}` : `min(${start} + ${tile}Row${l}, ${length - 1}u)`);
    const stored = (l) => (whole ? `${tile}Vector${l}` : `select(vec4<u32>(0u), ${tile}Vector${l}, ${start} + ${tile}Row${l} < ${length}u)`);
    return [
        ...loads.map((l) => [
            `    let ${tile}Row${l} = (lane + ${l * LANES}u) / ${vectors}u;`,
            `    let ${tile}Column${l} = (lane + ${l * LANES}u) % ${vectors}u;`,
            `    let ${tile}Vector${l} = ${input}[((b * ${length}u + ${row(l)}) * ${heads}u + h) * ${vectors}u + ${tile}Column${l}];`
        ]).flat(),
        ...loads.map((l) => `    ${tile}[${tile}Row${l} * ${strideOf(size)}u + ${tile}Column${l}] = ${stored(l)};`)
    ];
}

// A matrix of `use` ("left", "right") of 16 x 16 values of `type` loaded from `array`.
export const load = (use, type, array, offset, stride, columnMajor = false) => `subgroupMatrixLoad<subgroup_matrix_${use}<${type}, ${T}, ${T}> >(&${array}, ${offset}u, ${columnMajor}, ${stride}u)`;

// Lines that make `name` the sum of the products of `terms`, [left, right] pairs of matrices.
export const sumLines = (name, terms) => [
    `var ${name} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`,
    ...terms.map(([left, right]) => `${name} = subgroupMatrixMultiplyAccumulate(${left}, ${right}, ${name});`)
];

// Lines of the products (matrices `name`0, ...) of a subgroup's 16 rows (matrices `rows`, of the
// inner size `size`) and the 64 rows of a tile (`tile`, lines `stride` apart, read column-major),
// stored into workgroup memory (`scores`, rows `store` f32s apart): the scores, say.
export const scoreLines = (name, type, rows, tile, stride, size, store) => Array.from({ "length": BLOCK / T }, (_, jj) => [
    ...sumLines(`${name}${jj}`, Array.from({ "length": size / T }, (_, kk) => [`${rows}${kk}`, load("right", type, tile, jj * T * stride + kk * 2, stride, true)])),
    `subgroupMatrixStore(&scores, subgroupRows + ${jj * T}u, ${name}${jj}, false, ${store}u);`
]).flat().map((line) => `        ${line}`);

// The type of the matrices of a dtype, and the functions that pack two f32s into a word of two
// 16-bit values (rounded to the dtype, as the Shader rounds) and unpack two words into a vec4f.
export const matrixType = (dtype) => (dtype === "bfloat16" ? "bf16" : "f16");
export function wordFunctions(shader, dtype) {
    if (dtype === "bfloat16") {
        const rounded = (value) => `(bitcast<u32>(${shader.round(value, dtype)}) >> 16u)`;
        return [
            `fn pack(a: f32, b: f32) -> u32 { return ${rounded("a")} | (${rounded("b")} << 16u); }`,
            "fn unpack(w: vec2<u32>) -> vec4f { return vec4f(bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u), bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u)); }"
        ];
    }
    return [
        "fn pack(a: f32, b: f32) -> u32 { return bitcast<u32>(vec2<f16>(f16(a), f16(b))); }",
        "fn unpack(w: vec2<u32>) -> vec4f { return vec4f(vec2f(bitcast<vec2<f16>>(w.x)), vec2f(bitcast<vec2<f16>>(w.y))); }"
    ];
}

// A vec4<u32> of 8 values of `values(k)`, packed.
export const packed = (values) => `vec4<u32>(${[0, 2, 4, 6].map((k) => `pack(${values(k)}, ${values(k + 1)})`).join(", ")})`;

/**
 * The start of main() of a workgroup of a block of rows of `rows` of one head of one sample:
 * `h`, `b` and `first` (its first row); its subgroup `warp`, and an invocation's row of the
 * subgroup's 16 (`local`) and its half of the row's columns (`side`). Returns { lines, workgroups }.
 */
export function prologue(shader, node, rows) {
    const { batch, heads } = attentionGeometry(node);
    const parts = Math.ceil(rows / BLOCK);
    const blocks = batch * heads * parts;
    const grid = gridFor(blocks, 1, shader.maxWorkgroups);
    return {
        "lines": [
            `@compute @workgroup_size(${LANES})`,
            "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {",
            `    let block = group.x + group.y * ${grid.stride}u;`,
            `    if (block >= ${blocks}u) {`,
            "        return;",
            "    }",
            `    let h = (block / ${parts}u) % ${heads}u;`,
            `    let b = block / ${parts * heads}u;`,
            `    let first = (block % ${parts}u) * ${BLOCK}u;`,
            `    let warp = lane / ${SUBGROUP}u;`,
            `    let local = (lane % ${SUBGROUP}u) / 2u;`,
            "    let side = lane % 2u;",
            `    let row = first + warp * ${T}u + local;`
        ],
        "workgroups": grid.workgroups
    };
}

/**
 * Lines that write a subgroup's matrices of sums `names` (16 rows of `size` numbers, the
 * subgroup's rows of a block) through workgroup memory (`region`, rows `stride` f32s apart from
 * `subgroupRows`) into `buffer` (vec4<u32>s), a row's 8 values at `rowAt(row)` + vec4s, where
 * `inside`: each invocation the half of its row of `side`, divided by `divisor`.
 */
export function writtenLines(names, size, stride, buffer, rowAt, inside, divisor = "1.0") {
    return [
        ...names.map((name, k) => `    subgroupMatrixStore(&scores, subgroupRows + ${k * T}u, ${name}, false, ${stride}u);`),
        "    subgroupBarrier();",
        `    if (${inside}) {`,
        `        let to = ${rowAt} + side * ${size / 16}u;`,
        ...Array.from({ "length": size / 16 }, (_, v) => `        ${buffer}[to + ${v}u] = ${packed((k) => `scores[at + side * ${size / 2}u + ${8 * v + k}u] / ${divisor}`)};`),
        "    }"
    ];
}
